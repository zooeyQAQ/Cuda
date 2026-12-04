"""Export GPU events and per-forward timings without request content."""
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re


ROOT = Path.cwd()
STEP = re.compile(r"^step\[(\w+) bs=(\d+)")
GPU_FIELDS = {"External id", "correlation", "stream", "device", "context", "grid", "block"}


def inspect(case):
    traces = sorted((ROOT / case).glob("*.trace.json.gz"))
    if len(traces) != 1:
        raise RuntimeError(f"{case}: expected one trace, found {len(traces)}")
    with gzip.open(traces[0], "rt") as f:
        events = json.load(f)["traceEvents"]
    spans = {}
    kernels = []
    kept = []
    for event in events:
        category = event.get("cat")
        if category == "kernel":
            kernels.append(event)
        elif category == "gpu_user_annotation" and STEP.match(event["name"]):
            key = (event.get("args", {}).get("External id", event["ts"]), event["name"])
            t0, t1 = event["ts"], event["ts"] + event["dur"]
            a, b = spans.get(key, (t0, t1))
            spans[key] = min(a, t0), max(b, t1)
        else:
            continue
        safe = {key: event[key] for key in ("ph", "cat", "name", "pid", "tid", "ts", "dur")}
        safe["args"] = {k: v for k, v in event.get("args", {}).items() if k in GPU_FIELDS}
        kept.append(safe)
    ordered = sorted((a, b, label) for (_, label), (a, b) in spans.items())
    if not ordered:
        names = sorted({e.get("name", "") for e in events if e.get("cat") == "gpu_user_annotation"})
        raise RuntimeError(f"{case}: no GPU step annotations ({names[:8]})")
    timings = [defaultdict(lambda: [0, 0.0]) for _ in ordered]
    starts = [a for a, _, _ in ordered]
    names = {}
    for k in kernels:
        index = bisect_right(starts, k["ts"]) - 1
        if index < 0 or k["ts"] >= ordered[index][1] or k["ts"] + k["dur"] > ordered[index][1] + 1:
            continue
        key = k["name"]
        ordinal = names.setdefault(key, len(names))
        stats = timings[index][ordinal]
        stats[0] += 1
        stats[1] += k["dur"]
    rows = []
    for i, (start, end, label) in enumerate(ordered):
        match = STEP.match(label)
        timings[i] = dict(timings[i])
        if timings[i]:
            rows.append({
                "mode": match[1], "bs": int(match[2]), "label": label,
                "gpu_span_us": end - start,
                "gap_us": start - ordered[i - 1][1] if i else None,
                "kernels": timings[i],
            })
    if not rows:
        raise RuntimeError(f"{case}: GPU kernels could not be aligned to steps")
    with gzip.open(ROOT / f"{case}.gpu.json.gz", "wt", compresslevel=3) as f:
        json.dump({"schemaVersion": 1, "displayTimeUnit": "ms", "traceEvents": kept}, f,
                  separators=(",", ":"))
    return {"trace": traces[0].name, "steps": rows, "kernel_names": list(names),
            "all_kernels": len(kernels), "annotated_steps": len(ordered)}


if __name__ == "__main__":
    cases = {name: inspect(name) for name in ("prefill", "decode-bs1", "decode-bs57")}
    (ROOT / "step-timings.json").write_text(json.dumps(cases, separators=(",", ":")))
    for name, data in cases.items():
        print(name, "steps", len(data["steps"]), "of", data["annotated_steps"], "kernel events", data["all_kernels"])
