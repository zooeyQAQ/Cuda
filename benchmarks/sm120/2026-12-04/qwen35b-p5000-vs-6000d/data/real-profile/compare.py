"""Compare matched request shapes from the two local GPU trace exports."""
from collections import Counter, defaultdict, deque
from pathlib import Path
from statistics import mean, median
import gzip
import json
import re


ROOT = Path(__file__).resolve().parent
HOSTS = ("156", "ser558")
DATA = {host: json.loads((ROOT / host / "step-timings.json").read_text()) for host in HOSTS}
KERNELS = {
    "gdn_recurrent": r"fused_recurrent_gated_delta_rule_packed_decode_kernel",
    "gdn_prefill": r"chunk_gated_delta|chunk_fwd_kernel_o",
    "gdn_conv": r"causal_conv",
    "full_attention": r"PagedKVCache|BatchDecode",
    "moe_experts": r"^fused_moe_kernel",
    "moe_route_reduce": r"router_triton|moe_align|moe_sum_reduce|topk_softmax|topk_sigmoid|fused_topk",
    "cutlass_gemm_universal": r"GemmUniversal",
    "activation": r"act_and_mul_kernel",
}


def matched_labels():
    available = defaultdict(deque)
    for step in DATA["ser558"]["c1"]["steps"]:
        available[step["label"]].append(step)
    pairs = [(step, available[step["label"]].popleft()) for step in DATA["156"]["c1"]["steps"]]
    return {mode: tuple(zip(*(pair for pair in pairs if pair[0]["mode"] == mode)))
            for mode in ("EXTEND", "DECODE")}


def visible_lengths(step):
    return int(re.search(r"\bg_sk=(\d+)", step["label"])[1]) / step["bs"]


def summary(host, case, steps):
    names = DATA[host][case]["kernel_names"]
    compiled = {group: re.compile(pattern) for group, pattern in KERNELS.items()}
    indices = {group: [str(i) for i, name in enumerate(names) if pattern.search(name)]
               for group, pattern in compiled.items()}
    spans = [s["gpu_span_us"] for s in steps]
    if steps[0]["mode"] == "DECODE":
        lengths = [visible_lengths(step) for step in steps]
    else:
        lengths = [int(re.search(r"\bc_sk=(\d+)", step["label"])[1]) for step in steps]
    groups = {}
    for group, ids in indices.items():
        calls, times = [], []
        for step in steps:
            values = [step["kernels"][i] for i in ids if i in step["kernels"]]
            calls.append(sum(count for count, _ in values))
            times.append(sum(duration for _, duration in values))
        if any(calls):
            groups[group] = {
                "mean_ms": mean(times) / 1000, "median_ms": median(times) / 1000,
                "calls_per_step": dict(Counter(calls)),
            }
    return {"n": len(steps), "span_median_ms": median(spans) / 1000,
            "span_mean_ms": mean(spans) / 1000, "kv_min_mean_max": [min(lengths), mean(lengths), max(lengths)],
            "kernel_groups": groups}


def gpu_busy_for_prefill(host, case, labels):
    """Union GPU kernel ranges, so overlapping streams are counted only once."""
    with gzip.open(ROOT / host / f"{case}.gpu.json.gz", "rt") as stream:
        events = json.load(stream)["traceEvents"]
    results = []
    for label in labels:
        annotations = [e for e in events if e["cat"] == "gpu_user_annotation" and e["name"] == label]
        assert len({e["args"].get("External id") for e in annotations}) == 1, label
        start = min(e["ts"] for e in annotations)
        end = max(e["ts"] + e["dur"] for e in annotations)
        intervals = sorted((max(start, e["ts"]), min(end, e["ts"] + e["dur"])) for e in events
                           if e["cat"] == "kernel" and e["ts"] < end and e["ts"] + e["dur"] > start)
        last, busy = start, 0
        for a, b in intervals:
            busy += max(0, b - max(a, last))
            last = max(last, b)
        results.append({"label": label, "span_ms": (end - start) / 1000, "gpu_kernel_union_ms": busy / 1000})
    return results


def main():
    result = {}
    pairs = matched_labels()
    for mode, samples in pairs.items():
        result[f"c1_{mode.lower()}"] = {
            host: summary(host, "c1", steps) for host, steps in zip(HOSTS, samples)
        }
    for name, filter_step in (
        ("c128_bs57_all", lambda step: True),
        ("c128_bs57_matched_kv", lambda step: 1656 <= visible_lengths(step) < 1672),
    ):
        result[name] = {
            host: summary(host, "c128", [step for step in DATA[host]["c128"]["steps"]
                                         if step["mode"] == "DECODE" and step["bs"] == 57 and filter_step(step)])
            for host in HOSTS
        }
    for case in ("c1", "c128"):
        same = [s["label"] for s in DATA["156"][case]["steps"] if s["mode"] == "EXTEND"
                and any(t["label"] == s["label"] for t in DATA["ser558"][case]["steps"])]
        result[f"{case}_prefill_pairs"] = {host: gpu_busy_for_prefill(host, case, same) for host in HOSTS}
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    for mode, cases in result.items():
        print(mode)
        for host, d in cases.items():
            if isinstance(d, list):
                print(host, [(re.search(r"toks=(\d+)", x["label"])[1], round(x["span_ms"], 3),
                              round(x["gpu_kernel_union_ms"], 3)) for x in d])
                continue
            print(host, d["n"], [round(d[k], 4) for k in ("span_median_ms", "span_mean_ms")],
                  [round(x, 3) for x in d["kv_min_mean_max"]],
                  {k: round(v["mean_ms"], 4) for k, v in d["kernel_groups"].items()})


if __name__ == "__main__":
    main()
