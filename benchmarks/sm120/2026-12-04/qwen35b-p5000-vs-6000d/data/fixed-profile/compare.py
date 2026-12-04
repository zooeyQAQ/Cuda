"""Match same-size Prefill and same-KV Decode forwards on 156 and ser558."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
HOSTS = ("156", "ser558")
FOLDERS = {host: ROOT / host for host in HOSTS}
DATA = {host: json.loads((folder / "step-timings.json").read_text()) for host, folder in FOLDERS.items()}
OPERATORS = {
    "moe_experts": r"^fused_moe_kernel",
    "cutlass_gemm": r"GemmUniversal",
    "gdn": r"fused_recurrent_gated_delta_rule|chunk_gated_delta|chunk_fwd_kernel_o",
    "flashinfer_attention": r"flashinfer::.*(?:PagedKVCache|RaggedKVCache|BatchDecode|MergeState)",
    "conv": r"causal_conv",
    "activation": r"act_and_mul_kernel",
}


def summarize(host, case, selection):
    names = DATA[host][case]["kernel_names"]
    spans = [s["gpu_span_us"] / 1000 for s in selection]
    operators = {}
    for group, pattern in OPERATORS.items():
        ids = {str(i) for i, name in enumerate(names) if re.search(pattern, name)}
        per_step = []
        for step in selection:
            relevant = [value for idx, value in step["kernels"].items() if idx in ids]
            per_step.append((sum(n for n, _ in relevant), sum(us for _, us in relevant) / 1000))
        operators[group] = {
            "median_ms": median(ms for _, ms in per_step),
            "mean_ms": mean(ms for _, ms in per_step),
            "counts": Counter(n for n, _ in per_step),
        }
    return {"n": len(selection), "median_ms": median(spans), "mean_ms": mean(spans), "operators": operators}


def compare(case, bs):
    steps = {}
    for host in HOSTS:
        selected = defaultdict(list)
        for s in DATA[host][case]["steps"]:
            if case == "prefill":
                pattern = rf"^step\[EXTEND bs={bs} toks=\d+ .+ c_sk={1540 * bs}\]$"
            else:
                pattern = rf"^step\[DECODE bs={bs} .*"
            if re.match(pattern, s["label"]):
                selected[s["label"]].append(s)
        steps[host] = selected
    shared = sorted(steps["156"].keys() & steps["ser558"].keys())
    if not shared:
        return {"error": "no matched steps", "matched_candidates": {h: list(d)[:4] for h, d in steps.items()}}
    matched = {host: [] for host in HOSTS}
    for label in shared:
        n = min(len(steps[host][label]) for host in HOSTS)
        for host in HOSTS:
            matched[host].extend(steps[host][label][:n])
    return {"metrics": {host: summarize(host, case, matched[host]) for host in HOSTS}, "shapes": shared,
            "unmatched_counts": {host: sum(map(len, steps[host].values())) - len(matched[host]) for host in HOSTS}}


def telemetry(host, case):
    folder = FOLDERS[host]
    trial = json.loads((folder / "measurements.json").read_text())[case]
    with (folder / f"{case}.gpu.csv").open() as f:
        samples = list(csv.reader(f))
    cap = []
    for marker in ("before", "after"):
        text = (folder / f"{case}.power-{marker}.txt").read_text()
        cap.append(int(re.search(r"SW Power Capping\s*:\s*(\d+) us", text)[1]))
    power = [float(row[3]) for row in samples]
    sm = [int(row[1]) for row in samples]
    return {"n": len(samples), "sm_min_median_max_mhz": [min(sm), median(sm), max(sm)],
            "power_min_median_max_w": [min(power), median(power), max(power)],
            "power_cap_us": cap[1] - cap[0], "wall_s": trial["wall_s"],
            "batch_wall_median_ms": median(r["wall_s"] for r in trial["samples"]) * 1000}


if __name__ == "__main__":
    cases = ("prefill-bs1", "prefill-bs4", "decode-bs1", "decode-bs57")
    result = {}
    for case in cases:
        phase, bs = case.split("-bs")
        result[case] = compare(phase if phase == "prefill" else case, int(bs))
        result[case]["telemetry"] = {host: telemetry(host, case) for host in HOSTS}
        counters = {host: folder / f"{case}.counters.json" for host, folder in FOLDERS.items()}
        result[case]["nsys"] = {h: json.loads(p.read_text()) for h, p in counters.items() if p.exists()}
        print(case)
        for host in HOSTS:
            data = result[case].get("metrics", {}).get(host, {})
            print(host, data.get("n"), data.get("median_ms"),
                  {k: round(v["mean_ms"], 3) for k, v in data.get("operators", {}).items()})
            print(result[case]["telemetry"][host], result[case]["nsys"].get(host, {}))
        if "error" in result[case]:
            print(result[case])
    (ROOT / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
