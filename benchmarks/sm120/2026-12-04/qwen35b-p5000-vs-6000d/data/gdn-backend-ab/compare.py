"""Summarize matched BF16-state GDN trace and loopback performance."""
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
VARIANTS = ("triton", "flashinfer")
HOSTS = ("156", "ser558")


def traces(arr, bs):
    case = arr[f"decode-bs{bs}"]
    return {s["label"]: (s, case["kernel_names"]) for s in case["steps"]
            if s["mode"] == "DECODE" and s["bs"] == bs}


def kernel_family(name):
    if name == "fused_recurrent_gated_delta_rule_packed_decode_kernel":
        return "triton"
    if "kernel_cutlass_gdn_" in name:
        return "flashinfer"
    return None


def latency(rows, expected):
    spans, operators, counts = [], [], Counter()
    for step, names in rows:
        spans.append(step["gpu_span_us"] / 1000.0)
        found = [(kernel_family(names[int(i)]), n, us) for i, (n, us) in step["kernels"].items()]
        hits = [(family, n, us) for family, n, us in found if family is not None]
        assert hits and {family for family, _, _ in hits} == {expected}, (step["label"], hits)
        counts[sum(n for _, n, _ in hits)] += 1
        operators.append(sum(us for _, _, us in hits) / 1000.0)
    return {"n": len(spans), "gpu_span_median_ms": median(spans),
            "gdn_kernel_sum_mean_ms": mean(operators), "gdn_calls": dict(counts)}


def parity(a, b):
    assert [row["seed"] for row in a] == [row["seed"] for row in b]
    shared, total, full, gaps, divergences = 0, 0, 0, [], []
    for x, y in zip(a, b):
        common = 0
        total += len(x["ids"])
        for i, (lhs, rhs) in enumerate(zip(x["ids"], y["ids"])):
            if lhs != rhs:
                divergences.append({"seed": x["seed"], "first_token_1based": i + 1,
                                    "triton_top2_margin": x["top2_margin"][i],
                                    "flashinfer_top2_margin": y["top2_margin"][i]})
                break
            common += 1
            gaps.append(abs(x["logprobs"][i] - y["logprobs"][i]))
        shared += common
        full += common == len(x["ids"])
    return {"greedy_full_matches": full, "prompts": len(a), "shared_prefix_tokens": shared,
            "total_tokens_per_backend": total, "max_shared_token_logprob_abs_diff": max(gaps, default=None),
            "first_divergences": divergences}


def main():
    report = {}
    for host in HOSTS:
        def load(variant, file):
            return json.loads((ROOT / host / variant / file).read_text())
        row = {}
        for name in VARIANTS:
            row[name] = {"identity": load(name, "identity.json"), "audit_c128": load(name, "zero-c128.json")}
        assert row["triton"]["identity"]["mamba_ssm_dtype"] == row["flashinfer"]["identity"]["mamba_ssm_dtype"] == "bfloat16"
        assert {row[variant]["identity"]["effective_max_running_requests"] for variant in VARIANTS} == {57}
        for bs in (1, 57):
            matched = {v: traces(load(v, "step-timings.json"), bs) for v in VARIANTS}
            keys = sorted(matched["triton"].keys() & matched["flashinfer"].keys())
            assert keys, (host, bs)
            for variant in VARIANTS:
                row[variant][f"bs{bs}"] = latency([matched[variant][k] for k in keys], variant)
                row[variant][f"bs{bs}"]["fixed_batch_wall_median_ms"] = load(variant, f"fixed-bs{bs}.json")["median_ms"]
        row["parity"] = parity(*(load(v, "synthetic-smoke.json") for v in VARIANTS))
        report[host] = row
        for variant in VARIANTS:
            data = row[variant]
            print(host, variant, data["bs1"], data["bs57"])
            c = data["audit_c128"]
            print("C128", c["qps"], c["output_tps"], c["cache_hit_pct"], c["output_tokens"]["mean"],
                  c["e2e_s"]["p95"], c["errors"])
        print(host, "parity", row["parity"])
    (ROOT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
