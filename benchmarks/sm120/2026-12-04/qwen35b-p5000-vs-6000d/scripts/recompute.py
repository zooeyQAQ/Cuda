"""Recompute the public archive's headline metrics from saved samples."""
import json
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parents[1] / "data"
HOSTS = ("156", "ser558")


def load(path):
    return json.loads((DATA / path).read_text())


for host in HOSTS:
    m = load(f"components/{host}/d2d-recheck.json")
    peak = m["max_memory_clock_mhz_nvml"] * 2 / 1000 * m["bus_bits_nvml"] / 8
    assert abs(m["theoretical_GBs"] - peak) < 0.001
    print(host, "peak GB/s", round(peak, 3))
    print("  first D2D GB/s", round(load(f"components/{host}/gdn-and-d2d.json")["d2d"]["read_write_GBs"], 2))
    for label, records in m["copy_measurements"].items():
        rates = [m["copy_bytes_each_way"] * 2 / median(r["samples_us_per_copy"]) / 1000 for r in records]
        print(" ", label, "rounds GB/s", [round(x, 2) for x in rates], "median", round(median(rates), 2))

print("C128 capacity matrix", load("capacity-41-57.json")["comparison"]["128"])
real = load("real-profile/comparison.json")["c128_bs57_matched_kv"]
print("Real BS57", {h: {k: real[h][k] for k in ("n", "span_median_ms")} for h in HOSTS})
ab = load("gdn-backend-ab/comparison.json")
for h in HOSTS:
    print(h, "Triton / FlashInfer QPS", *(ab[h][v]["audit_c128"]["qps"] for v in ("triton", "flashinfer")))
