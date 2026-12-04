"""Measure identical Triton GDN launches with reused or rotating layer state."""
import gc
import json
import socket
from statistics import median
import time

import torch
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)


LAYERS = 8
REPLAYS = 12


def gpu_times(calls):
    graph = torch.cuda.CUDAGraph()
    for call in calls:
        call()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    result = []
    for _ in range(9):
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        result.append(start.elapsed_time(end) * 1000 / (REPLAYS * len(calls)))
    return result


def state_case(batch, dtype, rotating):
    torch.manual_seed(19)
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    mixed = torch.randn((batch, 8192), **kw) * 0.1
    a = torch.zeros((batch, 32), **kw)
    b = torch.zeros_like(a)
    log_a = torch.zeros(32, device="cuda", dtype=torch.float32)
    bias = torch.zeros_like(log_a)
    output = torch.empty((batch, 1, 32, 128), **kw)
    slots = torch.arange(batch, device="cuda", dtype=torch.int64)
    pools = [torch.zeros((batch, 32, 128, 128), dtype=dtype, device="cuda")
             for _ in range(LAYERS if rotating else 1)]
    def invoke(pool):
        return lambda: fused_recurrent_gated_delta_rule_packed_decode(
            mixed, a, b, log_a, bias, 128**-0.5, pool, output, slots, True
        )
    times = gpu_times([invoke(pools[i if rotating else 0]) for i in range(LAYERS)])
    assert output.isfinite().all().item() and pools[-1].abs().sum(dtype=torch.float32).item() > 0
    state_bytes = pools[0].numel() * pools[0].element_size()
    value = median(times)
    return {"batch": batch, "dtype": str(dtype), "mode": "rotate" if rotating else "reuse",
            "logical_state_bytes_per_launch": state_bytes * 2, "working_set_bytes": state_bytes * len(pools),
            "median_us": value, "logical_state_read_write_GBs": state_bytes * 2 / value / 1000,
            "samples_us": times}


def copy_case():
    size = 256 * 1024 * 1024
    inputs = [torch.ones(size, device="cuda", dtype=torch.uint8) for _ in range(4)]
    outputs = [torch.empty_like(t) for t in inputs]
    calls = [lambda src=src, dst=dst: dst.copy_(src) for src, dst in zip(inputs, outputs)]
    times = gpu_times(calls)
    med = median(times)
    return {"bytes_per_copy": 2 * size, "median_us": med,
            "read_write_GBs": 2 * size / med / 1000, "samples_us": times}


if __name__ == "__main__":
    started = time.monotonic()
    rows = []
    for i, batch in enumerate((1, 32, 57)):
        for j, dtype in enumerate((torch.float32, torch.bfloat16)):
            for rotating in ((False, True) if (i + j) % 2 == 0 else (True, False)):
                rows.append(state_case(batch, dtype, rotating))
                gc.collect()
    result = {"hostname": socket.gethostname(), "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "gdn": rows, "d2d": copy_case(), "wall_s": time.monotonic() - started}
    print(json.dumps(result), flush=True)
