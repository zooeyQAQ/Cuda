"""Verify board memory interface and repeat the original D2D test."""
import ctypes
import json
from statistics import median
import threading

import torch


ROUNDS, COPIES, SIZE = 3, 4, 256 * 1024 * 1024
nvml = ctypes.CDLL("libnvidia-ml.so.1")
assert nvml.nvmlInit_v2() == 0
handle = ctypes.c_void_p()
assert nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(handle)) == 0


def read_uint(name, *args):
    value = ctypes.c_uint()
    rc = getattr(nvml, name)(handle, *args, ctypes.byref(value))
    assert rc == 0, (name, rc)
    return value.value


def replay_copy(data):
    inputs = [data() for _ in range(COPIES)]
    outputs = [torch.empty_like(x) for x in inputs]

    def copy_all():
        for source, destination in zip(inputs, outputs):
            destination.copy_(source)

    copy_all()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        copy_all()
    for _ in range(10):
        graph.replay()
    torch.cuda.synchronize()
    clocks = []
    stop = threading.Event()

    def sample_clock():
        while not stop.is_set():
            clocks.append(read_uint("nvmlDeviceGetClockInfo", 2))
            stop.wait(0.018)

    sampler = threading.Thread(target=sample_clock)
    sampler.start()
    evt0 = torch.cuda.Event(enable_timing=True)
    evt1 = torch.cuda.Event(enable_timing=True)
    us = []
    try:
        for _ in range(9):
            evt0.record()
            for _ in range(12):
                graph.replay()
            evt1.record()
            evt1.synchronize()
            us.append(evt0.elapsed_time(evt1) * 1000 / (12 * COPIES))
    finally:
        stop.set()
        sampler.join()
    assert torch.equal(inputs[0][::251], outputs[0][::251])
    return {"samples_us_per_copy": us, "median_us_per_copy": median(us),
            "effective_read_write_GBs": 2 * SIZE / median(us) / 1000,
            "nvml_mem_clock_samples_mhz": clocks}


if __name__ == "__main__":
    bus = read_uint("nvmlDeviceGetMemoryBusWidth")
    max_clk = read_uint("nvmlDeviceGetMaxClockInfo", 2)
    torch.manual_seed(42)
    fill = lambda: torch.ones(SIZE, dtype=torch.uint8, device="cuda")
    random_bytes = lambda: torch.randint(0, 256, (SIZE,), dtype=torch.uint8, device="cuda")
    rows = {"ones": [], "random": []}
    for i in range(ROUNDS):
        for label, data in (("ones", fill), ("random", random_bytes))[::(-1 if i % 2 else 1)]:
            rows[label].append(replay_copy(data))
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                      "bus_bits_nvml": bus, "max_memory_clock_mhz_nvml": max_clk,
                      "theoretical_GBs": (bus / 8) * (2 * max_clk / 1000),
                      "copy_bytes_each_way": SIZE, "copy_pairs_per_replay": COPIES,
                      "copy_measurements": rows}, indent=2))
