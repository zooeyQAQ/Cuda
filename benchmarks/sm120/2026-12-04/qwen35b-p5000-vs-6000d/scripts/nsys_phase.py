"""Capture device-level counters separately from Torch Profiler runs."""
import asyncio
import json
from pathlib import Path
import sqlite3
from statistics import mean, median
import sys
import time

import aiohttp
from capture import batch, healthy_running


METRICS = {
    "gpc_hz": "GPC Clock Frequency [MHz]",
    "sm_active_pct": "SMs Active [Throughput %]",
    "sm_issue_pct": "SM Issue [Throughput %]",
    "tensor_active_pct": "Tensor Active [Throughput %]",
    "dram_read_pct": "DRAM Read Bandwidth [Throughput %]",
}


async def run(phase):
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=45)) as session:
        if phase == "prefill-bs4":
            await batch(session, 4, 1, 499, False)
            start = time.time_ns()
            for seed in range(500, 516):
                await batch(session, 4, 1, seed, False)
            end = time.time_ns()
        else:
            await batch(session, 57, 103, 498, True)
            work = asyncio.create_task(batch(session, 57, 103, 499, True))
            await healthy_running(session)
            await asyncio.sleep(.18)
            start = time.time_ns()
            await work
            end = time.time_ns()
        Path(f"{phase}.window.json").write_text(json.dumps({"start": start, "end": end}) + "\n")


def summarize(phase):
    window = json.loads(Path(f"{phase}.window.json").read_text())
    with sqlite3.connect(f"file:{phase}.sqlite?mode=ro", uri=True) as db:
        epoch, = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
        ids = dict(db.execute("SELECT metricName, metricId FROM TARGET_INFO_GPU_METRICS"))
        result = {}
        for key, field in METRICS.items():
            values = [value for value, in db.execute(
                "SELECT value FROM GPU_METRICS WHERE metricId=? AND timestamp BETWEEN ? AND ?",
                (ids[field], window["start"] - epoch, window["end"] - epoch),
            )]
            if len(values) < 1000:
                raise RuntimeError(f"incomplete GPU metric {key}: {len(values)}")
            result[key] = {"n": len(values), "mean": mean(values), "median": median(values)}
    Path(f"{phase}.counters.json").write_text(json.dumps(result, indent=2) + "\n")
    print(phase, result, flush=True)


if __name__ == "__main__":
    action, phase = sys.argv[1:]
    if action == "summarize":
        summarize(phase)
    else:
        asyncio.run(run(phase))
