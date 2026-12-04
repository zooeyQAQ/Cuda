"""Measure prefill and decode separately on one isolated loopback service."""
import asyncio
import json
import os
from pathlib import Path
import random
import subprocess
import time

import aiohttp


ROOT = Path(__file__).resolve().parent
URL = "http://127.0.0.1:8051"
INPUT = 1540
PREFIX = random.Random(4242).choices(range(1000, 16000), k=1472)
NSMI = ["nvidia-smi", "-i", "0"]


async def call(session, path, body=None):
    method = session.get if body is None else session.post
    kwargs = {} if body is None else {"json": body}
    async with method(URL + path, **kwargs) as response:
        if response.status != 200:
            raise RuntimeError(f"{path} status {response.status}: {(await response.text())[:300]}")
        if path in ("/metrics", "/start_profile", "/stop_profile"):
            return await response.text()
        return await response.json()


async def batch(session, bs, out, seed, cached):
    prompts = []
    prefix = PREFIX if cached else []
    for index in range(bs):
        rng = random.Random(seed * 1000 + index)
        prompts.append(prefix + rng.choices(range(1000, 16000), k=INPUT - len(prefix)))
    start = time.monotonic()
    rows = await call(session, "/generate", {
        "input_ids": prompts, "stream": False,
        "sampling_params": {"temperature": 0, "max_new_tokens": out, "ignore_eos": True},
    })
    if isinstance(rows, dict):
        rows = [rows]
    meta = [row["meta_info"] for row in rows]
    assert len(meta) == bs and all(x["prompt_tokens"] == INPUT and x["completion_tokens"] == out
                                   for x in meta), (bs, out, len(meta))
    return {"wall_s": time.monotonic() - start,
            "cached_tokens": sum(x.get("cached_tokens", 0) for x in meta), "requests": bs, "output": out}


def performance():
    return subprocess.check_output(NSMI + ["-q", "-d", "PERFORMANCE"], text=True)


async def healthy_running(session):
    for _ in range(240):
        text = await call(session, "/metrics")
        counts = [float(line.split()[-1]) for line in text.splitlines()
                  if line.startswith("sglang:num_running_reqs{")]
        if counts and sum(counts) == 57:
            return
        await asyncio.sleep(.015)
    raise RuntimeError("Did not enter running BS57")


async def profile(session, folder, steps=None):
    payload = {"output_dir": str(ROOT / folder), "activities": ["CPU", "GPU"],
               "with_stack": False, "record_shapes": False, "detailed_annotations": True}
    if steps is not None:
        payload["num_steps"] = steps
    result = await call(session, "/start_profile", payload)
    print(folder, "start", str(result)[:160], flush=True)


async def stop(session):
    await call(session, "/stop_profile", {})


async def measure(session, name, bs, out, count, cached):
    await batch(session, bs, out, 1, cached)
    before = performance()
    started = time.monotonic()
    with (ROOT / f"{name}.gpu.csv").open("w") as csv:
        sampler = subprocess.Popen(NSMI + [
            "--query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits", "--loop-ms=50",
        ], stdout=csv)
        try:
            samples = [await batch(session, bs, out, i + 10, cached) for i in range(count)]
            wall = time.monotonic() - started
        finally:
            sampler.terminate()
            sampler.wait(timeout=4)
    (ROOT / f"{name}.power-before.txt").write_text(before)
    (ROOT / f"{name}.power-after.txt").write_text(performance())
    print(name, len(samples), round(wall, 3), flush=True)
    return {"samples": samples, "wall_s": wall}


async def decode_trace(session, name, bs):
    await batch(session, bs, 103, 2, True)
    work = asyncio.create_task(batch(session, bs, 103, 3, True))
    try:
        if bs == 57:
            await healthy_running(session)
            await asyncio.sleep(.15)
        else:
            await asyncio.sleep(.075)
        await profile(session, name, 38)
        result = await work
        for _ in range(90):
            if list((ROOT / name).glob("*.trace.json.gz")):
                return result
            await asyncio.sleep(.3)
        raise RuntimeError(f"Did not get trace for {name}")
    finally:
        await work


async def main():
    async with aiohttp.ClientSession(trust_env=False, timeout=aiohttp.ClientTimeout(total=70)) as session:
        server = await call(session, "/get_server_info")
        limits = server["internal_states"][0]
        assert server["version"] == "0.5.21" and server["tp_size"] == 1
        assert server["model_path"] == os.environ["MODEL_PATH"]
        assert limits["effective_max_running_requests_per_dp"] == limits["pp_max_micro_batch_size"] == 57
        stats = {"identity": {"version": server["version"], "effective_max": 57,
                              "kv_tokens": server["max_total_num_tokens"]}}
        await batch(session, 1, 3, 0, True)
        print("VALIDATED model, limit, fixed input IDs", flush=True)
        for name, bs, out, count, cached in (
            ("prefill-bs1", 1, 1, 24, False),
            ("prefill-bs4", 4, 1, 14, False),
            ("decode-bs1", 1, 103, 8, True),
            ("decode-bs57", 57, 103, 4, True),
        ):
            stats[name] = await measure(session, name, bs, out, count, cached)
            (ROOT / "measurements.json").write_text(json.dumps(stats, indent=2) + "\n")
        await profile(session, "prefill")
        try:
            p = [await batch(session, n, 1, seed, False)
                 for seed in range(100, 106) for n in (1, 4)]
        finally:
            await stop(session)
        stats["profile_prefill"] = p
        for bs in (1, 57):
            name = f"decode-bs{bs}"
            stats[f"profile_{name}"] = await decode_trace(session, name, bs)
        (ROOT / "measurements.json").write_text(json.dumps(stats, indent=2) + "\n")
        print("CAPTURE DONE", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
