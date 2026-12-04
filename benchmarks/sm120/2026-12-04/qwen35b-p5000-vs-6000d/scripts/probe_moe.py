"""Replay the MoE expert path with identical deterministic routing."""
import json
import os
from statistics import median
import torch

from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from probe import gpu_times


set_global_server_args_for_scheduler(ServerArgs(
    model_path=os.environ["MODEL_PATH"], tp_size=1,
    attention_backend="flashinfer", moe_runner_backend="triton",
))
torch.manual_seed(42)
w1 = (torch.randn((256, 1024, 2048), device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
w2 = (torch.randn((256, 2048, 512), device="cuda", dtype=torch.bfloat16) * 0.02).to(torch.float8_e4m3fn)
s1 = torch.ones((256, 8, 16), device="cuda", dtype=torch.float32)
s2 = torch.ones((256, 16, 4), device="cuda", dtype=torch.float32)
cfg = MoeRunnerConfig(num_experts=256, num_local_experts=256)
rows = []
for m in (57, 4624):
    x = torch.randn((m, 2048), device="cuda", dtype=torch.bfloat16)
    ordinal = torch.arange(m, device="cuda", dtype=torch.int32)
    experts = (ordinal[:, None] * 13 + torch.arange(8, device="cuda", dtype=torch.int32) * 29) % 256
    routes = StandardTopKOutput(torch.full((m, 8), 0.125, device="cuda"), experts, None)
    def run():
        return fused_moe(x, w1, w2, routes, cfg, use_fp8_w8a8=True,
                         w1_scale=s1, w2_scale=s2, block_shape=[128, 128])
    assert run().isfinite().all().item()
    samples = gpu_times([run] * 4)
    rows.append({"tokens": m, "samples_us": samples, "median_us": median(samples)})
print(json.dumps({"gpu": torch.cuda.get_device_name(), "moe": rows}), flush=True)
