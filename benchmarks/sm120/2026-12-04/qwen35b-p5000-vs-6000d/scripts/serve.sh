#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?Set MODEL_PATH to the Qwen3.6-35B-A3B-FP8 checkpoint}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NO_PROXY=127.0.0.1,localhost
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

exec "${PYTHON:-python3}" -m sglang.launch_server \
  --model-path "$MODEL_PATH" --tp-size 1 --host 127.0.0.1 --port 8051 \
  --served-model-name agent_35b --context-length 8192 --max-running-requests 128 \
  --mem-fraction-static 0.85 --max-mamba-cache-size "${MAMBA_SLOTS:-289}" \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  --json-model-override-args '{"language_model_only":true}' --enable-metrics \
  --attention-backend flashinfer --linear-attn-prefill-backend triton \
  --linear-attn-decode-backend "${GDN_DECODE_BACKEND:-triton}" \
  --linear-attn-verify-backend triton --mamba-ssm-dtype "${SSM_STATE_DTYPE:-float32}"
