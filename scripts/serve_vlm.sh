#!/usr/bin/env bash
# Serve a vision-language model on vLLM's OpenAI-compatible API at 127.0.0.1:8000.
#   MODEL: Hugging Face id or local path (default: Qwen3.5-4B; the fine-tuned model is in outputs/)
#   QUANT=fp8 for FP8 weights   GPU_UTIL (default 0.85)   Log: logs/vllm.log
# No whitespace-free JSON flag. Tried on CORD dev: Qwen3.5-4B then answered "{}" for 95% of
# receipts (its first token "{" + newline is banned, so the grammar's best option is "}").
# Without it, zero-shot pads with spaces until max_tokens on 3-7% of receipts (counted as
# failures). The fine-tuned model is trained on compact JSON, so it writes compact JSON itself.
set -euo pipefail
VLLM="${VLLM:-$HOME/catalog-vlm-cascade/.venv-serve/bin/vllm}"
MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no CUDA toolkit (nvcc) on this machine
extra=()
[ -n "${QUANT:-}" ] && extra+=(--quantization "$QUANT")
mkdir -p logs
exec "$VLLM" serve "$MODEL" --host 127.0.0.1 --port 8000 \
  --max-model-len "${MAX_LEN:-12288}" --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
  --max-num-seqs "${MAX_SEQS:-32}" \
  --limit-mm-per-prompt '{"image": 2}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' "${extra[@]}" > logs/vllm.log 2>&1
