#!/usr/bin/env bash
# Every evaluation run after fine-tuning, unattended (~2.5 h). Log: logs/run_evals.log
# Choices (routing cut-offs, rules) are made on DEV first; each TEST set is run once per model.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FT="$PWD/outputs/docx-qwen35-4b-merged"
X="$PY scripts/run_extract.py"

serve() {  # $1 model, then optional env (QUANT=fp8)
  kill $(pgrep -f "[b]in/vllm serve") 2>/dev/null; sleep 10
  env MODEL="$1" ${2:-} scripts/serve_vlm.sh &
  for _ in $(seq 450); do curl -sf localhost:8000/v1/models >/dev/null && return 0; sleep 2; done
  echo "vLLM did not start ($1)"; exit 1
}

echo "== 1. base model, zero-shot, test (once)"
serve Qwen/Qwen3.5-4B
$X --dataset cord --split test --method vlm --tag zs
$X --dataset cord --split test --method ocr_oracle --tag zs
$X --dataset cord --split test --method ocr --tag zs
# untrained models follow the printed field order (docs/dev_log.md #6)
$X --dataset gst --split test_seen --method vlm --page-order --tag zs_po
$X --dataset gst --split test_unseen --method vlm --page-order --tag zs_po

echo "== 2. fine-tuned (bf16): dev, routing choice, then test (once)"
serve "$FT"
$X --dataset cord --split dev --method vlm --model "$FT" --tag ft
$X --dataset gst --split dev --method vlm --model "$FT" --tag ft
$PY scripts/eval_routing.py --choose --cord outputs/predictions/cord_dev_vlm_ft.jsonl \
  --gst outputs/predictions/gst_dev_vlm_ft.jsonl
$X --dataset cord --split test --method vlm --model "$FT" --tag ft
$X --dataset gst --split test_seen --method vlm --model "$FT" --tag ft
$X --dataset gst --split test_unseen --method vlm --model "$FT" --tag ft
$X --dataset gst --split checks --method vlm --model "$FT" --tag ft
$PY scripts/eval_routing.py --cord outputs/predictions/cord_test_vlm_ft.jsonl \
  --gst outputs/predictions/gst_test_seen_vlm_ft.jsonl outputs/predictions/gst_test_unseen_vlm_ft.jsonl \
  --checks outputs/predictions/gst_checks_vlm_ft.jsonl
$PY scripts/eval_throughput.py --label ft-bf16 --model "$FT"

echo "== 3. fine-tuned (FP8)"
serve "$FT" QUANT=fp8
$X --dataset cord --split test --method vlm --model "$FT" --tag ft-fp8
$X --dataset gst --split test_seen --method vlm --model "$FT" --tag ft-fp8
$X --dataset gst --split test_unseen --method vlm --model "$FT" --tag ft-fp8
$PY scripts/eval_throughput.py --label ft-fp8 --model "$FT"

echo "== 4. Qwen3-VL-8B zero-shot (reference)"
serve Qwen/Qwen3-VL-8B-Instruct GPU_UTIL=0.9
$X --dataset cord --split test --method vlm --model Qwen/Qwen3-VL-8B-Instruct --tag qwen3vl8b
$X --dataset gst --split test_seen --method vlm --page-order --model Qwen/Qwen3-VL-8B-Instruct --tag qwen3vl8b_po
$X --dataset gst --split test_unseen --method vlm --page-order --model Qwen/Qwen3-VL-8B-Instruct --tag qwen3vl8b_po
kill $(pgrep -f "[b]in/vllm serve") 2>/dev/null

echo "== 5. scores"
$PY scripts/score.py outputs/predictions/cord_test_*.jsonl outputs/predictions/gst_test_*.jsonl \
  outputs/predictions/cord_dev_vlm_ft.jsonl outputs/predictions/gst_dev_vlm_ft.jsonl
echo "evals done"
