.PHONY: setup up down data serve serve-ft train api n8n-import test lint

PY := .venv/bin/python
# fine-tuned model (make train)
FT := $(CURDIR)/outputs/docx-qwen35-4b-merged

setup:  ## Create .venv (CPU only; vLLM and training use their own environments)
	~/.local/bin/uv venv --allow-existing --python 3.12 .venv
	~/.local/bin/uv pip install --python $(PY) -e ".[data,dev,sheets]"

up:  ## Start n8n (Docker)
	docker compose up -d

down:
	docker compose down

test:
	$(PY) -m pytest -q

lint:
	$(PY) -m ruff check .

data:  ## CORD v2 export + synthetic GST invoices -> data/
	$(PY) scripts/build_data.py 2>&1 | tee logs/build_data.log

serve:  ## Vision-language model on vLLM at :8000 (MODEL=..., QUANT=fp8); log: logs/vllm.log
	scripts/serve_vlm.sh

serve-ft:  ## The fine-tuned model in FP8 (what the app uses); log: logs/vllm.log
	MODEL=$(FT) QUANT=fp8 scripts/serve_vlm.sh

train:  ## LoRA fine-tune (training env); log: logs/train.log
	~/catalog-vlm-cascade/.venv-train/bin/python scripts/train.py > logs/train.log 2>&1

api:  ## API + review page at http://127.0.0.1:8080 (/docs, /review/ui); needs `make serve-ft`
	DOCX_MODEL=$(FT) $(PY) -m uvicorn docx_extract.api:app --host 127.0.0.1 --port 8080

n8n-import:  ## Load and activate the n8n workflow (n8n on 127.0.0.1:5679)
	docker compose exec -T n8n n8n import:workflow --input=/home/node/workflows/new_document_workflow.json
	docker compose exec -T n8n n8n update:workflow --id=docxNewDocument --active=true
	docker compose restart n8n
