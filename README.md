# document-extraction-pipeline

**Receipts and Indian GST invoices to checked spreadsheet rows, on one laptop GPU.** A
fine-tuned 4B vision model reads the document, business rules check it (totals, tax, GSTIN,
purchase order and goods received), and only the documents that are certain skip a person.
The rest wait in a review page with the doubtful fields highlighted.

Measured on held-out test sets; every threshold was chosen on separate dev data:

- **CORD receipts: 84.0 field F1, level with Donut (83.3 re-run on the same scorer, 84.1 in
  its paper)** and 11 points more line items fully right (77.3% vs 66.5%). Zero-shot, the same
  model scores 62.0. Not state of the art: STNet reports 88.1.
- **GST invoices: 84% / 91% fully correct on seen / never-seen layouts** (zero-shot: 55% /
  58%; Qwen3-VL-8B zero-shot: 65% / 62%). Every remaining error is a misread GSTIN.
- **84-91% of invoices go straight through with 0 wrong ones slipping past;** the GSTIN
  checksum rule stops every misread. **76 of 76 planted problems** (wrong totals, tax errors,
  short deliveries, prices above the PO) stopped, with 0 false alarms on correct invoices.
- **2.3 pages/s with FP8 weights** on an RTX 5090 laptop GPU (1.7 with bf16, same accuracy on
  receipts), about **₹6.8 per 1,000 pages**.

![Results](reports/results.png)

## How it works

```mermaid
flowchart LR
  subgraph In
    N8N[n8n: new file] --> API
    UP[upload / batch] --> API
    MCPC[Claude Desktop / Code] --> MCP
  end
  API[FastAPI] --> G
  MCP[MCP server] --> G
  subgraph G[LangGraph: one thread per document]
    E[extract] --> C{rules + confidence}
    C -- all pass --> X[export]
    C -- doubt --> Q[review queue] --> P[pause] --> A[person corrects] --> X
  end
  E --> V[vLLM: fine-tuned Qwen3.5-4B<br/>bf16 or FP8]
  X --> O[JSON · CSV · Excel]
  Q --> S[review page · Slack]
```

1. **Extract.** The page images (PDFs are split into pages) go to a fine-tuned Qwen3.5-4B,
   which answers in JSON constrained by a schema. Each field gets a confidence from the token
   probabilities of its value.
2. **Check.** Receipts: item lines add up to the subtotal, subtotal to total, cash minus total
   is the change. GST invoices: GSTIN checksum (mod-36), quantity × rate, line totals, CGST+SGST
   inside one state vs IGST across states, tax amounts, grand total, date. With a PO and goods
   received note (GRN): PO number, billed price vs PO price, billed quantity vs received.
3. **Route.** Straight through only if every field clears the confidence cut-off **and** every
   rule passes. Otherwise the thread pauses for a person, with the failing rules shown.
4. **Export safely.** Exports are keyed by a hash of the pages + document type + schema
   version, so a re-run or a replayed approval writes once. Paused documents survive restarts
   (SQLite checkpoints).

| Review queue | One document: misread GSTIN caught by the checksum |
|---|---|
| ![queue](docs/img/review_queue.png) | ![gstin](docs/img/review_gstin.png) |

## Data

- **[CORD v2](https://github.com/clovaai/cord)** (CC BY 4.0): 800 train / 100 dev / 100 test
  Indonesian receipts with verified labels and a published baseline (Donut).
- **Synthetic GST invoices** (`src/docx_extract/gst.py`; no public labelled set exists): six
  layouts, valid GSTINs, Indian number grouping, amounts in words, 10% two-page invoices, photo
  effects (rotation, blur, noise, JPEG). Templates 5-6 appear only in test, to measure new
  vendor layouts. Each invoice has a matching PO and GRN; a "checks" set plants six kinds of
  problems in 38% of its invoices. Products and GST rates are illustrative.

Caveats: CORD's test set is 100 receipts (one receipt = one point on "fully correct").
Synthetic invoices are cleaner than real scans; read the GST numbers as an upper bound and the
seen-vs-unseen comparison as the signal.

## Results

Full tables, published baselines and how to read them: [reports/results.md](reports/results.md).
What went wrong on the way and how it was found: [docs/dev_log.md](docs/dev_log.md) (a schema
key order that broke the fine-tuned model's JSON, an answer limit that cut off every two-page
invoice, rules that flagged correct receipts).

Receipts are the honest weak spot: no confidence cut-off reached 98% field accuracy on dev, so
every receipt goes to a reviewer, pre-filled. Invoices work because the GSTIN checksum and the
arithmetic make errors visible.

## Run it

Python 3.12, an NVIDIA GPU with 24 GB, `uv`, Docker (only for n8n).

```bash
make setup          # .venv for the app and evaluation (CPU)
make data           # CORD v2 download + 1,700 synthetic invoices -> data/ (~3 min)
make train          # LoRA fine-tune, ~35 min (Unsloth env; see scripts/train.py)
make serve-ft       # the fine-tuned model on vLLM, FP8, 127.0.0.1:8000
make api            # API + review page on 127.0.0.1:8080 (/docs, /review/ui)
```

```bash
curl -X POST 127.0.0.1:8080/documents -H "X-API-Key: $DOCX_API_KEY" \
  -F file=@invoice.pdf -F doc_type=gst_invoice
```

- **Evaluation:** `scripts/run_evals.sh` reproduces every number (~2.5 h, unattended); `scripts/score.py`, `scripts/eval_routing.py`, `scripts/eval_throughput.py`.
- **n8n:** `make up && make n8n-import` loads a flow (webhook → extract → Slack if it needs
  review) on 127.0.0.1:5679.
- **MCP:** `docx-extract-mcp` exposes `extract_document`, `list_review_queue` and
  `approve_document` to Claude Desktop / Claude Code or any MCP client.
- **New document type:** add a schema and an instruction to `src/docx_extract/doctypes.py`; it
  works zero-shot, and fine-tuning on examples is optional.

Plan and decisions: [docs/adr/0001-extraction-pipeline-plan.md](docs/adr/0001-extraction-pipeline-plan.md).

Author: Sisir Kausthubh. Licence: MIT. Donut's evaluator is vendored under its MIT licence.
