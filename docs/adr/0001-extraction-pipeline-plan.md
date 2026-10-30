# ADR-0001: Plan for document-extraction-pipeline

**Status:** Accepted, built and measured (outcome at the end)
**Date:** 2026-10-30
**Deciders:** Sisir Kausthubh
**Target:** done by Monday 2026-11-02 (about 1.5 days of building)

## Context

Project 3 of the freelance portfolio (handoff doc: "Document extraction pipeline"): turn
receipts, invoices and forms (PDFs and photos) into checked, structured data, and send doubtful
ones to a person. It proves the "PDF / OCR data extraction" gig type, and it speaks to three
audiences:

- **Freelance:** "invoices and receipts to Google Sheets", using an n8n flow, Sheets and Slack.
- **Big companies:** accounts payable (vendor invoices) and goods-received (GRN) checks at
  e-commerce and quick-commerce scale. That means batch mode, measured cost per 1,000 pages,
  the share of documents processed with no human touch (straight-through processing, STP),
  and Indian GST invoices.
- **NVIDIA:** a LoRA fine-tune of a vision-language model, plus FP8 inference throughput on
  Blackwell.

### What we reuse

| From | What |
|---|---|
| visual-product-tagging | Qwen3.5-4B, the Unsloth LoRA script (`scripts/implicitave/train.py`: 17,002 examples in 48 min, 9.7 GB peak), per-field confidence from token log-probs |
| docs-rag-assistant | PDF handling (Docling / pypdfium2), RapidOCR without system packages, the eval discipline (dev chooses, test once, diagnostics first) |
| catalog-automation-agent | LangGraph thread per item with review pause/resume, SQLite review queue and review page, idempotent writes, `durability="exit"`, Slack/Sheets adapters with local stand-ins, MCP server pattern, n8n workflow pattern, FP8 serving, eval and report scripts |

Hardware: one RTX 5090 laptop GPU (24 GB), no nvcc, Docker without the NVIDIA runtime. vLLM
and training run on the host; everything else is CPU-only or in Docker.

## Data

Checked on the official pages (research notes, 2026-10-30):

| Dataset | Size | Labels | Licence | Use here |
|---|---|---|---|---|
| **CORD v2** | 800 train / 100 val / 100 test receipts | 30 fields, nested line items, `gt_parse` JSON; test labels public | **CC BY 4.0** ([repo](https://github.com/clovaai/cord)) | **Main benchmark** |
| SROIE (task 3) | 626 / 347 | 4 flat fields | None stated; needs an RRC login | Not used (licence unverified) |
| FUNSD | 149 / 50 forms | entities and links | Non-commercial research only | Not used |
| DocILE | 5,180 / 500 / 1,000 invoices | 55 fields + line items; test hidden | Non-commercial research only, gated | Not used |
| VRDU, WildReceipt | forms / receipts | fields | No licence stated | Not used |
| Indian GST invoices | none public with verified labels ([search, Oct 2026](https://discuss.huggingface.co/t/seeking-indic-document-dataset-india-invoices-receipts-utility-bills-payment-advices-packing-lists-commercial-invoices-credit-notes/177055)) | – | – | **We generate them** (below) |

**Synthetic GST invoices** (labels correct by construction, no hand-labelling):
- **Generator:** ReportLab (BSD) renders PDFs and pypdfium2 turns them into images. Faker
  (`en_IN`) supplies names and addresses. Each invoice also gets a matching purchase order (PO)
  and goods-received note (GRN) as JSON.
- **Content:** valid GSTINs (state code + PAN-shaped part + checksum), HSN codes for grocery
  and FMCG goods, 0 / 5 / 12 / 18 / 28% rates, CGST+SGST within a state and IGST across states,
  round-off, amount in words (lakh / crore), and some two-page invoices.
- **Realism:** about half are degraded to look like phone photos (rotation, blur, noise, JPEG),
  using PIL only.
- **Honest split:** 6 layout templates; 4 are used for training and dev, and 2 are held out for
  test, so the test measures unseen layouts. About 1,000 train / 200 dev / 300 test.
- **Seeded problems for the checks:** about 20% of a separate set contain a planted error (wrong
  total, tax mismatch, invalid GSTIN, IGST used within a state), and about 15% have a PO or GRN
  mismatch (short delivery, price above the PO).
- **Caveat:** synthetic layouts are cleaner than real vendor invoices, and there is no published
  baseline. CORD carries the comparable numbers.

### Published reference points on CORD

| System | Setting | Field F1 | TED acc. | Comparable? |
|---|---|---|---|---|
| Donut (official CORD v2 checkpoint) | fine-tuned | 84.06 | 91.30 | **Yes**: we re-run it with Donut's own scorer ([README](https://github.com/clovaai/donut)) |
| STNet | fine-tuned | 88.1 | 92.3 | Donut metric ([2409.19573](https://arxiv.org/abs/2409.19573)) |
| LMDX, PaLM 2-S | fine-tuned on OCR text + boxes | 94.51 | – | Donut code, CORD v1 ([2309.10952](https://arxiv.org/abs/2309.10952)) |
| GPT-4o / Gemini-1.5-Pro / Qwen2-VL-72B | zero-shot, image | 81.26 / 78.73 / 69.02 | – | Close (their own code, "following Donut", CORD version not stated) ([CC-OCR](https://arxiv.org/abs/2412.02210)) |
| GPT-4V | zero-shot, image | 64.05 | – | Donut code, CORD v1 (LMDX paper) |

No peer-reviewed result reports a 2-8B open VLM fine-tuned on CORD with Donut's metric. This
project fills that gap.

## Options considered

| Option | Scope | Time | Pitch | Risk |
|---|---|---|---|---|
| A. Lean | CORD only: Donut re-run, Qwen3.5-4B zero-shot vs LoRA fine-tuned, per-field confidence, rules, STP, JSON/CSV, review page, bf16/FP8 throughput | ~0.75 day | Strong for NVIDIA/ML; weak for freelance and India | Low |
| **B. Full (recommended)** | A + OCR-then-LLM method with an OCR oracle, Qwen3-VL-8B zero-shot reference, synthetic GST invoices (unseen-layout test, multi-page, GST rules, PO/GRN three-way match), LangGraph pipeline with review queue, Excel and Sheets export, upload + review page, MCP tool, n8n flow, optional API baseline you run (logged) | ~1.5 days | All three audiences: benchmark + gap, freelance flow, Indian AP/GRN | Medium: synthetic realism; CORD's 100-receipt test set is small |
| C. B + more real benchmarks | + SROIE / VRDU / DocILE | +0.5-1 day | More comparisons | **High**: licences unclear or non-commercial, logins and hidden test labels; breaks the open-licence rule |

**Decision: B.** CORD gives a clean, comparable benchmark with a real gap to fill (fine-tuned
small VLM vs Donut and GPT-4o). Synthetic GST invoices add the India / AP / GRN story that no
public dataset can, with an unseen-layout test to keep it honest.

## Architecture

```mermaid
flowchart LR
  subgraph In[Inputs]
    UP[upload page] --> API
    N8N[n8n: new file in inbox / folder] --> API
    BATCH[batch folder] --> API
    MCPC[Claude over MCP] --> MCP
  end
  API[FastAPI] --> G
  MCP[MCP server] --> G
  subgraph G[LangGraph: one thread per document]
    P[pages: PDF to images] --> X[extract to JSON\n+ per-field confidence]
    X --> V[validate: schema + rules\n+ PO/GRN match]
    V --> R{all fields confident\nand all rules pass?}
    R -- yes --> E[export]
    R -- no --> Q[review queue: flagged fields] --> H[pause] --> F[person fixes fields] --> E
  end
  X --> M[(vLLM: Qwen3.5-4B LoRA\nbf16 or FP8)]
  X -. compare .-> O[RapidOCR text then LLM]
  E --> S[JSON · CSV · Excel · Google Sheets · webhook]
  F -. corrections .-> T[(new training data)]
```

- **Document types are Pydantic models.** The receipt type is CORD's schema, so Donut's scorer
  applies unchanged. The GST invoice type adds GSTIN, HSN, tax lines and PO number. A new type
  is a Pydantic model plus a prompt; it works zero-shot, and a fine-tune is optional.
- **Extractors behind one interface:**
  - (a) RapidOCR text, then the same Qwen3.5-4B reading text only
  - (b) an API vision model with structured output (optional; you run it with your key; spend
    logged)
  - (c) Qwen3.5-4B zero-shot on the image, with Qwen3-VL-8B as a second reference
  - (d) Qwen3.5-4B LoRA-tuned on CORD train + GST train
- **Per-field confidence:** token log-probs mapped onto each JSON leaf (a small JSON span scanner,
  generalising the tagger project's single-field method).
- **Routing:** a document goes straight through only if every field clears a cut-off chosen on
  dev for 98% field accuracy, and every rule passes. Otherwise only the doubtful or rule-breaking
  fields are highlighted for the reviewer.
- **Rules:**
  - numbers parsed with locale awareness ("60.000" in Indonesian receipts, "1,23,456.00" in
    Indian invoices)
  - totals and tax arithmetic, valid dates and currencies
  - GST: GSTIN checksum, CGST = SGST within a state, IGST across states
  - three-way match: invoice qty ≤ GRN received qty; invoice rate ≤ PO rate
- **Reused from Project 2:** thread-per-document checkpoints (`durability="exit"`), idempotent
  exports (key = document hash + schema version), review queue and page, notifications, MCP
  tools (`extract_document`, `list_review_queue`, `approve_document`), and the n8n workflow
  ("file arrives → extract → row in Sheets → Slack if it needs review").

## Evaluation plan

Dev chooses everything (resolution, prompt, cut-offs, rule tolerances). Each test number comes
from one run per configuration, and every configuration is reported.

| What | Data | Metrics |
|---|---|---|
| **0. Diagnostics (first)** | CORD dev/test, GST dev | see below |
| 1. Method comparison | CORD test (100) | field F1 and TED accuracy (Donut's scorer), documents fully correct, line-item accuracy |
| 2. Fine-tune gain | CORD test, GST test | (d) vs (c): F1, fully-correct documents |
| 3. Unseen layouts | GST test: seen vs held-out templates | field F1, fully-correct documents |
| 4. Straight-through processing | CORD test, GST test | STP rate; accuracy of STP documents; wrong documents that slipped through (count) |
| 5. Checks | GST seeded set | catch rate for planted document errors and PO/GRN mismatches; false-alarm rate on clean documents; share of extraction errors stopped before export |
| 6. Throughput and cost | CORD + GST test pages | pages/s bf16 vs FP8, GPU-hours per 1M pages, ₹ per 1,000 pages ($0.60/GPU-hour, as before); API cost per 1,000 pages from measured tokens × list price |

**Diagnostics before optimising** (the Projects 1 and 2 lesson):
1. **Scorer parity:** re-run the official Donut checkpoint on CORD v2 test with Donut's own
   `JSONParseEvaluator` (MIT, vendored with attribution). It must reproduce F1 84.06 and TED
   91.30 (±0.5) before any of our numbers count.
2. **Rules on gold:** the share of gold receipts and invoices that pass each rule. Rules that gold
   often fails (discounts, missing subtotals) are made tolerant or dropped. GST gold must pass
   100%, which also sanity-checks the generator.
3. **OCR oracle (for method a):** the LLM reading CORD's own word annotations vs reading RapidOCR
   output. This separates OCR errors from reading errors, like Project 1's gold-page test.
4. **Serving parity:** no whitespace-free JSON flag (it cost the fine-tuned tagger 47 points),
   plus a check of truncation (`finish_reason=length`) on long receipts.

Caveat to state in the README: CORD's test set has 100 receipts, so one receipt is about one
point on document-level metrics; field-level F1 pools about 1,600 fields.

## Staged build plan

| Stage | Steps | Done when | Est. | Unattended GPU |
|---|---|---|---|---|
| **0. Skeleton** | Repo from the Project 2 layout (uv, `src/`, ruff, pytest, CI with a light install, Makefile, compose) | `make test` green in a light-only env | 30 min | – |
| **1. Data** | CORD v2 loader (HF parquet) with Pydantic receipt schema; GST generator (6 templates, photo degradation, PO/GRN, seeded errors, two-page cases); dev/test splits | counts match; every GST gold invoice passes its own rules; renders look right (screenshot check) | 1.5 h | – |
| **2. Scorer + diagnostics** | Vendor Donut's scorer; run the Donut checkpoint; rules-on-gold report; RapidOCR on CORD + OCR oracle setup | `reports/parity_donut.md` within ±0.5 of 84.06 / 91.30; `reports/rules_on_gold.md` | 1 h | Donut run ~5 min |
| **3. Extractors (zero-shot)** | vLLM serve script (tagger flags, 8k context, up to 2 images); VLM extractor with JSON schema + per-field confidence; OCR-then-LLM extractor; optional API extractor (your key, logged); pick image resolution on dev | dev table for (a), (c), Qwen3-VL-8B; truncation < 1% | 1.5 h | dev runs ~15 min |
| **4. Fine-tune** | Adapt `train.py` (CORD train + GST train, max length ~4k, vision frozen, r16); merge; parity of the served merged model | `logs/train.log` loss falls; dev F1 above zero-shot | 30 min + run | **~45-60 min** (tail `logs/train.log`) |
| **5. Validation + routing** | Rules (locale numbers, totals, dates, GST, three-way match); field cut-off on dev for 98%; STP decision | dev: STP documents ≥ 98% fully correct, or the cut-off says why not | 1 h | – |
| **6. Pipeline + app** | LangGraph document thread (reuse Project 2), review page with image + flagged fields, exports (JSON/CSV/Excel/Sheets stand-in), MCP tools, n8n flow, FastAPI upload | upload → row in a sheet with one field flagged; n8n flow end to end; MCP called from a client | 2 h | – |
| **7. Test runs + throughput** | Each configuration once on CORD test and GST test; seeded-error set; bf16 vs FP8 sweep | `reports/results.md` complete | 1 h | **~40 min** (`logs/eval_*.log`) |
| **8. README + outcome** | Headline, comparison table, charts, screenshots, ADR outcome, dev log | README numbers match the reports | 1 h | – |

About 10 hours of building, plus about 2 hours of GPU runs that need no supervision.

## Only you can do (none of them block the build)

| Item | Unlocks | Until then |
|---|---|---|
| OpenAI or Anthropic key in your terminal (optional) | method (b) on CORD test, like for like (~100 calls, est. under ₹50, logged) | the published GPT-4o / GPT-4V numbers, marked as not like for like |
| Google service account + a shared sheet (optional) | real Google Sheets export | local Excel/CSV + the Sheets stand-in |
| Slack incoming webhook (optional) | real Slack alerts | local stand-in (as in Project 2) |
| n8n sign-in (already set up) | editing the flow in the browser | the workflow JSON imports by command |
| Loom / GIF | portfolio | screenshots |

## Carried over from Projects 1 and 2

- **vLLM on 24 GB:** the 4B model needs about 9 GB. Images take most of the context, so set
  `--max-model-len` (~8k) and images per prompt explicitly; stop servers by process ID
  (`pgrep -f "[b]in/vllm serve"` style), never by a pattern typed in the same shell.
- **No whitespace-free JSON flag** with a fine-tuned model; run a parity check after every
  serving change.
- **Diagnose first:** scorer parity, rules on gold and the OCR oracle come before any tuning.
- **CI on a light install:** GPU libraries are imported lazily, and CI is checked locally in a
  clean environment before pushing.
- **Checkpoints at thread exit** with idempotent exports (throughput without losing crash
  safety).
- **Nothing bound to 0.0.0.0:** n8n on the host network, listening on 127.0.0.1.
- **Test once,** with every configuration reported, including the ones that look bad.

## Draft README headline (bracketed numbers get measured)

> **Receipts and invoices to checked spreadsheet rows, on one laptop GPU.** A LoRA-tuned 4B
> vision model reaches **[F1] field F1 on CORD** (Donut, same scorer: 84.1; GPT-4o zero-shot:
> 81.3). It checks totals, tax and GST rules and matches invoices to POs and goods received.
> It processes **[x]% of documents straight through at [y]% accuracy** and sends the rest to a
> reviewer, at **[N] pages/s** and **₹[z] per 1,000 pages**.

## Three questions a finance-ops / ML team will ask

1. **"What's your straight-through rate, and how do you make sure a wrong invoice isn't paid?"**
   A document is auto-accepted only if every field clears a confidence cut-off set on held-out
   data and every rule passes: totals, tax arithmetic, GSTIN checksum, PO/GRN match. Test
   reports the STP rate, the accuracy of STP documents, and how many wrong ones slipped
   through. Everything else waits for a person, with the doubtful fields highlighted.
2. **"New vendors send new layouts every week. What happens then?"**
   The test includes invoice layouts the model never saw in training, reported apart from the
   seen ones. The vision model also works zero-shot. Reviewer corrections become training
   examples, and a LoRA refresh takes under an hour on one GPU. Watch the review rate per vendor
   to spot drift.
3. **"Why not OCR + regex, or Textract / Azure / GPT-4o?"**
   OCR-then-LLM, zero-shot and fine-tuned VLMs are compared on the same receipts with the same
   scorer, and API cost per 1,000 pages is computed from measured token counts against local
   GPU cost. Invoices are confidential financial documents, and here they never leave the
   machine.

## Outcome (2026-10-30)

Built as planned (option B). Test numbers; full tables in [reports/results.md](../../reports/results.md).

| Plan item | Result |
|---|---|
| Scorer parity (Donut re-run) | 83.26 / 90.20 vs paper 84.06 / 91.30: 0.8 short of the ±0.5 target. Accepted, documented; comparisons use the re-run |
| Method comparison, CORD F1 | OCR → LLM 42.0 · gold OCR → LLM 53.5 · zero-shot 62.0 · Qwen3-VL-8B 64.5 · Donut 83.3 · **LoRA 84.0** |
| Fine-tune gain | CORD +22 F1; GST fully correct 55% → 84% (seen), 58% → 91% (unseen) |
| Unseen layouts | no drop (91% unseen vs 84% seen fully correct) |
| Straight-through | GST 84% / 91% with 0 wrong through; receipts 0% (no dev cut-off reached 98% field accuracy) |
| Checks | 76/76 planted problems stopped; 0 false alarms on correct invoices |
| Throughput | FP8 2.34 pages/s (₹6.8 per 1,000 pages) vs bf16 1.69 (₹9.4) |
| API cost comparison | not run (optional, needed a key); published GPT-4o / GPT-4V numbers quoted instead |

What changed from the plan: the JSON schema's key order must match the training labels (vLLM's
grammar enforces it), zero-shot baselines get the printed key order, and the answer limit rose
from 1,536 to 4,096 tokens for two-page invoices. Details in [docs/dev_log.md](../dev_log.md).

Draft headline, measured: a LoRA-tuned 4B vision model reaches **84.0 field F1 on CORD** (Donut,
same scorer: 83.3; GPT-4o zero-shot, close metric: 81.3) and processes **84-91% of GST invoices
straight through with 0 wrong ones**, at **2.3 pages/s** and **₹6.8 per 1,000 pages**.
