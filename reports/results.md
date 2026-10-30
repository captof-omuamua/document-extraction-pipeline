# Results

All numbers are on held-out test sets, each run once per configuration. Every choice (image size,
key order, answer limit, routing cut-off, which rules to use) was made on dev data. Scorer: Donut's
own `JSONParseEvaluator` (vendored, MIT). Raw numbers: `reports/*.json`.

![results](results.png)

## 1. CORD v2 receipts (100 test receipts)

| Method | Field F1 | TED acc | Fully correct | Line items right |
|---|---|---|---|---|
| **Qwen3.5-4B + LoRA (ours), bf16** | **83.97** | **91.45** | 35% | **77.3%** |
| Qwen3.5-4B + LoRA (ours), FP8 | 84.13 | 90.94 | 34% | 77.7% |
| Donut, official CORD checkpoint, re-run here | 83.26 | 90.20 | 35% | 66.5% |
| Qwen3-VL-8B, zero-shot | 64.46 | 66.75 | 0% | 63.7% |
| Qwen3.5-4B, zero-shot | 61.97 | 65.53 | 0% | 53.0% |
| CORD's gold OCR words → Qwen3.5-4B (text only) | 53.55 | 54.33 | 0% | 34.7% |
| RapidOCR → Qwen3.5-4B (text only) | 42.04 | 43.22 | 0% | 19.1% |

Published numbers for context (not all like for like):

| Model | Field F1 | Comparable? |
|---|---|---|
| Donut (paper) | 84.06 | same checkpoint; our re-run gives 83.26 (see dev log) |
| STNet (2024) | 88.1 | Donut metric, fine-tuned; **better than ours** |
| GPT-4o, zero-shot (CC-OCR) | 81.26 | close: own code "following Donut" |
| GPT-4V, zero-shot (LMDX paper) | 64.05 | Donut code, CORD v1 |

**Reading it:** fine-tuning a 4B vision model for 33 minutes matches Donut on field F1 and gets
11 points more line items fully right. It is not state of the art (STNet 88.1). "Fully correct"
is low for every method because CORD receipts carry ~16 fields each, and one wrong character
fails the receipt. One receipt = one point on that column (100 receipts).

Zero-shot models lose mostly on CORD's conventions (which fields to fill and how), which
fine-tuning teaches. Text-only methods lose even with perfect OCR: plain text drops the layout
that says which price belongs to which item.

## 2. Synthetic Indian GST invoices (150 seen-layout + 150 unseen-layout test invoices)

Templates 5 and 6 are never seen in training. 10% of invoices run to two pages (36-40 items).

| Method | Seen: F1 | Seen: fully correct | Unseen: F1 | Unseen: fully correct |
|---|---|---|---|---|
| **Qwen3.5-4B + LoRA (ours), bf16** | **99.70** | **84.0%** | **99.82** | **90.7%** |
| Qwen3.5-4B + LoRA (ours), FP8 | 99.63 | 80.7% | 99.72 | 84.7% |
| Qwen3-VL-8B, zero-shot | 99.28 | 65.3% | 99.21 | 62.0% |
| Qwen3.5-4B, zero-shot | 98.91 | 55.3% | 98.97 | 58.0% |

Every model gets 100% of line items right. **Every remaining fine-tuned error (41 fields over
300 invoices) is one misread GSTIN character** (S/5, I/1, Z/2, B/8, O/Q). The GSTIN checksum rule
catches all of them (next section). Zero-shot models were given the field order they do best with
(printed order); see dev log #6.

Caveat: these invoices are generated, so they are cleaner than real scans even with the photo
effects; treat the absolute numbers as an upper bound and the seen-vs-unseen gap as the signal.

## 3. Straight-through processing (fine-tuned model, test)

A document skips review only if **every** field clears the confidence cut-off (chosen on dev for
98% field accuracy) **and** every rule passes.

| | Documents | Straight through | Of those, fully correct | Wrong ones that got through |
|---|---|---|---|---|
| GST, seen layouts | 150 | **84%** (126) | 100% | **0** |
| GST, unseen layouts | 150 | **90.7%** (136) | 100% | **0** |
| CORD receipts | 100 | 0% | – | 0 |

- **GST:** the rules do the work. Each wrong invoice broke the GSTIN checksum, so every wrong one
  was stopped and every right one went through. The dev-chosen confidence cut-off is low (0.066):
  confidence alone did not separate errors.
- **Receipts:** no confidence cut-off reaches 98% field accuracy on dev (the cut-off needed was
  0.9996), and CORD receipts have no checksum-like fields, so **every receipt goes to a person**.
  Honest outcome: on receipts the system is a pre-filler for a reviewer, not an auto-accepter.

## 4. Planted problems (GST "checks" set, 200 invoices, 76 with a planted problem)

Wrong totals, tax mismatches, invalid GSTINs, IGST inside one state, short deliveries (GRN), price
above the PO. End to end (from the model's extracted values, not the labels):

| Planted problems stopped | False alarms on correctly-read clean invoices |
|---|---|
| **76 / 76** | **0 / 124** |

## 5. Throughput and cost (RTX 5090 laptop GPU, 24 GB; 250 documents, 256 pages)

| Precision | Parallel requests | Pages/s | GPU-hours per 1M pages | ₹ per 1,000 pages |
|---|---|---|---|---|
| bf16 | 32 | 1.69 | 164 | 9.41 |
| **FP8** | 32 | **2.34** | **119** | **6.79** |

Cost assumes $0.60 per GPU-hour (an assumed rental price, same as the earlier projects) at ₹95.46/$. FP8 is 38% faster
with no loss on CORD and a small loss in fully-correct invoices (from GSTIN characters).

## Training

Unsloth LoRA, rank 16, vision layers frozen; 800 CORD + 1,000 GST training examples, 2 epochs;
33 minutes, 10 GB peak VRAM. Loss 1.26 → 0.018.
