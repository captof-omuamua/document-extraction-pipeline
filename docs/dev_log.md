# Dev log: problems found and how they were fixed

Short notes on the things that went wrong while building this, in the order they came up.

## 1. Donut re-run is 0.8 points below its paper

The published Donut CORD score is 84.06 field F1 / 91.30 TED accuracy. Running the released
checkpoint (`naver-clova-ix/donut-base-finetuned-cord-v2`) through this repo's pipeline gives
83.26 / 90.20. Tried: lossless PNG export instead of JPEG re-encoding (no change), fp16 vs fp32
(no change). Accepted. All comparisons use the **same-pipeline re-run** (83.26), with the paper
number quoted beside it.

## 2. vLLM's whitespace flag made the model answer `{}`

Zero-shot, the model sometimes pads JSON with endless whitespace until it hits the token limit
(3-7% of documents). vLLM's option to forbid whitespace in JSON fixed that but made the model
answer `{}` for 95% of documents. Reverted. Truncated answers count as failures in every score,
and training targets are compact JSON (no spaces), so the fine-tuned model has no padding habit.

## 3. Rules flagged correct documents

Checking the business rules against **gold labels** (which should pass) found three bugs:

- One-item CORD menus are a dict, not a list: rules now normalise first.
- CORD item prices often include tax: the sum rule accepts subtotal or subtotal + tax, and applies
  item-level discounts. 181 of 200 gold receipts now pass. The other 19 are real receipt quirks,
  so whether CORD routing uses the rules is decided on dev data, not assumed.
- GST invoices repeat a product at different rates; the PO check compared against the wrong one
  (289 false flags). The PO rate is now the highest rate per (HSN, description). Gold invoices:
  0 false flags; 76 of 76 planted problems caught.

## 4. Text-only OCR loses to reading the image

Feeding the model CORD's own **gold** OCR words (perfect text, regrouped into rows) scored 53 F1
on test; real OCR (RapidOCR) scored 42. Reading the image directly scored 62 zero-shot. Layout
(which number belongs to which item) is the hard part, and plain text throws it away.

## 5. Confidence came back empty

Per-field confidence maps token log-probabilities onto JSON value spans. vLLM's token stream had
trailing characters past the reply text, so the mapping check failed for every document. Fixed by
requiring the token text to *start with* the reply rather than equal it.

## 6. Fine-tuned model broke GST JSON: schema key order

First fine-tuned GST run: 0% fully correct and 16-23% truncated, *worse* than zero-shot. The
model read every value correctly, then wrote `"grand_total":"11,712.00','cgst':'290.39'..."`.

Cause: vLLM enforces the JSON schema with a grammar that also fixes **key order**. The schema
listed `cgst, sgst, igst, round_off, grand_total`; the training labels put the taxes **after**
`grand_total`. The fine-tuned model wanted to write `"cgst"` after `grand_total`, the grammar had
already passed that key, so the only legal move was to stay inside the string.

Fix: schema order now matches the labels, plus a test (`test_label_keys_follow_the_schema_order`)
that fails if they drift apart. All GST runs (every model) were re-run with the fixed schema.
CORD was unaffected (0 truncations). Lesson: with grammar-constrained decoding, the training
target's key order is part of the output format.

The flip side showed up straight away: with the new order, the **untrained** models truncated
62-73% of invoices, because they follow the page, where the taxes are printed before the total.
So the zero-shot baselines use the printed order (`--page-order`, `GST_SCHEMA_PAGE_ORDER`) and each
model is scored with the order that suits it. A cleaner long-term fix is to retrain with labels in
printed order so one schema serves every model.

## 7. Every two-page invoice failed, for every model

All models scored "line items right" of exactly 80.9% on seen templates. Splitting by page count
showed why: 10% of invoices run to two pages (36-40 items), and every one of them was cut off at the
1,536-token answer limit (40 items × ~35 tokens each, plus the header, is over 1,536). One-page
invoices: 0 truncations. The limit is now 4,096 (the context is 12k), and every GST run was
repeated with it. CORD receipts never came close to the old limit (0 fine-tuned truncations).
