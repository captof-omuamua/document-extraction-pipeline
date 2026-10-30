"""Extract every document in a split with one method; save predictions with field confidences.

  python scripts/run_extract.py --dataset cord --split dev --method vlm
  python scripts/run_extract.py --dataset gst --split test_unseen --method vlm --tag ft
  methods: vlm | ocr | ocr_oracle (CORD only)

Out: outputs/predictions/<dataset>_<split>_<method>[_<tag>].jsonl
"""

import argparse
import asyncio
import json
import time

import httpx

from docx_extract.config import ROOT, settings
from docx_extract.doctypes import DOC_TYPES, GST_SCHEMA_PAGE_ORDER
from docx_extract.extract import extract, image_url, ocr_text


def documents(dataset: str, split: str) -> list[dict]:
    rows = [json.loads(line) for line in (settings.data_dir / dataset / f"{split}.jsonl").open()]
    if dataset == "cord":
        return [{"id": r["id"], "pages": [r["image"]], "oracle_text": r["ocr"]} for r in rows]
    return [{"id": r["id"], "pages": r["pages"]} for r in rows]


async def main(a: argparse.Namespace) -> None:
    schema, prompt = DOC_TYPES["receipt" if a.dataset == "cord" else "gst_invoice"]
    if a.page_order:  # zero-shot baselines: GST keys in printed order (see doctypes.py)
        schema = GST_SCHEMA_PAGE_ORDER
    docs = documents(a.dataset, a.split)[: a.limit or None]
    name = f"{a.dataset}_{a.split}_{a.method}{'_' + a.tag if a.tag else ''}"
    out = ROOT / "outputs" / "predictions" / f"{name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = None
    if a.method == "ocr":
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()
    sem = asyncio.Semaphore(a.concurrency)
    async with httpx.AsyncClient() as client:

        async def one(d: dict) -> dict:
            images, text = None, None
            if a.method == "vlm":
                images = [image_url(p, a.max_side) for p in d["pages"]]
            elif a.method == "ocr":
                text = "\n\n".join(ocr_text(p, engine) for p in d["pages"])
            else:
                text = d["oracle_text"]
            async with sem:
                e = await extract(
                    client, settings.vllm_url, a.model, prompt, schema, images, text, a.max_tokens
                )
            return {
                "id": d["id"],
                "pred": e.data or {},
                "confidence": e.confidence,
                "valid_json": e.data is not None,
                "truncated": e.truncated,
                "seconds": round(e.seconds, 2),
                "tokens_in": e.tokens_in,
                "tokens_out": e.tokens_out,
            }

        t = time.perf_counter()
        rows = await asyncio.gather(*(one(d) for d in docs))
        wall = time.perf_counter() - t
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    bad = sum(not r["valid_json"] for r in rows)
    cut = sum(r["truncated"] for r in rows)
    print(
        f"{name}: {len(rows)} docs in {wall:.0f}s ({len(rows) / wall:.2f}/s), "
        f"invalid JSON {bad}, truncated {cut} -> {out}",
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cord", "gst"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--method", choices=["vlm", "ocr", "ocr_oracle"], default="vlm")
    ap.add_argument("--model", default=settings.model)
    ap.add_argument("--max-side", type=int, default=settings.max_side)
    ap.add_argument("--max-tokens", type=int, default=settings.max_tokens)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--page-order", action="store_true", help="GST keys in printed order")
    asyncio.run(main(ap.parse_args()))
