"""Throughput and cost: pages per second for the served model, at 8 / 16 / 32 parallel requests.

Uses the GST test invoices (1-2 pages) and the CORD test receipts. Cost = GPU time at $0.60 per
GPU-hour and ₹95.46/$ (the assumption used in the earlier projects). Run once per server
setting:  --label ft-bf16, then restart vLLM with QUANT=fp8 and --label ft-fp8.
"""

import argparse
import asyncio
import json
import time

import httpx

from docx_extract.config import ROOT, settings
from docx_extract.doctypes import DOC_TYPES
from docx_extract.extract import extract, image_url

PRICE_USD_PER_HOUR, USD_TO_INR = 0.60, 95.46


def docs() -> list[tuple[str, list[str]]]:
    out = []
    for line in (ROOT / "data/gst/test_seen.jsonl").open():
        out.append(("gst_invoice", json.loads(line)["pages"]))
    for line in (ROOT / "data/cord/test.jsonl").open():
        out.append(("receipt", [json.loads(line)["image"]]))
    return out


async def run(items, concurrency: int, model: str) -> tuple[float, int]:
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient() as client:

        async def one(doc_type, pages):
            schema, prompt = DOC_TYPES[doc_type]
            images = [image_url(p, settings.max_side) for p in pages]
            async with sem:
                await extract(
                    client,
                    settings.vllm_url,
                    model,
                    prompt,
                    schema,
                    images,
                    None,
                    settings.max_tokens,
                )

        t = time.perf_counter()
        await asyncio.gather(*(one(dt, p) for dt, p in items))
        return time.perf_counter() - t, sum(len(p) for _, p in items)


async def main(label: str, model: str) -> None:
    items = docs()
    await run(items[:16], 16, model)  # warm-up
    rows = []
    for c in (8, 16, 32):
        secs, pages = await run(items, c, model)
        pps = pages / secs
        rows.append(
            {
                "parallel": c,
                "documents": len(items),
                "pages": pages,
                "pages_per_s": round(pps, 2),
                "gpu_hours_per_million_pages": round(1e6 / pps / 3600, 1),
                "inr_per_1000_pages": round(1000 / pps / 3600 * PRICE_USD_PER_HOUR * USD_TO_INR, 2),
            }
        )
        print(rows[-1], flush=True)
    out = {"label": label, "model": model, "max_side": settings.max_side, "rows": rows}
    (ROOT / "reports" / f"throughput_{label}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model", default=settings.model)
    a = ap.parse_args()
    asyncio.run(main(a.label, a.model))
