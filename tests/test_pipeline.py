"""Pipeline behaviour with a fake model (no GPU)."""

import json
import math

import httpx
import pytest
from PIL import Image

from docx_extract.exports import Exporter
from docx_extract.pipeline import Deps, approve, run_batch
from docx_extract.review import ReviewQueue

RECEIPT = {"total": {"total_price": "8,000", "cashprice": "10,000", "changeprice": "2,000"}}


def fake_vllm(conf: float):
    def handler(request: httpx.Request) -> httpx.Response:
        text = json.dumps(RECEIPT)
        tokens = [{"token": text, "logprob": math.log(conf)}]
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {"content": text},
                        "finish_reason": "stop",
                        "logprobs": {"content": tokens},
                    }
                ],
                "usage": {},
            },
        )

    return handler


@pytest.fixture
def make(tmp_path):
    image = tmp_path / "r.png"
    Image.new("RGB", (16, 16)).save(image)

    def _make(conf: float):
        deps = Deps(
            http=httpx.AsyncClient(transport=httpx.MockTransport(fake_vllm(conf))),
            reviews=ReviewQueue(tmp_path / "review.sqlite"),
            exporter=Exporter(tmp_path / "exports"),
            vllm_url="http://vllm",
            model="m",
            cutoff=0.9,
        )
        doc = {"id": "r1", "doc_type": "receipt", "pages": [str(image)]}
        return deps, doc

    return _make, tmp_path / "ckpt.sqlite"


async def test_confident_document_goes_straight_through_once(make):
    _make, ckpt = make
    deps, doc = _make(0.99)
    s = await run_batch(deps, [doc], ckpt)
    await run_batch(deps, [doc], ckpt)  # again: already done, nothing new exported
    assert s.decisions == {"straight_through": 1}
    rows = (deps.exporter.dir / "receipt.jsonl").read_text().splitlines()
    assert len(rows) == 1 and json.loads(rows[0])["source"] == "model"


async def test_unsure_document_waits_then_exports_the_corrected_values(make):
    _make, ckpt = make
    deps, doc = _make(0.5)
    s = await run_batch(deps, [doc], ckpt)
    assert s.decisions == {"review": 1}
    item = deps.reviews.pending()[0]
    assert "total.total_price" in item["flagged"]
    fixed = {"total": {**RECEIPT["total"], "total_price": "8,000"}}
    state = await approve(deps, ckpt, "r1", fixed)
    assert state["export_status"] == "written" and deps.reviews.pending() == []
    assert deps.exporter.excel("receipt").exists()
