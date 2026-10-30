"""HTTP API and review page. Run: make api -> http://127.0.0.1:8080/docs and /review/ui

  POST /documents              upload a PDF or image (multipart) -> extracted + decision
  POST /documents/by-path      {"path", "doc_type"} for files already on this machine (n8n)
  GET  /review                 documents waiting for a person
  GET  /review/ui              the queue as a web page; /review/ui/{id} to check one
  POST /review/{id}/approve    corrected JSON -> the paused pipeline thread finishes
  GET  /exports/{doc_type}.xlsx  everything exported so far, as an Excel workbook

Routes that change data need the header X-API-Key: <DOCX_API_KEY>.
"""

import html
import json
import shutil
import uuid
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from pydantic import BaseModel

from docx_extract.config import ROOT, settings
from docx_extract.exports import Exporter
from docx_extract.notify import notify
from docx_extract.pipeline import Deps, approve, pdf_to_pages, run_batch
from docx_extract.review import ReviewQueue
from docx_extract.routing import leaves

app = FastAPI(title="document-extraction-pipeline", version="0.1.0")
queue = ReviewQueue(settings.review_db)
UPLOADS = ROOT / "data" / "uploads"


def cutoff() -> float:
    """The confidence cut-off chosen on dev (reports/routing.json), else the default."""
    path = settings.reports_dir / "routing.json"
    return json.loads(path.read_text())["cutoff"] if path.exists() else settings.field_threshold


def make_deps(http: httpx.AsyncClient) -> Deps:
    return Deps(
        http=http,
        reviews=ReviewQueue(settings.review_db),
        exporter=Exporter(settings.export_dir),
        vllm_url=settings.vllm_url,
        model=settings.model,
        cutoff=cutoff(),
        max_side=settings.max_side,
        max_tokens=settings.max_tokens,
    )


def require_key(x_api_key: str = Header(default="")) -> None:
    if x_api_key != settings.api_key:
        raise HTTPException(401, "missing or wrong X-API-Key")


async def process(doc: dict) -> dict:
    async with httpx.AsyncClient(timeout=300) as http:
        deps = make_deps(http)
        s = await run_batch(deps, [doc], settings.checkpoint_db, concurrency=1)
        if s.decisions.get("review"):
            item = deps.reviews.get(doc["id"])
            await notify(
                http,
                f"Needs a reviewer: {doc['doc_type']} {doc['id']} "
                f"({'; '.join(item['reasons'][:2])})",
            )
    item = queue.get(doc["id"])
    return {
        "id": doc["id"],
        "decision": next(iter(s.decisions)),
        "needs_review": bool(item and item["status"] == "pending"),
        "flagged": item["flagged"] if item else [],
        "reasons": item["reasons"] if item else [],
    }


def to_pages(path: Path) -> list[str]:
    return pdf_to_pages(path, path.parent) if path.suffix.lower() == ".pdf" else [str(path)]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "cutoff": cutoff()}


@app.post("/documents", dependencies=[Depends(require_key)])
async def upload(file: UploadFile, doc_type: str = Form("gst_invoice")) -> dict:
    if doc_type not in ("receipt", "gst_invoice"):
        raise HTTPException(400, "doc_type must be receipt or gst_invoice")
    suffix = Path(file.filename or "x.pdf").suffix.lower()
    if suffix not in {".pdf", ".png", ".jpg", ".jpeg"}:
        raise HTTPException(400, "upload a PDF, PNG or JPEG")
    doc_id = f"upload_{uuid.uuid4().hex[:10]}"
    target = UPLOADS / doc_id / f"{doc_id}{suffix}"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        shutil.copyfileobj(file.file, f)
    return await process({"id": doc_id, "doc_type": doc_type, "pages": to_pages(target)})


class ByPath(BaseModel):
    path: str
    doc_type: str = "gst_invoice"
    id: str | None = None
    po: dict | None = None  # purchase order and goods received note, for the three-way match
    grn: dict | None = None


@app.post("/documents/by-path", dependencies=[Depends(require_key)])
async def by_path(req: ByPath) -> dict:
    """For automations on this machine (n8n watching a folder): the file is already here."""
    path = Path(req.path).expanduser().resolve()
    if not path.is_file() or not path.is_relative_to(ROOT / "data"):
        raise HTTPException(400, "path must be an existing file under the project's data/")
    doc_id = req.id or f"file_{path.stem}"
    doc = {"id": doc_id, "doc_type": req.doc_type, "pages": to_pages(path)}
    return await process(doc | {"po": req.po, "grn": req.grn})


@app.get("/review")
def review_list(limit: int = 50) -> list[dict]:
    return [
        {k: it[k] for k in ("thread_id", "doc_type", "flagged", "reasons")}
        for it in queue.pending(limit)
    ]


class Approval(BaseModel):
    final: dict


@app.post("/review/{thread}/approve", dependencies=[Depends(require_key)])
async def approve_api(thread: str, body: Approval) -> dict:
    return await _approve(thread, body.final)


async def _approve(thread: str, final: dict) -> dict:
    item = queue.get(thread)
    if item is None or item["status"] != "pending":
        raise HTTPException(404, "not waiting for review")
    async with httpx.AsyncClient(timeout=60) as http:
        state = await approve(make_deps(http), settings.checkpoint_db, thread, final)
    return {"thread": thread, "export_status": state.get("export_status")}


@app.get("/exports/{doc_type}.xlsx")
def export_excel(doc_type: str) -> FileResponse:
    if doc_type not in ("receipt", "gst_invoice"):
        raise HTTPException(404, "unknown document type")
    return FileResponse(Exporter(settings.export_dir).excel(doc_type))


@app.post("/mock/slack")
async def mock_slack(body: dict) -> dict:
    """Stand-in for a Slack incoming webhook (same shape: {"text": ...})."""
    async with httpx.AsyncClient() as http:
        await notify(http, body.get("text", ""), webhook="")
    return {"ok": True}


# --- review page --------------------------------------------------------------------------

CSS = """
body { font-family: system-ui; max-width: 1180px; margin: 20px auto; padding: 0 16px; color: #222 }
a { color: #1c5cab } .why { color: #8a3b00; margin: 4px 0 }
.wrap { display: flex; gap: 20px; align-items: flex-start }
.pages { flex: 0 0 48%; position: sticky; top: 10px; max-height: 95vh; overflow: auto }
.pages img { width: 100%; border: 1px solid #ddd; margin-bottom: 8px }
table { border-collapse: collapse; width: 100%; font-size: 14px }
td { padding: 3px 6px; border-bottom: 1px solid #eee }
input { width: 100%; padding: 4px; border: 1px solid #ccc; border-radius: 4px; font: inherit }
tr.flag td { background: #fff4e5 } tr.flag input { border-color: #e08a00 }
.conf { color: #777; font-size: 12px; text-align: right }
button { margin-top: 12px; padding: 8px 18px; background: #2a78d6; color: #fff; border: 0;
         border-radius: 6px; cursor: pointer; font-size: 15px }
"""


@app.get("/review/ui", response_class=HTMLResponse)
def review_page() -> str:
    items = queue.pending(50)
    rows = "".join(
        f'<li><a href="/review/ui/{html.escape(it["thread_id"])}">{html.escape(it["thread_id"])}'
        f"</a> · {html.escape(it['doc_type'])} · {len(it['flagged'])} field(s) to check · "
        f"<span class=why>{html.escape('; '.join(it['reasons'])[:160])}</span></li>"
        for it in items
    )
    return (
        f"<!doctype html><meta charset=utf-8><title>Review queue</title><style>{CSS}</style>"
        f"<h1>Review queue <small>({len(items)})</small></h1><ul>{rows or 'Nothing to review.'}"
        f"</ul><p><a href=/exports/gst_invoice.xlsx>Invoices (Excel)</a> · "
        f"<a href=/exports/receipt.xlsx>Receipts (Excel)</a></p>"
    )


@app.get("/review/page/{thread}/{n}")
def page_image(thread: str, n: int) -> FileResponse:
    item = queue.get(thread)
    if not item or n >= len(item["pages"]):
        raise HTTPException(404, "no such page")
    return FileResponse(item["pages"][n])


@app.get("/review/ui/{thread}", response_class=HTMLResponse)
def review_one(thread: str) -> str:
    it = queue.get(thread)
    if not it:
        raise HTTPException(404, "not found")
    t = html.escape(thread)
    imgs = "".join(f'<img src="/review/page/{t}/{i}">' for i in range(len(it["pages"])))
    flagged = set(it["flagged"])

    def is_flagged(path: str) -> bool:  # a rule names "items" or "sub_total": flag its children
        return any(
            path == f
            or path.startswith(f + ".")
            or ".".join(p for p in path.split(".") if not p.isdigit()) == f
            for f in flagged
        )

    fields = "".join(
        f'<tr class="{"flag" if is_flagged(p) else ""}"><td>{html.escape(p)}</td>'
        f'<td><input name="{html.escape(p)}" value="{html.escape(str(v))}"></td>'
        f"<td class=conf>{it['confidence'].get(p, 0):.2f}</td></tr>"
        for p, v in leaves(it["extracted"])
    )
    why = "".join(f"<div class=why>⚠ {html.escape(r)}</div>" for r in it["reasons"])
    return (
        f"<!doctype html><meta charset=utf-8><title>Check {t}</title><style>{CSS}</style>"
        f"<p><a href=/review/ui>← queue</a></p><h2>{t}</h2>{why}<div class=wrap>"
        f"<div class=pages>{imgs}</div><form method=post action=/review/ui/{t} "
        f"style='flex:1'><table>{fields}</table><button>Approve and export</button>"
        f"</form></div>"
    )


def unflatten(flat: dict[str, str]) -> dict:
    """{"items.0.qty": "3"} -> {"items": [{"qty": "3"}]}"""
    root: dict = {}
    for path, value in flat.items():
        parts, node = path.split("."), root
        for i, part in enumerate(parts):
            last = i == len(parts) - 1
            nxt_is_index = not last and parts[i + 1].isdigit()
            key = int(part) if part.isdigit() else part
            if isinstance(node, list):
                while len(node) <= key:
                    node.append({})
                if last:
                    node[key] = value
                else:
                    if not isinstance(node[key], (dict, list)) or (
                        nxt_is_index and node[key] == {}
                    ):
                        node[key] = [] if nxt_is_index else {}
                    node = node[key]
            else:
                if last:
                    node[key] = value
                else:
                    node = node.setdefault(key, [] if nxt_is_index else {})
    return root


@app.post("/review/ui/{thread}")
async def review_submit(thread: str, request: Request) -> RedirectResponse:
    """The page's form (same-origin post; keep the API on localhost)."""
    form = await request.form()
    final = unflatten({k: str(v) for k, v in form.items() if str(v).strip()})
    await _approve(thread, final)
    return RedirectResponse("/review/ui", status_code=303)
