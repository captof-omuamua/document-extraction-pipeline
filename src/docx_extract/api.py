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
from datetime import datetime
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
# Presentation only: inline CSS + markup, no JS, no build step. Fonts come from Google Fonts.

FONTS = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600'
    '&family=JetBrains+Mono:wght@400;500&display=swap">'
)

CSS = """
:root {
  --ink: #0B1634; --navy: #1E3C6E; --slate: #8294A8; --sand: #EBAE7F; --ember: #E76C28;
  --paper: #F6F3EE; --card: #FFFFFF; --line: #E1D8C7; --ok: #5E765E;
  --muted: #566579;            /* slate darkened for text on light surfaces (AA) */
  --ember-ink: #A33F0B;        /* ember darkened for small text (AA) */
  --ember-bg: rgba(231, 108, 40, .08);
  --r: 8px;
  --sans: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
}
* { box-sizing: border-box }
html { -webkit-text-size-adjust: 100% }
body { margin: 0; background: var(--paper); color: var(--ink); font: 400 14px/1.5 var(--sans);
       -webkit-font-smoothing: antialiased }
a { color: var(--navy); text-underline-offset: 3px }
a:hover { color: var(--ink) }
:focus-visible { outline: 2px solid var(--navy); outline-offset: 2px; border-radius: 4px }
.mono, code { font-family: var(--mono) }

/* header */
.top { position: sticky; top: 0; z-index: 10; color: #fff;
  background:
    repeating-linear-gradient(135deg, rgba(255,255,255,.06) 0 1px, transparent 1px 6px),
    linear-gradient(100deg, var(--ink) 0%, var(--navy) 55%, var(--slate) 140%);
  border-bottom: 1px solid rgba(255,255,255,.08) }
.top-in { max-width: 1280px; margin: 0 auto; padding: 0 24px; height: 52px; display: flex;
          align-items: center; justify-content: space-between; gap: 16px }
.brand { color: #fff; text-decoration: none; font-weight: 600; font-size: 16px;
         display: flex; align-items: center; gap: 10px; letter-spacing: -.01em }
.brand:hover { color: #fff }
.brand i { width: 22px; height: 22px; border-radius: 6px; background: var(--sand);
           display: grid; place-items: center }
.brand i::after { content: ""; width: 8px; height: 10px; border: 2px solid var(--ink);
                  border-radius: 2px }
.pill { font-size: 13px; font-weight: 500; padding: 3px 12px; border-radius: 999px;
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); color: #fff }
.pill b { font-family: var(--mono); font-weight: 500; margin-right: 4px }

main { max-width: 1280px; margin: 0 auto; padding: 32px 24px 64px }
h1 { font-size: 28px; line-height: 1.2; font-weight: 600; letter-spacing: -.02em; margin: 0 0 4px }
h2 { font-size: 20px; line-height: 1.3; font-weight: 600; letter-spacing: -.01em; margin: 0 }
.sub { color: var(--muted); margin: 0 0 24px }
.crumb { display: inline-block; margin-bottom: 16px; font-size: 13px; font-weight: 500;
         text-decoration: none }
.crumb:hover { text-decoration: underline }

/* chips and badges */
.chip { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 500;
        padding: 2px 10px; border-radius: 999px; border: 1px solid var(--line);
        background: var(--paper); color: var(--ink); white-space: nowrap }
.chip.type { background: #E9EDF5; border-color: #D3DBEA; color: var(--navy) }
.chip.ok { color: #3F5340; background: #EEF2EE; border-color: #CBD7CB }
.chip.bad { color: var(--ember-ink); background: var(--ember-bg);
            border-color: rgba(231,108,40,.4) }
.chip.idle { color: var(--muted) }
.chip svg { width: 12px; height: 12px; flex: none }
.badge { display: inline-flex; align-items: baseline; gap: 5px; background: var(--ember);
         color: var(--ink); font-size: 12px; font-weight: 600; padding: 2px 10px;
         border-radius: 999px; white-space: nowrap }
.badge b { font-family: var(--mono); font-weight: 600; font-size: 13px }

/* queue */
.list { display: grid; gap: 12px; padding: 0; margin: 0; list-style: none }
.item { display: grid; grid-template-columns: minmax(0, 1fr) auto auto auto; gap: 8px 24px;
        align-items: center; background: var(--card); border: 1px solid var(--line);
        border-radius: var(--r); padding: 16px 20px;
        transition: border-color .15s, box-shadow .15s }
.item:hover { border-color: #CDBF9F; box-shadow: 0 2px 10px rgba(11,22,52,.06) }
.item .head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap }
.tid { font-family: var(--mono); font-size: 14px; font-weight: 500 }
.why-s { color: var(--muted); font-size: 13px; margin: 6px 0 0; display: -webkit-box;
         -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden }
.when { color: var(--muted); font-size: 13px; text-align: right; white-space: nowrap }
.btn { display: inline-flex; align-items: center; justify-content: center; gap: 6px;
       cursor: pointer;
       background: var(--navy); color: #fff; border: 0; border-radius: var(--r); padding: 8px 16px;
       font: 500 14px/1.2 var(--sans); text-decoration: none }
.btn:hover { background: var(--ink); color: #fff }
.btn:focus-visible { outline-color: var(--ember); outline-offset: 2px }
.btn.ghost { background: transparent; color: var(--navy); border: 1px solid var(--line) }
.btn.ghost:hover { background: #fff; border-color: var(--navy); color: var(--navy) }
.empty { background: var(--card); border: 1px dashed var(--line); border-radius: var(--r);
         padding: 56px 24px; text-align: center }
.empty svg { width: 40px; height: 40px; color: var(--ok); margin-bottom: 8px }
.empty h2 { margin-bottom: 4px }
.empty p { margin: 0; color: var(--muted) }
.foot { margin-top: 32px; padding-top: 16px; border-top: 1px solid var(--line); display: flex;
        gap: 8px; flex-wrap: wrap; align-items: center; color: var(--muted); font-size: 13px }

/* review */
.title { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; margin-bottom: 20px }
.title h2 { font-family: var(--mono); font-weight: 500; font-size: 20px }
.wrap { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 24px;
        align-items: start }
.viewer { position: sticky; top: 76px; background: #E9E3D8; border: 1px solid var(--line);
          border-radius: 12px; box-shadow: 0 8px 28px rgba(11,22,52,.10); overflow: hidden }
.viewer-bar { display: flex; justify-content: space-between; align-items: center;
              padding: 10px 16px;
              background: var(--card); border-bottom: 1px solid var(--line); font-size: 13px;
              font-weight: 500 }
.viewer-bar span:last-child { font-family: var(--mono); color: var(--muted); font-weight: 400 }
.pages { max-height: calc(100vh - 76px - 52px - 24px); overflow: auto; padding: 16px; display: grid;
         gap: 16px }
.pg { position: relative; margin: 0 }
.pg img { display: block; width: 100%; height: auto; background: #fff; border-radius: 4px;
          box-shadow: 0 1px 3px rgba(11,22,52,.18) }
.pg figcaption { position: absolute; right: 8px; bottom: 8px; background: rgba(11,22,52,.82);
                 color: #fff; font: 500 12px/1 var(--mono); padding: 5px 8px; border-radius: 6px }

.panel { background: var(--card); border: 1px solid var(--line); border-radius: 12px;
         box-shadow: 0 1px 2px rgba(11,22,52,.04) }
.panel-in { padding: 24px }
.checks { display: flex; flex-wrap: wrap; gap: 8px; margin: 0 0 20px }
.callout { background: var(--ember-bg); border: 1px solid rgba(231,108,40,.35);
           border-left: 4px solid var(--ember); border-radius: var(--r); padding: 14px 16px;
           margin-bottom: 24px }
.callout h3 { margin: 0 0 8px; font-size: 14px; font-weight: 600; color: var(--ember-ink) }
.callout ul { margin: 0; padding: 0; list-style: none; display: grid; gap: 8px }
.callout li { font-size: 14px }
.callout li code { display: inline-block; font-size: 12px; background: #fff;
                   border: 1px solid var(--line);
                   border-radius: 4px; padding: 0 6px; margin-right: 6px; color: var(--ink) }
.callout li span { color: #3A4658 }
.fh { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px }
.fh h3 { margin: 0; font-size: 16px; font-weight: 600 }
.fh span { color: var(--muted); font-size: 13px }
.row { display: grid; grid-template-columns: minmax(110px, 30%) minmax(0, 1fr) 84px; gap: 12px;
       align-items: center; padding: 10px 12px 10px 12px; border-bottom: 1px solid var(--line);
       border-left: 3px solid transparent }
.row:last-child { border-bottom: 0 }
.row label { font-family: var(--mono); font-size: 12px; color: var(--ink); word-break: break-word }
.row label .pre { color: var(--muted) }
.row label em { display: block; font: 600 11px/1.4 var(--sans); font-style: normal;
                color: var(--ember-ink);
                text-transform: uppercase; letter-spacing: .04em }
.row input { width: 100%; background: #fff; color: var(--ink); border: 1px solid var(--line);
             border-radius: var(--r); padding: 7px 10px; font: 400 13px/1.4 var(--mono) }
.row input:hover { border-color: var(--slate) }
.row input:focus-visible { outline: 2px solid var(--navy); outline-offset: 1px;
                           border-color: var(--navy) }
.row.flag { background: var(--ember-bg); border-left-color: var(--ember) }
.row.flag input { border-color: rgba(231,108,40,.55) }
.row.flag input:focus-visible { outline-color: var(--ember); border-color: var(--ember) }
.conf { display: grid; gap: 4px; justify-items: end; font: 500 12px/1 var(--mono) }
.bar { display: block; width: 100%; height: 4px; border-radius: 4px; background: #ECE6DA;
       overflow: hidden }
.bar i { display: block; height: 100%; border-radius: 4px; background: var(--ok) }
.conf.mid .bar i { background: var(--sand) }
.conf.low .bar i { background: var(--ember) }
.conf.low { color: var(--ember-ink) }
.conf.ok { color: var(--ok) }
.actions { position: sticky; bottom: 0;
           background: linear-gradient(to bottom, rgba(255,255,255,0), #fff 28%);
           padding: 20px 24px 20px; border-radius: 0 0 12px 12px; margin-top: 8px }
.actions .btn { width: 100%; padding: 12px 16px; font-size: 15px; font-weight: 600 }
.actions p { margin: 8px 0 0; color: var(--muted); font-size: 12px; text-align: center }

@media (max-width: 900px) {
  main { padding: 24px 16px 48px }
  .top-in { padding: 0 16px }
  .wrap { grid-template-columns: 1fr }
  .viewer { position: static }
  .pages { max-height: 70vh }
  .item { grid-template-columns: 1fr auto }
  .item .when { grid-column: 1 / 2; text-align: left }
  .item .go { grid-column: 2; grid-row: 1 / 3 }
  .item .flags { grid-column: 1; grid-row: auto }
}
@media (max-width: 560px) {
  .row { grid-template-columns: 1fr 76px }
  .row label { grid-column: 1 / -1 }
}
@media (prefers-reduced-motion: reduce) { * { transition: none !important } }
"""

CHECK = (
    '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M2.5 6.5l2.2 2.2L9.5 3.5"/></svg>'
)
CROSS = (
    '<svg viewBox="0 0 12 12" fill="none" stroke="currentColor" stroke-width="2" '
    'stroke-linecap="round" aria-hidden="true"><path d="M3 3l6 6M9 3l-6 6"/></svg>'
)
DOC_LABELS = {"gst_invoice": "GST invoice", "receipt": "Receipt"}
# rules (rules.py) that check arithmetic; a reason starting with one of them means totals disagree
TOTAL_RULES = (
    "items_sum_to_subtotal", "subtotal_to_total", "cash_minus_total_is_change", "qty_times_rate",
    "lines_sum_to_taxable_total", "tax_amount", "grand_total",
)


def _page(title: str, body: str, pending: int) -> str:
    return (
        f"<!doctype html><html lang=en><meta charset=utf-8>"
        f"<meta name=viewport content='width=device-width, initial-scale=1'>"
        f"<title>{title} · DocX Review</title>{FONTS}<style>{CSS}</style>"
        f"<header class=top><div class=top-in><a class=brand href=/review/ui><i></i>DocX Review</a>"
        f"<span class=pill><b>{pending}</b>pending</span></div></header><main>{body}</main></html>"
    )


def _doc_label(doc_type: str) -> str:
    return html.escape(DOC_LABELS.get(doc_type, doc_type.replace("_", " ").capitalize()))


def _when(created: str | None) -> str:
    """SQLite CURRENT_TIMESTAMP ('2026-12-07 14:02:11', UTC) -> '7 Dec 2026, 14:02 UTC'."""
    try:
        d = datetime.strptime(created or "", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return html.escape(created or "")
    return f"{d.day} {d:%b %Y}, {d:%H:%M} UTC"


def _conf_level(c: float) -> str:
    return "ok" if c >= 0.9 else "mid" if c >= 0.7 else "low"


def _rule_of(reason: str) -> tuple[str, str]:
    """Reasons look like 'rule_name: detail' (rules) or a plain sentence (confidence)."""
    head, sep, rest = reason.partition(": ")
    is_rule = sep and head.replace("_", "").isalnum() and " " not in head
    return (head, rest) if is_rule else ("", reason)


def _chip(ok: bool | None, text: str) -> str:
    cls, icon = ("ok", CHECK) if ok else ("bad", CROSS) if ok is False else ("idle", "")
    return f"<span class='chip {cls}'>{icon}{html.escape(text)}</span>"


def _clip(text: str, limit: int = 160) -> str:
    """Shorten text at a word boundary so it never ends mid-word."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0].rstrip(";,: ") + "…"


@app.get("/review/ui", response_class=HTMLResponse)
def review_page() -> str:
    items = queue.pending(50)
    cards = "".join(
        f"<li class=item><div><div class=head><span class='chip type'>{_doc_label(it['doc_type'])}"
        f"</span><span class=tid>{html.escape(it['thread_id'])}</span></div>"
        f"<p class=why-s>{html.escape(_clip('; '.join(it['reasons'])))}</p></div>"
        f"<span class=flags><span class=badge><b>{len(it['flagged'])}</b>"
        f"{'field' if len(it['flagged']) == 1 else 'fields'} to check</span></span>"
        f"<span class=when>{_when(it.get('created'))}</span>"
        f'<a class="btn go" href="/review/ui/{html.escape(it["thread_id"])}">Open</a></li>'
        for it in items
    )
    empty = (
        "<div class=empty><svg viewBox='0 0 24 24' fill=none stroke=currentColor stroke-width=1.6 "
        "stroke-linecap=round stroke-linejoin=round aria-hidden=true><circle cx=12 cy=12 r=9.5 />"
        "<path d='M7.8 12.3l3 3 5.4-6'/></svg><h2>Nothing to review.</h2>"
        "<p>Every document so far went straight through. New ones that need a person show "
        "up here.</p></div>"
    )
    body = (
        f"<h1>Review queue</h1><p class=sub>Documents a person should check before they are "
        f"exported.</p>{'<ul class=list>' + cards + '</ul>' if cards else empty}"
        f"<div class=foot><span>Exports</span><a class='btn ghost' href=/exports/gst_invoice.xlsx>"
        f"Invoices (Excel)</a><a class='btn ghost' href=/exports/receipt.xlsx>Receipts (Excel)"
        f"</a></div>"
    )
    return _page("Review queue", body, len(items))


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
    n_pages = len(it["pages"])
    imgs = "".join(
        f'<figure class=pg><img src="/review/page/{t}/{i}" alt="Page {i + 1} of {n_pages}">'
        f"<figcaption>{i + 1} / {n_pages}</figcaption></figure>"
        for i in range(n_pages)
    )
    flagged = set(it["flagged"])

    def is_flagged(path: str) -> bool:  # a rule names "items" or "sub_total": flag its children
        return any(
            path == f
            or path.startswith(f + ".")
            or ".".join(p for p in path.split(".") if not p.isdigit()) == f
            for f in flagged
        )

    def row(i: int, p: str, v: str) -> str:
        c = it["confidence"].get(p, 0)
        head, _, leaf = p.rpartition(".")
        label = (f"<span class=pre>{html.escape(head)}.</span>" if head else "") + html.escape(leaf)
        flag = is_flagged(p)
        return (
            f'<div class="row{" flag" if flag else ""}"><label for=f{i}>{label}'
            f"{'<em>Check</em>' if flag else ''}</label>"
            f'<input id=f{i} name="{html.escape(p)}" value="{html.escape(str(v))}">'
            f"<div class='conf {_conf_level(c)}' title='confidence'><span>{c:.2f}</span>"
            f"<span class=bar><i style='width:{max(0, min(c, 1)) * 100:.0f}%'></i></span>"
            f"</div></div>"
        )

    leaf_rows = leaves(it["extracted"])
    fields = "".join(row(i, p, v) for i, (p, v) in enumerate(leaf_rows))
    n_flag = sum(is_flagged(p) for p, _ in leaf_rows)

    reasons = it["reasons"] or []
    rules = [_rule_of(r)[0] for r in reasons]
    chips = []
    if it["doc_type"] == "gst_invoice":
        ok = "gstin_checksum" not in rules
        chips.append(_chip(ok, "GSTIN checksum" if ok else "GSTIN checksum failed"))
    ok = not any(r in TOTAL_RULES for r in rules)
    chips.append(_chip(ok, "Totals match" if ok else "Totals mismatch"))
    chips.append(_chip(None, "Human check pending"))

    def why_li(r: str) -> str:
        rule, detail = _rule_of(r)
        code = f"<code>{html.escape(rule)}</code>" if rule else ""
        return f"<li>{code}<span>{html.escape(detail)}</span></li>"

    why = (
        f"<div class=callout role=note><h3>Why it was flagged</h3>"
        f"<ul>{''.join(why_li(r) for r in reasons)}</ul></div>"
        if reasons
        else ""
    )
    body = (
        f"<a class=crumb href=/review/ui>← Review queue</a>"
        f"<div class=title><h2>{t}</h2>"
        f"<span class='chip type'>{_doc_label(it['doc_type'])}</span></div>"
        f"<div class=wrap><section class=viewer aria-label='Document pages'>"
        f"<div class=viewer-bar><span>Document</span><span>{n_pages} page{'s' * (n_pages != 1)}"
        f"</span></div><div class=pages>{imgs}</div></section>"
        f"<form class=panel method=post action=/review/ui/{t}><div class=panel-in>"
        f"<div class=checks>{''.join(chips)}</div>{why}"
        f"<div class=fh><h3>Extracted fields</h3>"
        f"<span>{n_flag} of {len(leaf_rows)} to check</span></div>"
        f"{fields}</div><div class=actions><button class=btn>Approve &amp; continue</button>"
        f"<p>Approving exports the values above.</p></div></form></div>"
    )
    return _page(f"Check {t}", body, len(queue.pending(50)))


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
