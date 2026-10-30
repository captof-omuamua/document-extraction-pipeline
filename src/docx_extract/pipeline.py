"""The pipeline: one LangGraph thread per document.

    extract ──► check ──► export ──► END          everything confident and every rule passes
                  │
                  └──► review ──► (pause) ──► export ──► END    a person checks flagged fields

Same structure as catalog-automation-agent: SQLite checkpoints saved when a thread finishes
or pauses (durability="exit"), idempotent exports, failed documents retried on the next run.
"""

import asyncio
import hashlib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict

import httpx
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

from docx_extract.doctypes import DOC_TYPES
from docx_extract.exports import Exporter
from docx_extract.extract import extract, image_url
from docx_extract.review import ReviewQueue
from docx_extract.routing import decide

SCHEMA_VERSION = "v1"


class State(TypedDict, total=False):
    doc: dict  # {"id", "doc_type", "pages": [paths], "po"?, "grn"?}
    pred: dict
    confidence: dict
    decision: str  # straight_through | review | failed
    flagged: list[str]
    reasons: list[str]
    final: dict
    source: str  # "model" | "review"
    export_status: str


@dataclass
class Deps:
    http: httpx.AsyncClient
    reviews: ReviewQueue
    exporter: Exporter
    vllm_url: str
    model: str
    cutoff: float
    max_side: int = 1280
    max_tokens: int = 4096
    use_rules: dict = field(default_factory=lambda: {"receipt": True, "gst_invoice": True})


def pdf_to_pages(pdf: Path, out_dir: Path, scale: float = 2.0) -> list[str]:
    """A PDF becomes one PNG per page (pypdfium2; no system packages)."""
    import pypdfium2 as pdfium

    out_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    for i, page in enumerate(pdfium.PdfDocument(str(pdf))):
        path = out_dir / f"{pdf.stem}_p{i + 1}.png"
        page.render(scale=scale).to_pil().save(path)
        pages.append(str(path))
    return pages


def doc_key(doc: dict) -> str:
    """Same document (same page bytes) + same schema -> same export key."""
    h = hashlib.sha256()
    for p in doc["pages"]:
        h.update(Path(p).read_bytes())
    return f"{h.hexdigest()[:16]}|{doc['doc_type']}|{SCHEMA_VERSION}"


def build_graph(deps: Deps) -> StateGraph:
    async def extract_node(state: State) -> State:
        doc = state["doc"]
        schema, prompt = DOC_TYPES[doc["doc_type"]]
        images = [image_url(p, deps.max_side) for p in doc["pages"]]
        for attempt in range(3):
            try:
                e = await extract(
                    deps.http,
                    deps.vllm_url,
                    deps.model,
                    prompt,
                    schema,
                    images,
                    None,
                    deps.max_tokens,
                )
                break
            except httpx.HTTPError:
                if attempt == 2:
                    return {"decision": "failed", "pred": {}, "confidence": {}}
                await asyncio.sleep(0.5 * 2**attempt)
        return {"pred": e.data or {}, "confidence": e.confidence, "decision": "extracted"}

    async def check_node(state: State) -> State:
        if state.get("decision") == "failed":
            return {}
        doc = state["doc"]
        d = decide(
            doc["doc_type"],
            state["pred"],
            state["confidence"],
            deps.cutoff,
            doc.get("po"),
            doc.get("grn"),
            deps.use_rules[doc["doc_type"]],
        )
        if d.straight_through:
            return {
                "decision": "straight_through",
                "final": state["pred"],
                "source": "model",
                "flagged": [],
                "reasons": [],
            }
        reasons = [f"{v.rule}: {v.detail}" for v in d.violations]
        if d.low_confidence:
            reasons.append(f"{len(d.low_confidence)} field(s) below confidence {deps.cutoff}")
        return {"decision": "review", "flagged": d.flagged_fields(), "reasons": reasons}

    async def review_node(state: State) -> State:
        doc = state["doc"]
        deps.reviews.add(
            doc["id"],
            doc["doc_type"],
            doc["pages"],
            state["pred"],
            state["confidence"],
            state["flagged"],
            state["reasons"],
        )
        answer = interrupt({"thread": doc["id"]})
        return {"final": answer["final"], "source": "review"}

    async def export_node(state: State) -> State:
        doc = state["doc"]
        status = deps.exporter.export(
            doc["doc_type"], doc["id"], state["final"], state["source"], doc_key(doc)
        )
        return {"export_status": status}

    g = StateGraph(State)
    g.add_node("extract", extract_node)
    g.add_node("check", check_node)
    g.add_node("review", review_node)
    g.add_node("export", export_node)
    g.set_entry_point("extract")
    g.add_edge("extract", "check")
    g.add_conditional_edges(
        "check",
        lambda s: s["decision"],
        {"straight_through": "export", "review": "review", "failed": END},
    )
    g.add_edge("review", "export")
    g.add_edge("export", END)
    return g


@dataclass
class RunSummary:
    documents: int = 0
    decisions: dict = field(default_factory=dict)
    seconds: float = 0.0

    def text(self) -> str:
        d = self.decisions
        return (
            f"Document run: {self.documents} documents in {self.seconds:.0f}s. "
            f"Straight through {d.get('straight_through', 0)}, waiting for review "
            f"{d.get('review', 0)}, failed {d.get('failed', 0)}."
        )


async def run_batch(
    deps: Deps, docs: list[dict], checkpoint_db: Path, concurrency: int = 16
) -> RunSummary:
    """Process every document; safe to call again (finished ones are skipped, failed ones
    retried, paused ones left waiting)."""
    summary, t = RunSummary(documents=len(docs)), time.perf_counter()
    checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
        graph = build_graph(deps).compile(checkpointer=saver)
        sem = asyncio.Semaphore(concurrency)

        async def one(doc: dict) -> None:
            config = {"configurable": {"thread_id": doc["id"]}}
            async with sem:
                snap = await graph.aget_state(config)
                if snap.next and snap.interrupts:
                    state = snap.values
                elif snap.values and not snap.next and snap.values.get("decision") != "failed":
                    state = snap.values
                else:
                    state = await graph.ainvoke({"doc": doc}, config, durability="exit")
            key = state.get("decision", "?")
            summary.decisions[key] = summary.decisions.get(key, 0) + 1

        await asyncio.gather(*(one(d) for d in docs))
    summary.seconds = time.perf_counter() - t
    return summary


async def approve(deps: Deps, checkpoint_db: Path, thread: str, final: dict) -> State:
    """A person checked the document: record the corrected values and finish the thread."""
    deps.reviews.approve(thread, final)
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_db)) as saver:
        graph = build_graph(deps).compile(checkpointer=saver)
        return await graph.ainvoke(
            Command(resume={"final": final}),
            {"configurable": {"thread_id": thread}},
            durability="exit",
        )
