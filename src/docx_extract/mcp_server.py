"""MCP server: document extraction tools for Claude Desktop / Claude Code (or any MCP client).

  extract_document   a PDF or image on this machine -> fields, straight-through or review
  list_review_queue  documents waiting for a person, with the fields to check and why
  approve_document   corrected values for a waiting document; it is then exported

Run over stdio:  docx-extract-mcp   (installed by `pip install .`)
"""

import json
from pathlib import Path

from mcp.server import MCPServer

from docx_extract import api

server = MCPServer(
    name="document-extraction",
    instructions="Extract invoices and receipts into checked JSON. Documents that are not "
    "certain wait in a review queue; approve_document resolves them.",
)


@server.tool()
async def extract_document(path: str, doc_type: str = "gst_invoice") -> dict:
    """Extract a document (PDF, PNG or JPEG under the project's data/ folder).
    doc_type: "gst_invoice" or "receipt". Returns the decision and any fields to check."""
    result = await api.by_path(api.ByPath(path=path, doc_type=doc_type))
    item = api.queue.get(result["id"])
    if item:
        result["extracted"] = item["extracted"]
    return result


@server.tool()
async def list_review_queue(limit: int = 20) -> list[dict]:
    """Documents waiting for a person: id, type, flagged fields and the reasons."""
    return api.review_list(limit)


@server.tool()
async def approve_document(thread_id: str, final_json: str) -> dict:
    """Approve a waiting document with the corrected values (a JSON object, same shape as the
    extracted one). The document is then exported."""
    return await api._approve(thread_id, json.loads(final_json))


def main() -> None:
    Path(api.settings.review_db).parent.mkdir(parents=True, exist_ok=True)
    server.run("stdio")


if __name__ == "__main__":
    main()
