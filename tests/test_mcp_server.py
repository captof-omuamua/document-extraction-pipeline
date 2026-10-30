from mcp.client import Client

from docx_extract import mcp_server


async def test_tools_are_listed_through_a_real_mcp_client():
    async with Client(mcp_server.server) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"extract_document", "list_review_queue", "approve_document"}
