"""Exports: every accepted document becomes one JSON line, one CSV row, and a row in an Excel
workbook (plus line items on a second sheet). Idempotent: a document key that was already
exported is not written again, so a retried or resumed pipeline cannot duplicate rows.
"""

import csv
import json
from pathlib import Path

HEADER = {
    "gst_invoice": [
        "doc_id",
        "invoice_number",
        "invoice_date",
        "po_number",
        "seller.name",
        "seller.gstin",
        "buyer.name",
        "buyer.gstin",
        "place_of_supply",
        "taxable_total",
        "cgst",
        "sgst",
        "igst",
        "round_off",
        "grand_total",
        "source",
    ],
    "receipt": [
        "doc_id",
        "sub_total.subtotal_price",
        "sub_total.tax_price",
        "sub_total.service_price",
        "sub_total.discount_price",
        "total.total_price",
        "total.cashprice",
        "total.changeprice",
        "total.creditcardprice",
        "source",
    ],
}
LINES = {
    "gst_invoice": ("items", ["description", "hsn", "qty", "rate", "gst_rate", "taxable_value"]),
    "receipt": ("menu", ["nm", "cnt", "unitprice", "price"]),
}


def get(d: dict, dotted: str) -> str:
    for part in dotted.split("."):
        d = d.get(part, {}) if isinstance(d, dict) else {}
    return d if isinstance(d, str) else ""


class Exporter:
    def __init__(self, out_dir: Path):
        self.dir = out_dir
        out_dir.mkdir(parents=True, exist_ok=True)

    def _done(self, doc_type: str) -> set[str]:
        path = self.dir / f"{doc_type}.jsonl"
        if not path.exists():
            return set()
        return {json.loads(line)["key"] for line in path.read_text().splitlines() if line}

    def export(self, doc_type: str, doc_id: str, data: dict, source: str, key: str) -> str:
        """Write one accepted document. Returns "written" or "already"."""
        if key in self._done(doc_type):
            return "already"
        with (self.dir / f"{doc_type}.jsonl").open("a") as f:
            f.write(
                json.dumps({"key": key, "doc_id": doc_id, "source": source, "data": data}) + "\n"
            )
        csv_path = self.dir / f"{doc_type}.csv"
        new = not csv_path.exists()
        with csv_path.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(HEADER[doc_type])
            w.writerow(
                [
                    doc_id if h == "doc_id" else source if h == "source" else get(data, h)
                    for h in HEADER[doc_type]
                ]
            )
        return "written"

    def excel(self, doc_type: str) -> Path:
        """Rebuild the workbook from the JSON lines: one sheet of documents, one of lines."""
        from openpyxl import Workbook

        wb = Workbook()
        docs = wb.active
        docs.title = "documents"
        docs.append(HEADER[doc_type])
        lines = wb.create_sheet("line_items")
        key, fields = LINES[doc_type]
        lines.append(["doc_id", *fields])
        path = self.dir / f"{doc_type}.jsonl"
        for line in path.read_text().splitlines() if path.exists() else []:
            row = json.loads(line)
            data = row["data"]
            docs.append(
                [
                    row["doc_id"]
                    if h == "doc_id"
                    else row["source"]
                    if h == "source"
                    else get(data, h)
                    for h in HEADER[doc_type]
                ]
            )
            for item in data.get(key, []) or []:
                lines.append([row["doc_id"], *(str(item.get(f, "")) for f in fields)])
        out = self.dir / f"{doc_type}.xlsx"
        wb.save(out)
        return out
