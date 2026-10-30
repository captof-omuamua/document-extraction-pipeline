"""Diagnostic: do the gold labels pass the rules? A rule that correct labels often break can't
be trusted to catch extraction errors, so this runs before any routing is tuned.

  CORD dev+test: share of receipts each rule checks, and share it flags (should be ~0)
  GST clean splits: must be 100% clean (also sanity-checks the generator)
  GST checks split: every planted problem must be caught, and nothing else flagged
Writes reports/rules_on_gold.md.
"""

import json
from collections import Counter
from datetime import date

from docx_extract.config import ROOT
from docx_extract.rules import check_invoice, check_receipt, three_way_match


def read(path):
    return [json.loads(line) for line in path.open()]


def main() -> None:
    lines = [
        "# Rules on gold labels",
        "",
        "## CORD (dev + test, 200 receipts)",
        "",
        "| Rule | Receipts flagged |",
        "|---|---|",
    ]
    cord = read(ROOT / "data/cord/dev.jsonl") + read(ROOT / "data/cord/test.jsonl")
    flagged = Counter(v.rule for r in cord for v in check_receipt(r["gt"]))
    for rule in ["items_sum_to_subtotal", "subtotal_to_total", "cash_minus_total_is_change"]:
        lines.append(f"| {rule} | {flagged[rule]} of {len(cord)} |")
    clean_cord = sum(not check_receipt(r["gt"]) for r in cord)
    lines += ["", f"Gold receipts passing every rule: {clean_cord} of {len(cord)}", ""]

    today = date(2026, 10, 30)
    lines += [
        "## GST invoices",
        "",
        "| Split | Invoices | Flagged | Planted problems | Caught |",
        "|---|---|---|---|---|",
    ]
    for split in ["train", "dev", "test_seen", "test_unseen", "checks"]:
        rows = read(ROOT / f"data/gst/{split}.jsonl")
        flagged_docs = planted = caught = 0
        missed = Counter()
        for r in rows:
            v = check_invoice(r["label"], today) + three_way_match(r["label"], r["po"], r["grn"])
            flagged_docs += bool(v)
            if r["problems"]:
                planted += 1
                caught += bool(v)
                if not v:
                    missed[r["problems"][0]] += 1
        lines.append(f"| {split} | {len(rows)} | {flagged_docs} | {planted} | {caught} |")
        if missed:
            lines.append(f"| ↳ missed | | | {dict(missed)} | |")
    text = "\n".join(lines) + "\n"
    (ROOT / "reports" / "rules_on_gold.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
