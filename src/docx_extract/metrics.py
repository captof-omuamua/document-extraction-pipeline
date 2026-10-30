"""Scores. CORD uses Donut's own evaluator so numbers compare with the Donut paper/README:
  field F1      exact (key path, value) pairs, pooled over all receipts
  TED accuracy  1 - tree edit distance / size of the gold tree, averaged over receipts
Plus two stricter, business-style numbers:
  fully correct      the whole receipt matches (Donut's normalised form)
  line items right   share of gold menu lines reproduced exactly (name, count, price)
"""

import json
from collections import Counter


def _lines(d: dict, key: str = "menu", fields: tuple = ("nm", "cnt", "price")) -> Counter:
    menu = d.get(key, [])
    menu = menu if isinstance(menu, list) else [menu]

    def key(v):  # predictions can hold lists or dicts where a string is expected
        return v if isinstance(v, str) or v is None else json.dumps(v, sort_keys=True)

    return Counter(
        (key(m.get("nm")), key(m.get("cnt")), key(m.get("price")))
        for m in menu
        if isinstance(m, dict)
    )


def score_cord(
    preds: dict[str, dict],
    gold: dict[str, dict],
    lines_key: str = "menu",
    line_fields: tuple = ("nm", "cnt", "price"),
) -> dict:
    """Also used for GST invoices with lines_key="items"."""
    from docx_extract.donut_eval import JSONParseEvaluator

    ev = JSONParseEvaluator()
    ids = sorted(gold)
    p = [preds.get(i) or {} for i in ids]
    g = [gold[i] for i in ids]
    teds = [ev.cal_acc(pi, gi) for pi, gi in zip(p, g, strict=True)]
    exact = sum(ev.normalize_dict(pi) == ev.normalize_dict(gi) for pi, gi in zip(p, g, strict=True))
    lines_right = lines_total = 0
    for pi, gi in zip(p, g, strict=True):
        gl, pl = _lines(gi, lines_key, line_fields), _lines(pi, lines_key, line_fields)
        lines_total += sum(gl.values())
        lines_right += sum((gl & pl).values())
    return {
        "receipts": len(ids),
        "field_f1": ev.cal_f1(p, g),
        "ted_accuracy": sum(teds) / len(teds),
        "fully_correct": exact / len(ids),
        "line_items_right": lines_right / lines_total if lines_total else 0.0,
        "per_receipt_ted": dict(zip(ids, teds, strict=True)),
    }


GST_LINE = ("description", "qty", "rate", "taxable_value")


def score_gst(preds: dict[str, dict], gold: dict[str, dict]) -> dict:
    return score_cord(preds, gold, "items", GST_LINE)
