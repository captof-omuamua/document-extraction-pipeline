"""Straight-through processing (STP): how many documents need no human, and are they right?

  --choose   on DEV predictions: pick the field-confidence cut-off (98% field accuracy) per
             document type, and whether CORD's arithmetic rules help (they flag ~10% of
             correct gold receipts). Writes reports/routing.json.
  default    on TEST predictions with the dev choices: STP rate, STP documents fully correct,
             wrong documents that slipped through, and (GST checks set) planted problems caught.

python scripts/eval_routing.py --choose --cord PRED_dev.jsonl --gst PRED_dev.jsonl
python scripts/eval_routing.py --cord PRED_test.jsonl --gst PRED_test_seen.jsonl \
    PRED_test_unseen.jsonl --checks PRED_checks.jsonl
"""

import argparse
import json
from datetime import date
from pathlib import Path

from docx_extract.config import ROOT
from docx_extract.donut_eval import JSONParseEvaluator
from docx_extract.routing import choose_cutoff, decide, field_correctness
from docx_extract.rules import check_invoice, three_way_match

EV = JSONParseEvaluator()
TODAY = date(2026, 10, 30)


def read(path) -> list[dict]:
    return [json.loads(line) for line in Path(path).open()]


def gold_for(pred_path: str) -> dict[str, dict]:
    name = Path(pred_path).name
    if name.startswith("cord_"):
        split = name.split("_")[1]
        return {r["id"]: r for r in read(ROOT / f"data/cord/{split}.jsonl")}
    split = next(
        s for s in ("test_seen", "test_unseen", "checks", "dev") if name.startswith(f"gst_{s}_")
    )
    return {r["id"]: r for r in read(ROOT / f"data/gst/{split}.jsonl")}


def correct(pred: dict, gold: dict) -> bool:
    return EV.normalize_dict(pred) == EV.normalize_dict(gold)


def stp(rows, gold, doc_type, cutoff, use_rules) -> dict:
    n = len(rows)
    through = wrong_through = right_docs = 0
    for r in rows:
        g = gold[r["id"]]
        label = g["gt"] if doc_type == "receipt" else g["label"]
        ok = correct(r["pred"], label)
        right_docs += ok
        d = decide(
            doc_type, r["pred"], r["confidence"], cutoff, g.get("po"), g.get("grn"), use_rules
        )
        if d.straight_through:
            through += 1
            wrong_through += not ok
    return {
        "documents": n,
        "fully_correct": right_docs,
        "straight_through": through,
        "stp_rate": round(through / n, 4),
        "stp_fully_correct": round((through - wrong_through) / through, 4) if through else None,
        "wrong_but_straight_through": wrong_through,
        "wrong_docs_stopped": round(1 - wrong_through / (n - right_docs), 4)
        if n > right_docs
        else None,
    }


def choose(cord_path: str, gst_path: str) -> dict:
    out = {}
    for doc_type, path in (("receipt", cord_path), ("gst_invoice", gst_path)):
        rows, gold = read(path), gold_for(path)
        fields = []
        for r in rows:
            g = gold[r["id"]]
            label = g["gt"] if doc_type == "receipt" else g["label"]
            for p, ok in field_correctness(r["pred"], label):
                fields.append((r["confidence"].get(p, 0.0), ok))
        cut = choose_cutoff(fields, 0.98)
        options = {use: stp(rows, gold, doc_type, cut, use) for use in (True, False)}
        # keep the rules unless they only cost straight-through without catching more errors
        a, b = options[True], options[False]
        use_rules = not (
            b["wrong_but_straight_through"] <= a["wrong_but_straight_through"]
            and b["stp_rate"] > a["stp_rate"]
        )
        out[doc_type] = {
            "cutoff": cut,
            "use_rules": use_rules,
            "dev_with_rules": a,
            "dev_without_rules": b,
            "dev_fields": len(fields),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--cord", required=True)
    ap.add_argument("--gst", nargs="+", required=True)
    ap.add_argument("--checks")
    a = ap.parse_args()
    cfg_path = ROOT / "reports" / "routing.json"
    if a.choose:
        cfg = choose(a.cord, a.gst[0])
        cfg["cutoff"] = cfg["gst_invoice"]["cutoff"]  # the API's default document type
        cfg_path.write_text(json.dumps(cfg, indent=1))
        print(json.dumps(cfg, indent=1))
        return
    cfg = json.loads(cfg_path.read_text())
    result = {
        "receipt": stp(
            read(a.cord),
            gold_for(a.cord),
            "receipt",
            cfg["receipt"]["cutoff"],
            cfg["receipt"]["use_rules"],
        )
    }
    for path in a.gst:
        result[Path(path).name] = stp(
            read(path), gold_for(path), "gst_invoice", cfg["gst_invoice"]["cutoff"], True
        )
    if a.checks:  # planted problems: are they stopped, end to end, from extracted values?
        rows, gold = read(a.checks), gold_for(a.checks)
        planted = caught = clean = false_alarm = 0
        for r in rows:
            g = gold[r["id"]]
            d = decide(
                "gst_invoice",
                r["pred"],
                r["confidence"],
                cfg["gst_invoice"]["cutoff"],
                g["po"],
                g["grn"],
                True,
            )
            rules_hit = bool(
                check_invoice(r["pred"], TODAY) + three_way_match(r["pred"], g["po"], g["grn"])
            )
            if g["problems"]:
                planted += 1
                caught += not d.straight_through
            else:
                clean += 1
                false_alarm += rules_hit and correct(r["pred"], g["label"])
        result["checks"] = {
            "planted": planted,
            "stopped": caught,
            "catch_rate": round(caught / planted, 4),
            "clean": clean,
            "rule_false_alarms_on_correct_extractions": false_alarm,
        }
    (ROOT / "reports" / "routing_test.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
