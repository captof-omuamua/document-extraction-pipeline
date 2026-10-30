"""Score CORD predictions with Donut's own evaluator (field F1 and TED accuracy), plus
fully-correct receipts and line-item accuracy.

Run: python scripts/score.py outputs/predictions/<dataset>_<split>_<method>.jsonl [...]
Writes reports/<name>.json next to printing a table.
"""

import json
import sys
from pathlib import Path

from docx_extract.config import ROOT
from docx_extract.metrics import score_cord, score_gst

if __name__ == "__main__":
    print("| Predictions | Receipts | Field F1 | TED acc | Fully correct | Line items right |")
    print("|---|---|---|---|---|---|")
    for path in map(Path, sys.argv[1:]):
        name = path.name.removesuffix(".jsonl")
        dataset = name.split("_")[0]
        split = (
            "_".join(name.split("_")[1:3]) if name.startswith("gst_test") else name.split("_")[1]
        )
        key = "gt" if dataset == "cord" else "label"
        gold = {
            json.loads(line)["id"]: json.loads(line)[key]
            for line in (ROOT / f"data/{dataset}/{split}.jsonl").open()
        }
        preds = {json.loads(line)["id"]: json.loads(line)["pred"] for line in path.open()}
        s = (score_cord if dataset == "cord" else score_gst)(preds, gold)
        (ROOT / "reports" / f"{name}.json").write_text(json.dumps(s, indent=1))
        print(
            f"| {name} | {s['receipts']} | {100 * s['field_f1']:.2f} | "
            f"{100 * s['ted_accuracy']:.2f} | {100 * s['fully_correct']:.1f}% | "
            f"{100 * s['line_items_right']:.1f}% |"
        )
