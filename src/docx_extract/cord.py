"""CORD v2 receipts (Park et al., 2019; CC BY 4.0): loading, the JSON schema, training targets.

Each receipt has a photo and a `gt_parse` label: menu lines (name, count, price, sub-items)
plus sub_total and total blocks. Labels are the text as printed ("60.000"), and they are
scored with Donut's scorer, so the model is asked to copy values exactly as printed.
`valid_line` holds the dataset's own word-level OCR, used for the OCR-oracle diagnostic.
"""

import json
from pathlib import Path

SPLITS = {"train": "train-*.parquet", "dev": "validation-*.parquet", "test": "test-*.parquet"}

ITEM = ["nm", "num", "unitprice", "cnt", "discountprice", "price", "itemsubtotal", "vatyn", "etc"]
SUB_ITEM = ["nm", "unitprice", "cnt", "price"]
SUB_TOTAL = [
    "subtotal_price",
    "discount_price",
    "service_price",
    "othersvc_price",
    "tax_price",
    "etc",
]
TOTAL = [
    "total_price",
    "total_etc",
    "cashprice",
    "changeprice",
    "creditcardprice",
    "emoneyprice",
    "menutype_cnt",
    "menuqty_cnt",
]


def _obj(keys: list[str], extra: dict | None = None) -> dict:
    props = {k: {"type": "string"} for k in keys}
    props.update(extra or {})
    return {"type": "object", "properties": props, "additionalProperties": False}


# Every field is optional: a receipt only has some of them.
SCHEMA = _obj(
    [],
    {
        "menu": {
            "type": "array",
            "items": _obj(ITEM, {"sub": {"type": "array", "items": _obj(SUB_ITEM)}}),
        },
        "void_menu": {"type": "array", "items": _obj(["nm", "price"])},
        "sub_total": _obj(SUB_TOTAL),
        "total": _obj(TOTAL),
    },
)

PROMPT = """Extract the receipt into JSON.
- menu: one object per purchased line: nm (item name), num (item code), unitprice, cnt (count),
  discountprice, price (line total), sub (list of sub-items/options with nm, unitprice, cnt, price)
- void_menu: cancelled lines
- sub_total: subtotal_price, discount_price, service_price, othersvc_price, tax_price, etc
- total: total_price, total_etc, cashprice, changeprice, creditcardprice, emoneyprice,
  menutype_cnt (number of item types), menuqty_cnt (number of items)
Copy every value exactly as printed (keep dots, commas and symbols). Leave out fields that are
not on the receipt."""


def normalise(gt: dict) -> dict:
    """Training target: lists where the schema has lists, and list-valued leaves (rare) joined."""

    def leaf(v):
        return " ".join(v) if isinstance(v, list) else v

    def obj(d: dict, keys: list[str]) -> dict:
        return {k: leaf(d[k]) for k in keys if k in d and not isinstance(d[k], dict)}

    def as_list(v):
        return v if isinstance(v, list) else [v]

    out: dict = {}
    if "menu" in gt:
        items = []
        for m in as_list(gt["menu"]):
            item = obj(m, ITEM)
            if "sub" in m:
                item["sub"] = [obj(s, SUB_ITEM) for s in as_list(m["sub"])]
            items.append(item)
        out["menu"] = items
    if "void_menu" in gt:
        out["void_menu"] = [obj(v, ["nm", "price"]) for v in as_list(gt["void_menu"])]
    for block, keys in (("sub_total", SUB_TOTAL), ("total", TOTAL)):
        if block in gt:
            src = gt[block][0] if isinstance(gt[block], list) else gt[block]
            out[block] = obj(src, keys)
    return out


def ocr_text(gt: dict) -> str:
    """The dataset's own OCR (valid_line), one line per text line, top to bottom."""
    words = []
    for line in gt.get("valid_line", []):
        for w in line.get("words", []):
            q = w["quad"]
            top, bottom = min(q["y1"], q["y2"]), max(q["y3"], q["y4"])
            words.append(((top + bottom) / 2, bottom - top, q["x1"], w["text"]))
    # CORD splits one printed row into several labelled "lines"; regroup words into visual
    # rows (centres within half a word height), then read each row left to right.
    rows: list[list] = []
    for w in sorted(words):
        if rows and abs(w[0] - rows[-1][0][0]) < 0.5 * max(w[1], rows[-1][0][1], 1):
            rows[-1].append(w)
        else:
            rows.append([w])
    return "\n".join(" ".join(t for *_, t in sorted(r, key=lambda w: w[2])) for r in rows)


def export(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    """Write data/cord/<split>/<id>.png and data/cord/<split>.jsonl (id, image, gt, ocr)."""
    import pyarrow.parquet as pq

    counts = {}
    for split, pattern in SPLITS.items():
        rows = []
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        files = sorted((raw_dir / "data").glob(pattern))
        i = 0
        for f in files:
            table = pq.read_table(f)
            for rec in table.to_pylist():
                gt = json.loads(rec["ground_truth"])
                rid = f"cord_{split}_{i:04d}"
                image = out_dir / split / f"{rid}.png"
                if not image.exists():  # original PNG bytes, untouched (re-encoding cost ~1 F1)
                    image.write_bytes(rec["image"]["bytes"])
                rows.append(
                    {"id": rid, "image": str(image), "gt": gt["gt_parse"], "ocr": ocr_text(gt)}
                )
                i += 1
        (out_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        counts[split] = len(rows)
    return counts
