"""Synthetic Indian GST invoices, with labels that are correct by construction.

No public GST invoice dataset with verified labels exists (checked Oct 2026), so we generate
them: grocery/FMCG supplier invoices with valid GSTINs, HSN codes, CGST+SGST within a state or
IGST across states, round-off, and a matching purchase order (PO) and goods-received note (GRN).

  - 6 layout templates (fonts, label wording, column order, header layout, currency style).
    Templates 1-4 are used for train/dev; 5-6 are held out, so test measures unseen layouts.
  - About half the documents are degraded to look like phone photos.
  - A separate "checks" set has planted problems: wrong totals, tax mismatches, invalid
    GSTINs, IGST charged within a state, short deliveries and prices above the PO.
GST rates and HSN codes are illustrative, not tax advice.
"""

import io
import json
import random
from datetime import date, timedelta
from pathlib import Path

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
STATES = {
    "27": "Maharashtra",
    "29": "Karnataka",
    "07": "Delhi",
    "33": "Tamil Nadu",
    "36": "Telangana",
    "24": "Gujarat",
    "09": "Uttar Pradesh",
    "19": "West Bengal",
    "32": "Kerala",
    "06": "Haryana",
}
# (description, HSN, GST rate %, price range in rupees, unit)
GOODS = [
    ("Basmati Rice 5kg", "1006", 5, (450, 900), "BAG"),
    ("Sunflower Oil 1L", "1512", 5, (120, 190), "BTL"),
    ("Toothpaste 150g", "3306", 18, (85, 140), "PCS"),
    ("Detergent Powder 1kg", "3402", 18, (90, 210), "PKT"),
    ("Glucose Biscuits 200g", "1905", 5, (20, 45), "PKT"),
    ("Instant Noodles 70g x12", "1902", 5, (140, 190), "BOX"),
    ("Assam Tea 500g", "0902", 5, (220, 320), "PKT"),
    ("Shampoo 340ml", "3305", 18, (180, 360), "BTL"),
    ("Paneer 200g", "0406", 5, (80, 110), "PKT"),
    ("Toned Milk 1L", "0401", 0, (54, 68), "PKT"),
    ("Chocolate Bar 50g", "1806", 18, (40, 99), "PCS"),
    ("Cola 750ml", "2202", 40, (40, 45), "BTL"),
    ("Bath Soap 125g x4", "3401", 18, (140, 230), "PKT"),
    ("Cow Ghee 1L", "0405", 5, (520, 690), "TIN"),
    ("Tomato Ketchup 1kg", "2103", 5, (120, 170), "BTL"),
    ("Almonds 500g", "0802", 5, (380, 560), "PKT"),
    ("Whole Wheat Atta 10kg", "1101", 0, (380, 520), "BAG"),
    ("Hand Wash Refill 750ml", "3401", 18, (99, 160), "PCS"),
    ("Coffee Powder 200g", "0901", 5, (240, 420), "JAR"),
    ("Floor Cleaner 1L", "3808", 18, (150, 230), "BTL"),
]


# --- GSTIN ------------------------------------------------------------------------------


def gstin_checksum(first14: str) -> str:
    """GSTIN check character (mod-36, alternating factors 1 and 2 from the left)."""
    total = 0
    for i, ch in enumerate(first14):
        product = CHARS.index(ch) * (2 if i % 2 else 1)
        total += product // 36 + product % 36
    return CHARS[(36 - total % 36) % 36]


def gstin_valid(g: str) -> bool:
    g = g.strip().upper()
    return (
        len(g) == 15
        and g[:2].isdigit()
        and g[2:7].isalpha()
        and g[7:11].isdigit()
        and g[11].isalpha()
        and g[13] == "Z"
        and all(c in CHARS for c in g)
        and gstin_checksum(g[:14]) == g[14]
    )


def make_gstin(rng: random.Random, state: str) -> str:
    pan = (
        "".join(rng.choice(CHARS[10:]) for _ in range(3))
        + rng.choice("CFP")
        + rng.choice(CHARS[10:])
        + f"{rng.randint(0, 9999):04d}"
        + rng.choice(CHARS[10:])
    )
    first14 = f"{state}{pan}{rng.choice('123')}Z"
    return first14 + gstin_checksum(first14)


# --- money formatting ---------------------------------------------------------------------


def inr(x: float) -> str:
    """Indian digit grouping: 123456.5 -> '1,23,456.50'."""
    neg, x = x < 0, abs(x)
    whole, frac = f"{x:.2f}".split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join([head, *groups, tail]) if head else ",".join([*groups, tail])
    return ("-" if neg else "") + f"{whole}.{frac}"


def words_inr(n: int) -> str:
    """Amount in words with Indian units (lakh, crore)."""
    ones = (
        "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen "
        "Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen"
    ).split()
    tens = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()

    def two(k):
        return ones[k] if k < 20 else tens[k // 10] + ("" if k % 10 == 0 else " " + ones[k % 10])

    def three(k):
        h, r = divmod(k, 100)
        return ((ones[h] + " Hundred" + (" " if r else "")) if h else "") + (two(r) if r else "")

    parts = []
    for unit, size in (("Crore", 10**7), ("Lakh", 10**5), ("Thousand", 1000)):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{three(q)} {unit}")
    if n or not parts:
        parts.append(three(n) if n else "Zero")
    return "Rupees " + " ".join(parts) + " Only"


# --- invoice content ----------------------------------------------------------------------


def make_invoice(rng: random.Random, faker) -> dict:
    """One invoice's facts (numbers as floats) plus its PO and GRN."""
    seller_state = rng.choice(list(STATES))
    intra = rng.random() < 0.6
    buyer_state = seller_state if intra else rng.choice([s for s in STATES if s != seller_state])
    n_items = rng.choice(
        [2, 3, 4, 5, 6, 8, 10, 12]
        + ([24, 30] if rng.random() < 0.15 else [])
        + ([36, 40] if rng.random() < 0.1 else [])
    )
    items = []
    for g in rng.sample(GOODS, min(n_items, len(GOODS))) + rng.sample(GOODS, max(0, n_items - 20)):
        desc, hsn, rate_pct, (lo, hi), unit = g
        qty = rng.choice([1, 2, 3, 4, 5, 6, 10, 12, 20, 24, 30, 48])
        rate = round(rng.uniform(lo, hi) * rng.choice([0.85, 0.9, 1.0]), 2)
        taxable = round(qty * rate, 2)
        items.append(
            {
                "description": desc,
                "hsn": hsn,
                "qty": qty,
                "unit": unit,
                "rate": rate,
                "taxable_value": taxable,
                "gst_rate": rate_pct,
            }
        )
    tax = sum(it["taxable_value"] * it["gst_rate"] / 100 for it in items)
    taxable_total = round(sum(it["taxable_value"] for it in items), 2)
    cgst = sgst = round(tax / 2, 2) if intra else 0.0
    igst = 0.0 if intra else round(tax, 2)
    exact = taxable_total + cgst + sgst + igst
    grand = float(round(exact))
    day = date(2026, 1, 1) + timedelta(days=rng.randint(0, 290))
    po_number = f"PO/{day.year}/{rng.randint(10000, 99999)}"
    inv = {
        "invoice_number": f"{rng.choice(['INV', 'GST', 'TI', 'BL'])}/{rng.randint(100, 9999)}/"
        f"{day.strftime('%y')}-{int(day.strftime('%y')) + 1}",
        "invoice_date": day,
        "po_number": po_number,
        "seller": {
            "name": faker.company()
            + rng.choice([" Traders", " Distributors", " Foods Pvt Ltd", " Agencies"]),
            "address": faker.address().replace("\n", ", "),
            "gstin": make_gstin(rng, seller_state),
            "state": seller_state,
        },
        "buyer": {
            "name": rng.choice(
                [
                    "QuickKart Retail Pvt Ltd",
                    "DailyBasket Stores LLP",
                    "TenMin Mart Pvt Ltd",
                    "FreshCart Dark Store #" + str(rng.randint(10, 99)),
                ]
            ),
            "address": faker.address().replace("\n", ", "),
            "gstin": make_gstin(rng, buyer_state),
            "state": buyer_state,
        },
        "items": items,
        "taxable_total": taxable_total,
        "cgst": cgst,
        "sgst": sgst,
        "igst": igst,
        "round_off": round(grand - exact, 2),
        "grand_total": grand,
    }
    po = {
        "po_number": po_number,
        "lines": [
            {
                "hsn": it["hsn"],
                "description": it["description"],
                "qty": it["qty"],
                "rate": it["rate"],
            }
            for it in items
        ],
    }
    grn = {
        "po_number": po_number,
        "lines": [
            {"hsn": it["hsn"], "description": it["description"], "received_qty": it["qty"]}
            for it in items
        ],
    }
    return {"invoice": inv, "po": po, "grn": grn, "problems": []}


def plant_problem(rng: random.Random, doc: dict) -> None:
    """Make one thing wrong on purpose (for the checks set). The label stays what is printed."""
    inv = doc["invoice"]
    kind = rng.choice(
        [
            "total_wrong",
            "tax_mismatch",
            "bad_gstin",
            "igst_within_state",
            "short_delivery",
            "price_above_po",
        ]
    )
    if kind == "total_wrong":
        inv["grand_total"] += rng.choice([-1, 1]) * rng.choice([10, 50, 100, 1000])
    elif kind == "tax_mismatch":
        if inv["igst"]:
            inv["igst"] = round(inv["igst"] * rng.choice([0.5, 1.5]), 2)
        else:
            inv["sgst"] = round(inv["sgst"] * rng.choice([0.5, 2.0]), 2)
        inv["grand_total"] = float(
            round(inv["taxable_total"] + inv["cgst"] + inv["sgst"] + inv["igst"])
        )
        inv["round_off"] = round(
            inv["grand_total"] - (inv["taxable_total"] + inv["cgst"] + inv["sgst"] + inv["igst"]), 2
        )
    elif kind == "bad_gstin":
        g = inv["seller"]["gstin"]
        inv["seller"]["gstin"] = g[:14] + rng.choice([c for c in CHARS if c != g[14]])
    elif kind == "igst_within_state":
        if inv["igst"]:  # make it intra-state on paper: buyer in the seller's state
            st = inv["seller"]["state"]
            g = inv["buyer"]["gstin"]
            inv["buyer"]["state"] = st
            inv["buyer"]["gstin"] = st + g[2:14] + gstin_checksum(st + g[2:14])
        else:
            inv["igst"], inv["cgst"], inv["sgst"] = round(inv["cgst"] * 2, 2), 0.0, 0.0
    elif kind == "short_delivery":
        line = rng.choice(doc["grn"]["lines"])
        line["received_qty"] = max(0, line["received_qty"] - rng.randint(1, 3))
    elif kind == "price_above_po":
        line = rng.choice(doc["po"]["lines"])
        line["rate"] = round(line["rate"] * rng.choice([0.8, 0.9]), 2)
    doc["problems"].append(kind)


# --- templates and rendering -------------------------------------------------------------

TEMPLATES = {
    1: {
        "font": "DejaVuSans",
        "title": "TAX INVOICE",
        "no": "Invoice No.",
        "date": "Date",
        "date_fmt": "%d/%m/%Y",
        "gstin": "GSTIN",
        "cur": "₹",
        "cols": ["sno", "desc", "hsn", "qty", "rate", "taxable", "gst"],
        "seller_side": "left",
        "grid": True,
    },
    2: {
        "font": "Helvetica",
        "title": "Tax Invoice",
        "no": "Bill No",
        "date": "Bill Date",
        "date_fmt": "%d-%b-%Y",
        "gstin": "GST No.",
        "cur": "Rs.",
        "cols": ["desc", "hsn", "gst", "qty", "rate", "taxable"],
        "seller_side": "center",
        "grid": False,
    },
    3: {
        "font": "DejaVuSerif",
        "title": "GST INVOICE",
        "no": "Invoice #",
        "date": "Invoice Date",
        "date_fmt": "%d.%m.%Y",
        "gstin": "GSTIN/UIN",
        "cur": "₹",
        "cols": ["sno", "hsn", "desc", "qty", "rate", "gst", "taxable"],
        "seller_side": "right",
        "grid": True,
    },
    4: {
        "font": "Courier",
        "title": "INVOICE (GST)",
        "no": "Inv No",
        "date": "Dated",
        "date_fmt": "%d/%m/%y",
        "gstin": "GSTIN",
        "cur": "Rs",
        "cols": ["sno", "desc", "qty", "rate", "hsn", "gst", "taxable"],
        "seller_side": "left",
        "grid": False,
    },
    5: {
        "font": "DejaVuSans",
        "title": "Tax Invoice cum Delivery Challan",
        "no": "Document No.",
        "date": "Doc. Date",
        "date_fmt": "%d %B %Y",
        "gstin": "Supplier GSTIN",
        "cur": "INR",
        "cols": ["desc", "qty", "rate", "taxable", "hsn", "gst"],
        "seller_side": "right",
        "grid": True,
    },
    6: {
        "font": "Times-Roman",
        "title": "TAX INVOICE - ORIGINAL FOR RECIPIENT",
        "no": "Ref No",
        "date": "Date of Issue",
        "date_fmt": "%Y-%m-%d",
        "gstin": "GSTN",
        "cur": "Rs.",  # Times-Roman has no ₹ glyph
        "cols": ["sno", "hsn", "desc", "gst", "qty", "rate", "taxable"],
        "seller_side": "center",
        "grid": False,
    },
}
COL_HEAD = {
    "sno": "S.No",
    "desc": "Description of Goods",
    "hsn": "HSN",
    "qty": "Qty",
    "rate": "Rate",
    "taxable": "Taxable Value",
    "gst": "GST %",
}
_FONTS_READY = False


def _register_fonts() -> None:
    global _FONTS_READY
    if _FONTS_READY:
        return
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    base = Path("/usr/share/fonts/truetype/dejavu")
    for name in ["DejaVuSans", "DejaVuSerif"]:
        pdfmetrics.registerFont(TTFont(name, str(base / f"{name}.ttf")))
        pdfmetrics.registerFont(TTFont(name + "-Bold", str(base / f"{name}-Bold.ttf")))
    _FONTS_READY = True


def printed(doc: dict, template: int) -> dict:
    """The label: every field exactly as it is printed on the page."""
    t, inv = TEMPLATES[template], doc["invoice"]
    label = {
        "invoice_number": inv["invoice_number"],
        "invoice_date": inv["invoice_date"].strftime(t["date_fmt"]),
        "po_number": inv["po_number"],
        "seller": {"name": inv["seller"]["name"], "gstin": inv["seller"]["gstin"]},
        "buyer": {"name": inv["buyer"]["name"], "gstin": inv["buyer"]["gstin"]},
        "place_of_supply": f"{STATES[inv['buyer']['state']]} ({inv['buyer']['state']})",
        "items": [
            {
                "description": it["description"],
                "hsn": it["hsn"],
                "qty": str(it["qty"]),
                "rate": inr(it["rate"]),
                "gst_rate": f"{it['gst_rate']}%",
                "taxable_value": inr(it["taxable_value"]),
            }
            for it in inv["items"]
        ],
        "taxable_total": inr(inv["taxable_total"]),
        "round_off": inr(inv["round_off"]),
        "grand_total": inr(inv["grand_total"]),
    }
    for k in ("cgst", "sgst", "igst"):
        if inv[k]:
            label[k] = inr(inv[k])
    return label


def render_pdf(doc: dict, template: int) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    _register_fonts()
    t, lab = TEMPLATES[template], printed(doc, template)
    font = t["font"]
    bold = {
        "Helvetica": "Helvetica-Bold",
        "Courier": "Courier-Bold",
        "Times-Roman": "Times-Bold",
    }.get(font, font + "-Bold")
    st = ParagraphStyle("s", fontName=font, fontSize=8.5, leading=11)
    big = ParagraphStyle(
        "b",
        fontName=bold,
        fontSize=13,
        leading=16,
        alignment={"left": 0, "center": 1, "right": 2}[t["seller_side"]],
    )
    inv, cur = doc["invoice"], t["cur"]
    seller = (
        f"<b>{inv['seller']['name']}</b><br/>{inv['seller']['address']}<br/>"
        f"{t['gstin']}: {lab['seller']['gstin']}<br/>State: "
        f"{STATES[inv['seller']['state']]} ({inv['seller']['state']})"
    )
    buyer = (
        f"<b>Bill To:</b> {lab['buyer']['name']}<br/>{inv['buyer']['address']}<br/>"
        f"GSTIN: {lab['buyer']['gstin']}<br/>Place of Supply: {lab['place_of_supply']}"
    )
    meta = (
        f"{t['no']}: {lab['invoice_number']}<br/>{t['date']}: {lab['invoice_date']}<br/>"
        f"PO No: {lab['po_number']}"
    )
    story = [Paragraph(t["title"], big), Spacer(1, 3 * mm)]
    head = [[Paragraph(seller, st), Paragraph(meta, st)]]
    if t["seller_side"] == "right":
        head = [[Paragraph(meta, st), Paragraph(seller, st)]]
    story += [
        Table(head, colWidths=[110 * mm, 70 * mm]),
        Spacer(1, 3 * mm),
        Paragraph(buyer, st),
        Spacer(1, 4 * mm),
    ]

    cell = {
        "desc": "description",
        "hsn": "hsn",
        "qty": "qty",
        "rate": "rate",
        "taxable": "taxable_value",
        "gst": "gst_rate",
    }
    rows = [[COL_HEAD[c] for c in t["cols"]]]
    for i, it in enumerate(lab["items"], 1):
        rows.append([str(i) if c == "sno" else it[cell[c]] for c in t["cols"]])
    widths = {"sno": 10, "desc": 62, "hsn": 16, "qty": 14, "rate": 24, "taxable": 30, "gst": 16}
    table = Table(rows, colWidths=[widths[c] * mm for c in t["cols"]], repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, -1), font, 8.5),
        ("FONT", (0, 0), (-1, 0), bold, 8.5),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    if "desc" in t["cols"]:  # descriptions read left to right
        d = t["cols"].index("desc")
        style.append(("ALIGN", (d, 1), (d, -1), "LEFT"))
    if t["grid"]:
        style.append(("GRID", (0, 0), (-1, -1), 0.4, colors.grey))
    else:
        style.append(("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black))
    table.setStyle(TableStyle(style))
    story += [table, Spacer(1, 4 * mm)]

    totals = [["Taxable Value", f"{cur} {lab['taxable_total']}"]]
    for k in ("cgst", "sgst", "igst"):
        if k in lab:
            totals.append([k.upper(), f"{cur} {lab[k]}"])
    totals += [["Round Off", lab["round_off"]], ["Grand Total", f"{cur} {lab['grand_total']}"]]
    tt = Table(totals, colWidths=[40 * mm, 40 * mm], hAlign="RIGHT")
    tt.setStyle(
        TableStyle(
            [
                ("FONT", (0, 0), (-1, -1), font, 9),
                ("FONT", (0, -1), (-1, -1), bold, 10),
                ("ALIGN", (1, 0), (1, -1), "RIGHT"),
            ]
        )
    )
    story += [tt, Spacer(1, 3 * mm), Paragraph(words_inr(int(inv["grand_total"])), st)]

    buf = io.BytesIO()
    SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
    ).build(story)
    return buf.getvalue()


def to_images(pdf: bytes, scale: float = 2.0) -> list:
    import pypdfium2 as pdfium

    pdf_doc = pdfium.PdfDocument(pdf)
    return [pdf_doc[i].render(scale=scale).to_pil().convert("RGB") for i in range(len(pdf_doc))]


def degrade(img, rng: random.Random):
    """Look like a phone photo of a printout: tilt, blur, uneven light, noise, JPEG."""
    from PIL import Image, ImageEnhance, ImageFilter

    img = img.rotate(
        rng.uniform(-2.5, 2.5), expand=True, fillcolor=(235, 233, 228), resample=Image.BICUBIC
    )
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.1)))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.85, 1.05))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.8, 1.0))
    noise = Image.effect_noise(img.size, rng.uniform(8, 18)).convert("RGB")
    img = Image.blend(img, noise, 0.06)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(55, 75))
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")


SPLIT_PLAN = {  # split -> (count, templates, share with a planted problem)
    "train": (1000, [1, 2, 3, 4], 0.0),
    "dev": (200, [1, 2, 3, 4], 0.0),
    "test_seen": (150, [1, 2, 3, 4], 0.0),
    "test_unseen": (150, [5, 6], 0.0),
    "checks": (200, [1, 2, 3, 4, 5, 6], 0.35),
}


def build(out_dir: Path, seed: int = 0) -> dict[str, int]:
    """Render every split to out_dir/<split>/ and write out_dir/<split>.jsonl."""
    from faker import Faker

    faker = Faker("en_IN")
    counts = {}
    for k, (split, (n, templates, problem_share)) in enumerate(SPLIT_PLAN.items()):
        rng = random.Random(seed * 1000 + k)
        Faker.seed(seed * 1000 + k)
        (out_dir / split).mkdir(parents=True, exist_ok=True)
        rows = []
        for i in range(n):
            doc = make_invoice(rng, faker)
            if rng.random() < problem_share:
                plant_problem(rng, doc)
            template = rng.choice(templates)
            pages = to_images(render_pdf(doc, template))
            photo = rng.random() < 0.5
            paths = []
            for p, img in enumerate(pages):
                if photo:
                    img = degrade(img, rng)
                path = out_dir / split / f"gst_{split}_{i:04d}_p{p + 1}.jpg"
                img.save(path, quality=90)
                paths.append(str(path))
            inv = doc["invoice"]
            rows.append(
                {
                    "id": f"gst_{split}_{i:04d}",
                    "template": template,
                    "photo": photo,
                    "pages": paths,
                    "label": printed(doc, template),
                    "po": doc["po"],
                    "grn": doc["grn"],
                    "problems": doc["problems"],
                    "facts": {
                        "seller_state": inv["seller"]["state"],
                        "buyer_state": inv["buyer"]["state"],
                    },
                }
            )
        (out_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        counts[split] = n
    return counts
