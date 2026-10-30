"""Business rules: checks that extracted values agree with each other and with the PO and GRN.

Each check returns Violations naming the fields involved, so the review page can highlight
exactly what to look at. A check that lacks its inputs (e.g. no subtotal printed) is skipped,
not failed: receipts vary in what they print.
"""

import re
from dataclasses import dataclass
from datetime import date, datetime

from docx_extract.gst import STATES, gstin_valid


@dataclass
class Violation:
    rule: str
    fields: list[str]
    detail: str


# --- numbers --------------------------------------------------------------------------------


def parse_number(text: str | None, style: str = "auto") -> float | None:
    """Printed amount -> float. style="id": '60.000' = 60000 (Indonesian thousands dots);
    style="in": '1,23,456.50' (commas group, dot is decimal); "auto" guesses."""
    if text is None:
        return None
    s = re.sub(r"[^\d.,\-]", "", str(text))
    neg = s.startswith("-")
    s = s.lstrip("-")
    if not s or not any(c.isdigit() for c in s):
        return None
    seps = [c for c in s if c in ".,"]
    if style == "in" or (style == "auto" and "," in s and "." in s and s.rfind(".") > s.rfind(",")):
        s = s.replace(",", "")
    elif seps:
        last = max(s.rfind("."), s.rfind(","))
        tail = s[last + 1 :]
        if style == "id" or len(tail) == 3:  # thousands separators only
            s = s.replace(".", "").replace(",", "")
        else:  # the last separator is the decimal point
            s = s[:last].replace(".", "").replace(",", "") + "." + tail
    try:
        v = float(s)
    except ValueError:
        return None
    return -v if neg else v


def _close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol


# --- CORD receipts ----------------------------------------------------------------------------


def check_receipt(r: dict) -> list[Violation]:
    """Arithmetic on an Indonesian receipt (CORD). Tolerance: 1 rupiah unit."""
    from docx_extract.cord import normalise

    r = normalise(r)  # one-item receipts store menu as a dict, not a list
    out = []
    n = lambda v: parse_number(v, "id")  # noqa: E731
    sub, tot = r.get("sub_total", {}) or {}, r.get("total", {}) or {}
    menu = r.get("menu", []) or []
    prices = [n(m.get("price")) for m in menu]
    item_discounts = sum(abs(n(m.get("discountprice")) or 0) for m in menu)
    subtotal, total = n(sub.get("subtotal_price")), n(tot.get("total_price"))
    tax_service = sum(
        abs(n(sub.get(k)) or 0) for k in ("tax_price", "service_price", "othersvc_price")
    )
    if subtotal is not None and prices and all(p is not None for p in prices):
        items = sum(prices) - item_discounts
        # Receipts print prices either before tax (items = subtotal) or with tax included
        # (items = subtotal + tax); both are correct.
        if not any(_close(items, x, 1) for x in (subtotal, subtotal + tax_service)):
            out.append(
                Violation(
                    "items_sum_to_subtotal",
                    ["menu.price", "sub_total.subtotal_price"],
                    f"items {items:,.0f} vs subtotal {subtotal:,.0f}",
                )
            )
    if subtotal is not None and total is not None:
        extra = sum(
            abs(n(sub.get(k)) or 0) for k in ("tax_price", "service_price", "othersvc_price")
        )
        discount = abs(n(sub.get("discount_price")) or 0)
        if not _close(subtotal - discount + extra, total, 1) and not _close(subtotal, total, 1):
            out.append(
                Violation(
                    "subtotal_to_total",
                    ["sub_total", "total.total_price"],
                    f"{subtotal:,.0f} - {discount:,.0f} + {extra:,.0f} != {total:,.0f}",
                )
            )
    cash, change = n(tot.get("cashprice")), n(tot.get("changeprice"))
    if None not in (cash, change, total) and not _close(cash - total, change, 1):
        out.append(
            Violation(
                "cash_minus_total_is_change",
                ["total.cashprice", "total.changeprice", "total.total_price"],
                f"{cash:,.0f} - {total:,.0f} != {change:,.0f}",
            )
        )
    return out


# --- GST invoices ----------------------------------------------------------------------------


DATE_FORMATS = ["%d/%m/%Y", "%d-%b-%Y", "%d.%m.%Y", "%d/%m/%y", "%d %B %Y", "%Y-%m-%d"]


def parse_date(text: str | None) -> date | None:
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime((text or "").strip(), fmt).date()
        except ValueError:
            continue
    return None


def _state_of(place: str | None) -> str | None:
    m = re.search(r"\((\d{2})\)", place or "")
    if m:
        return m.group(1)
    for code, name in STATES.items():
        if name.lower() in (place or "").lower():
            return code
    return None


def check_invoice(inv: dict, today: date | None = None) -> list[Violation]:
    out = []
    n = lambda v: parse_number(v, "in")  # noqa: E731
    for party in ("seller", "buyer"):
        g = (inv.get(party) or {}).get("gstin", "")
        if not gstin_valid(g or ""):
            out.append(Violation("gstin_checksum", [f"{party}.gstin"], f"{g!r} is not valid"))
    items = inv.get("items") or []
    expected_tax, taxable_sum = 0.0, 0.0
    for i, it in enumerate(items):
        qty, rate, taxable = n(it.get("qty")), n(it.get("rate")), n(it.get("taxable_value"))
        pct = n(it.get("gst_rate"))
        if None not in (qty, rate, taxable) and not _close(qty * rate, taxable, 0.05):
            out.append(
                Violation(
                    "qty_times_rate",
                    [f"items.{i}.qty", f"items.{i}.rate", f"items.{i}.taxable_value"],
                    f"line {i + 1}: {qty} x {rate} != {taxable}",
                )
            )
        taxable_sum += taxable or 0
        expected_tax += (taxable or 0) * (pct or 0) / 100
    taxable_total = n(inv.get("taxable_total"))
    if taxable_total is not None and items and not _close(taxable_sum, taxable_total, 0.05):
        out.append(
            Violation(
                "lines_sum_to_taxable_total",
                ["items", "taxable_total"],
                f"{taxable_sum:,.2f} vs {taxable_total:,.2f}",
            )
        )
    cgst, sgst, igst = (n(inv.get(k)) or 0.0 for k in ("cgst", "sgst", "igst"))
    seller_state = ((inv.get("seller") or {}).get("gstin") or "")[:2]
    pos = _state_of(inv.get("place_of_supply"))
    if seller_state and pos:
        if seller_state == pos and (igst or not _close(cgst, sgst, 0.01)):
            out.append(
                Violation(
                    "intra_state_needs_cgst_sgst",
                    ["cgst", "sgst", "igst"],
                    "same state: expect CGST = SGST and no IGST",
                )
            )
        if seller_state != pos and (cgst or sgst or not igst):
            out.append(
                Violation(
                    "inter_state_needs_igst",
                    ["cgst", "sgst", "igst"],
                    "different states: expect IGST only",
                )
            )
    if items and not _close(cgst + sgst + igst, expected_tax, 1.0):
        out.append(
            Violation(
                "tax_amount",
                ["cgst", "sgst", "igst"],
                f"tax {cgst + sgst + igst:,.2f} vs expected {expected_tax:,.2f}",
            )
        )
    grand, round_off = n(inv.get("grand_total")), n(inv.get("round_off")) or 0.0
    if grand is not None and taxable_total is not None:
        if abs(round_off) > 1 or not _close(
            taxable_total + cgst + sgst + igst + round_off, grand, 0.05
        ):
            out.append(
                Violation(
                    "grand_total",
                    ["grand_total", "round_off"],
                    f"{taxable_total:,.2f} + tax + {round_off} != {grand:,.2f}",
                )
            )
    d = parse_date(inv.get("invoice_date"))
    if d is None or d > (today or date.today()):
        out.append(Violation("invoice_date", ["invoice_date"], f"{inv.get('invoice_date')!r}"))
    return out


def three_way_match(
    inv: dict, po: dict, grn: dict, rate_tolerance: float = 0.005
) -> list[Violation]:
    """Invoice vs purchase order vs goods received: right PO, not more than received, not
    above the agreed price."""
    out = []
    n = lambda v: parse_number(v, "in")  # noqa: E731
    if (inv.get("po_number") or "").strip() != po["po_number"]:
        out.append(Violation("po_number", ["po_number"], f"{inv.get('po_number')!r} vs PO"))
    po_rate = {}  # highest agreed rate per product (a product can appear on several lines)
    for ln in po["lines"]:
        key = (ln["hsn"], ln["description"])
        po_rate[key] = max(po_rate.get(key, 0.0), ln["rate"])
    received = {}
    for ln in grn["lines"]:
        key = (ln["hsn"], ln["description"])
        received[key] = received.get(key, 0) + ln["received_qty"]
    billed = {}
    for i, it in enumerate(inv.get("items") or []):
        key = (it.get("hsn"), it.get("description"))
        billed[key] = billed.get(key, 0) + (n(it.get("qty")) or 0)
        agreed = po_rate.get(key)
        rate = n(it.get("rate"))
        if agreed and rate is not None and rate > agreed * (1 + rate_tolerance) + 0.01:
            out.append(
                Violation(
                    "price_above_po", [f"items.{i}.rate"], f"line {i + 1}: {rate} > PO {agreed}"
                )
            )
    for key, qty in billed.items():
        if qty > received.get(key, 0):
            out.append(
                Violation(
                    "billed_more_than_received",
                    ["items"],
                    f"{key[1]}: billed {qty:g}, received {received.get(key, 0):g}",
                )
            )
    return out
