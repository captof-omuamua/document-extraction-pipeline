from datetime import date

from docx_extract.rules import check_invoice, check_receipt, parse_number, three_way_match


def test_numbers_in_both_locales():
    assert parse_number("60.000", "id") == 60000
    assert parse_number("Rp 11,000", "id") == 11000
    assert parse_number("1,23,456.50", "in") == 123456.5
    assert parse_number("₹ 5,561.00", "in") == 5561
    assert parse_number("-60.000", "id") == -60000
    assert parse_number("@", "id") is None


def test_receipt_arithmetic():
    ok = {
        "menu": [{"price": "11,000"}, {"price": "4,000"}],
        "sub_total": {"subtotal_price": "15,000"},
        "total": {"total_price": "15,000", "cashprice": "20,000", "changeprice": "5,000"},
    }
    assert check_receipt(ok) == []
    bad = {**ok, "total": {"total_price": "15,000", "cashprice": "20,000", "changeprice": "4,000"}}
    assert [v.rule for v in check_receipt(bad)] == ["cash_minus_total_is_change"]


INVOICE = {
    "invoice_date": "17/08/2026",
    "po_number": "PO/2026/1",
    "seller": {"gstin": "27AAPFU0939F1ZV"},
    "buyer": {"gstin": "27AAPFU0939F1ZV"},
    "place_of_supply": "Maharashtra (27)",
    "items": [
        {
            "description": "Tea",
            "hsn": "0902",
            "qty": "10",
            "rate": "100.00",
            "gst_rate": "5%",
            "taxable_value": "1,000.00",
        }
    ],
    "taxable_total": "1,000.00",
    "cgst": "25.00",
    "sgst": "25.00",
    "round_off": "0.00",
    "grand_total": "1,050.00",
}


def test_clean_invoice_passes_and_igst_within_a_state_fails():
    assert check_invoice(INVOICE, today=date(2026, 10, 30)) == []
    wrong = {**INVOICE, "cgst": None, "sgst": None, "igst": "50.00"}
    assert "intra_state_needs_cgst_sgst" in [
        v.rule for v in check_invoice(wrong, date(2026, 10, 30))
    ]


def test_three_way_match_catches_short_delivery_and_price():
    po = {
        "po_number": "PO/2026/1",
        "lines": [{"hsn": "0902", "description": "Tea", "qty": 10, "rate": 90.0}],
    }
    grn = {
        "po_number": "PO/2026/1",
        "lines": [{"hsn": "0902", "description": "Tea", "received_qty": 8}],
    }
    rules = [v.rule for v in three_way_match(INVOICE, po, grn)]
    assert rules == ["price_above_po", "billed_more_than_received"]
