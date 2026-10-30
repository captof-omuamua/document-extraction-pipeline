"""Document types: a JSON schema plus an instruction. Adding a type = adding an entry here
(it works zero-shot; fine-tuning on examples is optional)."""

from docx_extract import cord


def _obj(props: dict) -> dict:
    return {"type": "object", "properties": props, "additionalProperties": False}


S = {"type": "string"}

GST_SCHEMA = _obj(
    {
        "invoice_number": S,
        "invoice_date": S,
        "po_number": S,
        "seller": _obj({"name": S, "gstin": S}),
        "buyer": _obj({"name": S, "gstin": S}),
        "place_of_supply": S,
        "items": {
            "type": "array",
            "items": _obj(
                {"description": S, "hsn": S, "qty": S, "rate": S, "gst_rate": S, "taxable_value": S}
            ),
        },
        # same key order as the training labels: vLLM's JSON grammar enforces this order, and a
        # fine-tuned model that wants a key the grammar has already passed breaks the JSON
        "taxable_total": S,
        "round_off": S,
        "grand_total": S,
        "cgst": S,
        "sgst": S,
        "igst": S,
    }
)

GST_PROMPT = """Extract this Indian GST tax invoice into JSON.
- invoice_number, invoice_date, po_number (purchase order number)
- seller: name and GSTIN of the supplier; buyer: name and GSTIN of the "Bill To" party
- place_of_supply: as printed, e.g. "Karnataka (29)"
- items: one object per line: description, hsn, qty, rate, gst_rate (e.g. "18%"), taxable_value
- taxable_total, cgst, sgst, igst (only the taxes that are printed), round_off, grand_total
Copy every value exactly as printed, without the currency symbol (keep commas and decimals).
Read every page."""

# The same fields in the order they are printed (taxes before round-off and total). Untrained
# models follow the page and do much better with this order; used for the zero-shot baselines.
_PAGE = ["taxable_total", "cgst", "sgst", "igst", "round_off", "grand_total"]
GST_SCHEMA_PAGE_ORDER = _obj(
    {k: v for k, v in GST_SCHEMA["properties"].items() if k not in _PAGE}
    | {k: GST_SCHEMA["properties"][k] for k in _PAGE}
)

DOC_TYPES = {
    "receipt": (cord.SCHEMA, cord.PROMPT),
    "gst_invoice": (GST_SCHEMA, GST_PROMPT),
}
