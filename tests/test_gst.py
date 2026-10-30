import random

from docx_extract.gst import gstin_checksum, gstin_valid, inr, make_gstin, words_inr


def test_gstin_checksum_matches_a_published_example():
    # Example GSTIN used in the GST portal's own documentation and widely cited
    assert gstin_valid("27AAPFU0939F1ZV")
    assert gstin_checksum("27AAPFU0939F1Z") == "V"
    assert not gstin_valid("27AAPFU0939F1ZW")


def test_generated_gstins_are_valid_and_carry_the_state_code():
    rng = random.Random(0)
    for _ in range(200):
        g = make_gstin(rng, "29")
        assert gstin_valid(g) and g.startswith("29")


def test_indian_digit_grouping():
    assert inr(123456.5) == "1,23,456.50"
    assert inr(12345678) == "1,23,45,678.00"
    assert inr(999) == "999.00"
    assert inr(-1234.5) == "-1,234.50"


def test_amount_in_words_uses_lakh_and_crore():
    assert words_inr(1234567) == (
        "Rupees Twelve Lakh Thirty Four Thousand Five Hundred Sixty Seven Only"
    )
    assert words_inr(10000000) == "Rupees One Crore Only"


def test_label_keys_follow_the_schema_order():
    # vLLM's JSON grammar enforces the schema's key order; labels must use the same order
    Faker = __import__("pytest").importorskip("faker").Faker
    from docx_extract.doctypes import GST_SCHEMA
    from docx_extract.gst import make_invoice, printed

    order = list(GST_SCHEMA["properties"])
    rng = random.Random(1)
    for template in (1, 2, 3, 4, 5, 6):
        keys = list(printed(make_invoice(rng, Faker("en_IN")), template))
        assert keys == [k for k in order if k in keys]
