from docx_extract.routing import choose_cutoff, decide, field_correctness, leaves


def test_leaves_and_donut_style_matching():
    gold = {"menu": [{"nm": "TEA", "price": "8,000"}, {"nm": "TEA", "price": "8,000"}]}
    pred = {"menu": [{"nm": "TEA", "price": "8,000"}, {"nm": "TEA", "price": "9,000"}]}
    assert leaves(pred)[0] == ("menu.0.nm", "TEA")
    assert field_correctness(pred, gold) == [
        ("menu.0.nm", True),
        ("menu.0.price", True),
        ("menu.1.nm", True),
        ("menu.1.price", False),
    ]


def test_cutoff_is_lowest_value_meeting_the_target():
    fields = [(0.99, True)] * 98 + [(0.99, False)] * 2 + [(0.5, False)] * 10
    assert choose_cutoff(fields, 0.98) == 0.99
    assert choose_cutoff([(0.3, False)], 0.98) == 1.01  # nothing qualifies


def test_straight_through_needs_confident_fields_and_passing_rules():
    pred = {"total": {"total_price": "8,000", "cashprice": "10,000", "changeprice": "2,000"}}
    conf = {"total.total_price": 0.99, "total.cashprice": 0.99, "total.changeprice": 0.99}
    assert decide("receipt", pred, conf, 0.9).straight_through
    unsure = decide("receipt", pred, {**conf, "total.changeprice": 0.5}, 0.9)
    assert not unsure.straight_through and unsure.flagged_fields() == ["total.changeprice"]
    wrong = {"total": {**pred["total"], "changeprice": "1,000"}}
    d = decide("receipt", wrong, conf, 0.9)
    assert not d.straight_through and d.violations[0].rule == "cash_minus_total_is_change"
