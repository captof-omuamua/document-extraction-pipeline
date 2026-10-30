import json
import math

from docx_extract.extract import field_confidence, leaf_spans, parse


def test_leaf_spans_cover_nested_lists_and_numbers():
    text = '{"menu": [{"nm": "TEA", "price": "8,000"}, {"nm": "A\\"B"}], "n": 3}'
    spans = {p: text[a:b] for p, a, b in leaf_spans(text)}
    assert spans == {"menu.0.nm": "TEA", "menu.0.price": "8,000", "menu.1.nm": 'A\\"B', "n": "3"}


def test_field_confidence_uses_only_each_values_tokens():
    tokens = [('{"total": "', 0.0), ("60", math.log(0.5)), (".000", math.log(0.8)), ('"}', -3.0)]
    text = "".join(t for t, _ in tokens)
    assert field_confidence(text, tokens) == {"total": 0.4}


def test_parse_reports_truncation_and_bad_json():
    reply = {"choices": [{"message": {"content": '{"a": "x"'}, "finish_reason": "length"}]}
    e = parse(reply, 1.0)
    assert e.data is None and e.truncated
    ok = {
        "choices": [
            {
                "message": {"content": json.dumps({"a": "x"})},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ]
    }
    assert parse(ok, 1.0).data == {"a": "x"}


def test_clean_drops_empty_fields():
    from docx_extract.extract import clean

    raw = {"menu": [{"nm": "TEA", "discountprice": "", "sub": []}], "void_menu": [], "total": {}}
    assert clean(raw) == {"menu": [{"nm": "TEA"}]}
