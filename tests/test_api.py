from fastapi.testclient import TestClient

from docx_extract.api import app, unflatten


def test_unflatten_rebuilds_nested_lists():
    flat = {
        "items.0.qty": "3",
        "items.0.rate": "10.00",
        "items.1.qty": "1",
        "seller.gstin": "X",
        "grand_total": "40.00",
    }
    assert unflatten(flat) == {
        "items": [{"qty": "3", "rate": "10.00"}, {"qty": "1"}],
        "seller": {"gstin": "X"},
        "grand_total": "40.00",
    }


def test_routes_that_change_data_need_the_key():
    c = TestClient(app)
    assert c.post("/documents/by-path", json={"path": "x"}).status_code == 401
    assert c.post("/review/x/approve", json={"final": {}}).status_code == 401
    assert c.get("/health").status_code == 200
