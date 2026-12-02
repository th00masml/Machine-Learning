import pytest

from orders import describe, order_total
from pricing import calc


def test_calc_applies_vat():
    assert calc(100, 2) == 246.0


def test_calc_rejects_negative_qty():
    with pytest.raises(ValueError):
        calc(100, -1)


def test_order_total_sums_lines():
    order = {"id": 7, "lines": [{"price": 100, "qty": 1}, {"price": 50, "qty": 2}]}
    assert order_total(order) == 246.0


def test_describe():
    order = {"id": 7, "lines": [{"price": 100, "qty": 1}]}
    assert describe(order) == "Order 7: 123.00 PLN"
