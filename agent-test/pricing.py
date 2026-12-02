def calc(price, qty, vat=0.23):
    """Return the gross total for qty items at a net unit price."""
    if qty < 0:
        raise ValueError("qty must not be negative")
    return round(price * qty * (1 + vat), 2)
