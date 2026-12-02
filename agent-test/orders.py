from pricing import calc


def order_total(order):
    """Sum the gross totals of all lines in an order."""
    return round(sum(calc(line["price"], line["qty"]) for line in order["lines"]), 2)


def describe(order):
    return f"Order {order['id']}: {order_total(order):.2f} PLN"
