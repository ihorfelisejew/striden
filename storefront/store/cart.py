from decimal import Decimal
from .catalog import load_catalog, money

MAX_QUANTITY = 20
FREE_SHIPPING = Decimal('100.00')
SHIPPING_PRICE = Decimal('8.00')


def summary(request):
    products = {p['id']: p for p in load_catalog()['products']}
    source = request.session.get('cart', {})
    cart = source if isinstance(source, dict) else {}
    items = []
    for key, quantity in cart.items():
        if str(key) not in products or type(quantity) is not int or not 1 <= quantity <= MAX_QUANTITY:
            continue
        product = products[str(key)]
        items.append({'product': product, 'quantity': quantity, 'line_total': money(product['price']*quantity)})
    subtotal = sum((i['line_total'] for i in items), Decimal('0.00'))
    shipping = Decimal('0.00') if not items or subtotal >= FREE_SHIPPING else SHIPPING_PRICE
    return dict(cart_items=items, cart_count=sum(i['quantity'] for i in items),
                cart_total=subtotal, shipping=shipping, order_total=subtotal+shipping,
                free_shipping_remaining=max(Decimal('0.00'), FREE_SHIPPING-subtotal),
                free_shipping_progress=min(100, int(subtotal/FREE_SHIPPING*100)))
