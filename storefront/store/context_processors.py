from .catalog import load_catalog
from .cart import summary


def storefront(request):
    catalog=load_catalog()
    return dict(collections=catalog['collections'], currency='USD',
                product_count=len(catalog['products']),
                total_review_count=sum(p['review_count'] for p in catalog['products']),
                catalog_price_note='Approximate demonstration prices in USD.', **summary(request))
