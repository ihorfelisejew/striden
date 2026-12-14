"""Read-only, mtime-cached catalogue. No inference or training dependencies."""
from copy import deepcopy
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from functools import lru_cache
import json
from pathlib import Path
from django.conf import settings


def money(value):
    try:
        result = Decimal(str(value)).quantize(Decimal('.01'), rounding=ROUND_HALF_UP)
        if not result.is_finite() or result < 0:
            raise ValueError('Invalid catalogue price')
        return result
    except (InvalidOperation, TypeError):
        raise ValueError('Invalid catalogue price') from None


def update_review_stats(product):
    """Customer stars only, including any locally submitted website reviews."""
    ratings=[Decimal(str(r['rating'])) for r in product['reviews']
             if type(r.get('rating')) in (int,float) and 1<=r['rating']<=5]
    product['review_count']=len(product['reviews'])
    product['rating_count']=len(ratings)
    product['rating']=float((sum(ratings)/len(ratings)).quantize(Decimal('.1'),rounding=ROUND_HALF_UP)) if ratings else None
    product['rating_display']=f"{product['rating']:.1f}" if ratings else ''
    product['rating_percent']=round(product['rating']*20) if ratings else 0
    return product


@lru_cache(maxsize=4)
def _read(path, modified, size):
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    collections = raw.get('collections', [])
    by_collection = {c['slug']: c for c in collections}
    products = []
    for original in raw.get('products', []):
        product = deepcopy(original)
        product['id'] = str(product['id'])
        product['price'] = money(product['price'])
        compare = product.get('compare_at')
        product['compare_at'] = money(compare) if compare not in (None, '') else None
        if product['compare_at'] is not None and product['compare_at'] <= product['price']:
            product['compare_at'] = None
        product.setdefault('images', [product.get('image', '')])
        product.setdefault('details', [])
        product.setdefault('badge', '')
        product.setdefault('reviews', [])
        product['review_count'] = len(product['reviews'])
        product['collection_name'] = by_collection.get(product.get('collection'), {}).get('name', 'Sport essentials')
        update_review_stats(product)
        products.append(product)
    for collection in collections:
        collection['product_count'] = sum(p.get('collection') == collection['slug'] for p in products)
    return {'collections': collections, 'products': products}


def load_catalog():
    path = Path(settings.CATALOG_PATH)
    if not path.exists():
        return {'collections': [], 'products': []}
    stat = path.stat()
    # Copy mutable DTOs so view sorting/filtering never alters the cache.
    return deepcopy(_read(str(path), stat.st_mtime_ns, stat.st_size))


def find_product(value):
    key = str(value or '')
    return next((p for p in load_catalog()['products'] if p['id'] == key or p['slug'] == key), None)
