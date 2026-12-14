"""Read-only verification of every actual product page and semantic profile."""
from pathlib import Path
from decimal import Decimal,ROUND_HALF_UP
import json,os,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'storefront'))
os.environ.setdefault('DJANGO_SETTINGS_MODULE','config.settings')
import django
django.setup()
from django.conf import settings
settings.ABSA_WORKER_AUTOSTART=False
from django.test import Client
from store.catalog import load_catalog
from store.insights import product_insights
from store.views import _review_context

client=Client();results=[]
for product in load_catalog()['products']:
    context=_review_context(product);profile=context['absa_insights']
    if profile is None or not profile.get('semantic_grouping',{}).get('applied'):
        raise AssertionError('Semantic result missing: '+product['id'])
    if profile['semantic_grouping']['pending_names']:raise AssertionError('Names missing from registry')
    response=client.get('/products/'+product['slug']+'/')
    if response.status_code!=200:raise AssertionError('Page failed')
    if len(profile['topics'])>5:raise AssertionError('Too many displayed aspects')
    texts={r['id']:r['text']for r in product['reviews']}
    for topic in profile['topics']:
        if topic['review_count']!=len(topic['review_votes']):raise AssertionError('Vote count mismatch')
        for evidence in topic['evidence']:
            if texts[evidence['review_id']][evidence['start']:evidence['end']]!=evidence['quote']:
                raise AssertionError('Evidence mismatch')
    results.append(dict(slug=product['slug'],http_status=response.status_code,aspects=len(profile['all_topics']),
                        displayed=len(profile['topics']),rating=str(product.get('rating')),
                        coverage=profile['coverage'],pending_semantic_names=0))
report=dict(products=len(results),all_pages_ok=True,neural_libraries_loaded=any(n in sys.modules for n in ['torch','transformers']),results=results)
assert not report['neural_libraries_loaded']
(ROOT/'outputs/semantic_validation/site_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in report.items()if k!='results'},indent=2))
