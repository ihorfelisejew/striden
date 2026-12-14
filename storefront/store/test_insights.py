"""Website rejects stale or unsupported excerpts and renders actual analysis."""
import hashlib,json
from pathlib import Path
from tempfile import TemporaryDirectory
from django.test import TestCase,override_settings
from .catalog import load_catalog
from .insights import product_insights,fingerprint


class InsightsTests(TestCase):
    def test_valid_source_evidence_is_rendered_and_changed_catalog_is_hidden(self):
        from django.conf import settings
        raw=json.loads(Path(settings.CATALOG_PATH).read_text(encoding='utf-8'))
        product=raw['products'][0];review=product['reviews'][0];quote=review['text'][:20]
        data=dict(schema_version=1,model='57',identity=dict(catalog_sha256=hashlib.sha256(Path(settings.CATALOG_PATH).read_bytes()).hexdigest()),
            products={product['id']:dict(source_sha256=fingerprint(product),status='partial',
                coverage=dict(total=len(product['reviews']),processed=1,analyzed=1,failed=0),topics=[dict(name='grip',review_count=1,
                sentiments=dict(positive=1,negative=0,neutral=0),evidence=[dict(review_id=review['id'],quote=quote,start=0,end=20,sentiment='positive')])])})
        with TemporaryDirectory() as directory:
            path=Path(directory)/'analysis.json';path.write_text(json.dumps(data),encoding='utf-8')
            with override_settings(ABSA_RESULTS_PATH=path):
                self.assertIsNotNone(product_insights(product))
                response=self.client.get('/products/'+product['slug']+'/')
                self.assertContains(response,'AI analysis of 1 /')
                self.assertContains(response,'Partial coverage')
                self.assertContains(response,'OVERALL PRODUCT RATING')
                rated=[r['rating'] for r in product['reviews'] if type(r.get('rating')) in (int,float) and 1<=r['rating']<=5]
                average=f'{sum(rated)/len(rated):.1f}'
                self.assertContains(response,'<div class="overall-score">'+average+'<span>/ 5</span>')
                self.assertNotContains(response,'Aspect-derived score')
                self.assertNotContains(response,'Aspect-based product score')
                self.assertContains(response,'aspect-score')
                self.assertContains(response,'(1 review)')
                self.assertNotContains(response,'class="aspect-score-track"')
                self.assertContains(response,'class="aspect-rating-value"')
                self.assertContains(response,'class="review-header-rating"')
                self.assertContains(response,'1 / 2 reviews processed')
                self.assertContains(response,'?page=1&amp;source_review=')
                data['products'][product['id']]['topics'][0]['evidence'][0]['quote']='invented'
                path.write_text(json.dumps(data),encoding='utf-8')
                self.assertIsNone(product_insights(product))
                data['identity']['catalog_sha256']='stale'
                path.write_text(json.dumps(data),encoding='utf-8')
                self.assertIsNone(product_insights(product))

    def test_missing_export_is_optional(self):
        with override_settings(ABSA_RESULTS_PATH='/nonexistent/striden/analysis.json'):
            self.assertIsNone(product_insights(load_catalog()['products'][0]))

    def test_source_link_opens_long_review_on_its_page(self):
        product=next(p for p in load_catalog()['products'] if any(len(r['text'])>350 for r in p['reviews']))
        index,review=next((i,r) for i,r in enumerate(product['reviews']) if len(r['text'])>350)
        response=self.client.get('/products/'+product['slug']+'/',dict(page=index//10+1,source_review=review['id']))
        self.assertContains(response,'class="review-text" open')
        self.assertContains(response,'id="review-'+review['id']+'"')
