"""The web layer merges only source-bound semantic memberships, without ML."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

from django.conf import settings
from django.test import TestCase,override_settings
from .insights import product_insights,fingerprint


@override_settings(ABSA_WORKER_AUTOSTART=False)
class SemanticInsightsTests(TestCase):
    def test_semantic_aliases_merge_votes_and_keep_overall_rating_independent(self):
        catalog=json.loads(Path(settings.CATALOG_PATH).read_text(encoding='utf-8'))
        product=next(p for p in catalog['products']if len(p['reviews'])>=2)
        topics=[]
        for name,review,tone in zip(['air retention','holding air'],product['reviews'],['positive','negative']):
            quote=review['text'][:20]
            topics.append(dict(name=name,dimension='liquid_containment',dimensions=['liquid_containment'],
                review_votes={review['id']:[tone]},review_count=1,
                sentiments={v:int(v==tone)for v in ['positive','negative','neutral']},
                evidence=[dict(review_id=review['id'],quote=quote,start=0,end=len(quote),sentiment=tone)]))
        profile=dict(product_id=product['id'],source_sha256=fingerprint(product),status='partial',
            coverage=dict(total=len(product['reviews']),processed=2,analyzed=2,failed=0),
            review_votes={},all_topics=topics,topics=topics)
        payload=dict(schema_version=2,model='57',identity=dict(model_sha256='test-model',
            catalog_sha256=hashlib.sha256(Path(settings.CATALOG_PATH).read_bytes()).hexdigest()),products={product['id']:profile})
        registry=dict(schema_version=1,identity=dict(model_sha256='test-model'),products={product['id']:dict(groups=[
            dict(id='sg-air',name='air retention',members=['air retention','holding air'],dimensions=['liquid_containment'])])})
        before='torch' in sys.modules
        with TemporaryDirectory()as directory:
            path=Path(directory)/'raw.json';semantic=Path(directory)/'semantic.json'
            path.write_text(json.dumps(payload),encoding='utf-8');semantic.write_text(json.dumps(registry),encoding='utf-8')
            with override_settings(ABSA_RESULTS_PATH=path,ABSA_SEMANTIC_PATH=semantic):
                result=product_insights(product)
                self.assertIsNotNone(result)
                self.assertEqual(len(result['all_topics']),1)
                self.assertEqual(result['topics'][0]['review_count'],2)
                self.assertEqual(result['summary']['topics'][0]['score'],3.)
                self.assertEqual(result['coverage'],profile['coverage'])
                self.assertEqual(result['semantic_grouping']['pending_names'],[])
                registry['identity']['model_sha256']='other-model'
                semantic.write_text(json.dumps(registry),encoding='utf-8')
                self.assertEqual(len(product_insights(product)['all_topics']),2)
        self.assertEqual('torch' in sys.modules,before)
