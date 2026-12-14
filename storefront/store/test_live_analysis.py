"""Queue commit hooks, strict source validation and live result aggregation."""
import io
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch,Mock
from urllib.parse import parse_qs,urlsplit
from django.test import TestCase,override_settings
from django.urls import reverse
from .models import Review
from .catalog import load_catalog
from .aspect_aggregation import fingerprint
from .review_analysis import request_row,validate_result,process_batch,lock_worker


@override_settings(ABSA_WORKER_AUTOSTART=False)
class LiveAnalysisTests(TestCase):
    def setUp(self):
        self.product=next(p for p in load_catalog()['products'] if p['slug']=='adidas-capitano-football')
        self.url=reverse('store:product',args=[self.product['slug']])
        self.review=Review.objects.create(product_id=self.product['id'],author_name='Alex',rating=3,
                                         text='The ball loses air overnight.')

    def result(self):
        root=Path(__file__).resolve().parents[2]
        if str(root) not in sys.path:sys.path.insert(0,str(root))
        from absa.model57_contract import parse_output
        row=request_row(self.review,self.product)
        raw=json.dumps([dict(dimension='liquid_containment',property_name='air retention',
            evidence_quote='loses air overnight',occurrence=0,target='current',sentiment='negative')])
        manifest=json.loads((Path(__file__).resolve().parents[2]/'models/model57/manifest.json').read_text())
        return dict(id=row['id'],product_id=row['product_id'],source_text=row['text'],raw=raw,
                    mentions=parse_output(raw,row),status='done',source_sha256=fingerprint(row),
                    model_sha256=manifest['adapter_files']['adapter_model.safetensors'])

    def test_model_result_merges_into_prior_aspects_and_polling_stops(self):
        self.review.analysis_result=self.result();self.review.analysis_status='done';self.review.save()
        response=self.client.get(reverse('store:analysis_status',args=[self.product['slug']]))
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.json()['pending'],0)
        self.assertIn('Analyzed',response.json()['reviews'][0]['label'])
        product_page=self.client.get(self.url)
        result=product_page.context['absa_insights']
        self.assertEqual(result['coverage'],dict(total=21,processed=21,analyzed=21,failed=0))
        air=next(t for t in result['summary']['topics'] if t['name']=='air retention')
        self.assertEqual(air['review_count'],6)
        self.assertEqual(air['score'],2.3)
        self.assertEqual(air['tone_counts']['negative'],4)

    def test_source_tampering_is_rejected(self):
        result=self.result();row=request_row(self.review,self.product)
        validate_result(row,result)
        result['mentions'][0]['evidence_quote']='invented'
        with self.assertRaises(ValueError):validate_result(row,result)
        result=self.result();result['source_sha256']='wrong'
        with self.assertRaises(ValueError):validate_result(row,result)

    def test_worker_handles_streamed_model_result_without_loading_ml_in_web(self):
        result=self.result()
        process=Mock(stdin=io.StringIO(),stdout=io.StringIO('ABSA_RESULT '+json.dumps(result)+'\n'))
        process.poll.return_value=0
        with TemporaryDirectory() as directory,patch('store.review_analysis.RUNTIME',Path(directory)),patch('store.review_analysis.subprocess.Popen',return_value=process):
            process_batch([self.review],{self.product['id']:self.product})
        self.review.refresh_from_db()
        self.assertEqual(self.review.analysis_status,'done')
        self.assertEqual(self.review.analysis_result['source_sha256'],result['source_sha256'])

    def test_single_worker_lock_and_interrupted_subprocess_failure(self):
        with TemporaryDirectory() as directory,patch('store.review_analysis.RUNTIME',Path(directory)):
            first=lock_worker()
            self.assertIsNotNone(first)
            try:self.assertIsNone(lock_worker())
            finally:first.close()
            with patch('store.review_analysis.subprocess.Popen',side_effect=OSError('unavailable')):
                process_batch([self.review],{self.product['id']:self.product})
        self.review.refresh_from_db()
        self.assertEqual(self.review.analysis_status,'failed')
        self.assertIn('unavailable',self.review.analysis_error)

    def test_post_schedules_only_after_commit_and_failed_job_can_be_retried(self):
        with self.captureOnCommitCallbacks(execute=False) as callbacks:
            response=self.client.post(self.url,dict(author_name='Sam',rating=4,text='The stitching holds up well.'))
        self.assertEqual(response.status_code,302)
        self.assertEqual(len(callbacks),1)
        self.review.analysis_status='failed';self.review.save()
        retry=reverse('store:retry_review_analysis',args=[self.product['slug'],self.review.pk])
        self.assertEqual(self.client.get(retry).status_code,405)
        self.assertEqual(self.client.post(retry).status_code,302)
        self.review.refresh_from_db()
        self.assertEqual(self.review.analysis_status,'queued')
