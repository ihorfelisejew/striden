import io,json,unittest
from unittest.mock import patch
from scripts import analyze_website_reviews as worker

class Stream(io.StringIO):
    def reconfigure(self,**kwargs):pass

class WorkerSemanticTests(unittest.TestCase):
    def test_results_are_emitted_only_after_model_close_and_registry_commit(self):
        events=[]
        class Model:
            manifest={'adapter_files':{'adapter_model.safetensors':'test'}}
            def __enter__(self):events.append('model open');return self
            def __exit__(self,*args):events.append('model close')
            def analyze(self,text,**kwargs):
                return dict(id=kwargs['review_id'],product_id=kwargs['product_id'],source_text=text,status='done',mentions=[],raw='[]')
        source=Stream(json.dumps([dict(id='test',product_id='p',text='A review',product_title='Ball',product_type='sport')]))
        output=Stream()
        def commit(results):
            self.assertEqual(events[-1],'model close')
            self.assertEqual(output.getvalue(),'')
            events.append('registry committed')
        with patch.object(worker,'Model57',Model),patch.object(worker,'configuration'),patch.object(worker,'update_registry',side_effect=commit),patch.object(worker.sys,'stdin',source),patch.object(worker.sys,'stdout',output):
            worker.main()
        self.assertEqual(events,['model open','model close','registry committed'])
        self.assertEqual(json.loads(output.getvalue().removeprefix('ABSA_RESULT '))['id'],'test')

if __name__=='__main__':unittest.main()
