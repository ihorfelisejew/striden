"""CPU regression checks for retained model57 and its original frozen evidence."""
import json
import unittest
from absa.model57 import Model57,verify_model,evaluate_saved


class Model57Tests(unittest.TestCase):
    def test_adapter_hashes_base_files_and_frozen_metrics(self):
        manifest=verify_model()
        self.assertEqual(manifest['adapter_files']['adapter_model.safetensors'],
                         'ff63ad2663b71fec262d85e1985e37991a887aae415a193f2e12d124f9f603c3')
        result=evaluate_saved()
        self.assertEqual(result['statuses'],{'done':60})
        self.assertAlmostEqual(result['stable']['joint_evidence']['f1'],.6540880503144654)
        self.assertAlmostEqual(result['fine']['joint_evidence']['f1'],.4875)

    def test_source_evidence_and_invalid_rewrite_use_original57_parser(self):
        values=[dict(dimension='comfort',property_name='grip comfort',evidence_quote='not comfortable',
                     occurrence=0,target='current',sentiment='negative')]
        with Model57(extractor=lambda row:json.dumps(values)) as model:
            result=model.analyze('The grip is not comfortable.',product_title='Training grip')
            self.assertEqual(result['status'],'done')
            mention=result['mentions'][0]
            self.assertEqual(result['source_text'][mention['start']:mention['end']],'not comfortable')
            values[0]['evidence_quote']='uncomfortable'
            self.assertEqual(model.analyze('The grip is not comfortable.')['status'],'failed')

    def test_empty_output_and_invalid_input_without_gpu(self):
        with Model57(extractor=lambda row:'[]') as model:
            self.assertEqual(model.analyze('No opinion stated.')['mentions'],[])
            with self.assertRaises(ValueError):model.analyze('')


if __name__=='__main__':unittest.main()
