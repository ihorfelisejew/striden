"""CPU checks for experimental data separation and prompt budgets."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from absa import fewshot_experiment as experiment
from absa.common import read_jsonl, normalized
from absa import model57_contract as contract


class FewShotExperimentTests(unittest.TestCase):
    def test_demonstrations_are_train_only_with_no_product_or_text_leakage(self):
        train = read_jsonl(contract.DATA / 'train.jsonl')
        validation = read_jsonl(contract.DATA / 'dev.jsonl')
        # A copied validation text must be rejected even under a new ID/product.
        copied = dict(train[0], id='copied-id', product_id='copied-product',
                      text=validation[0]['text'])
        examples = experiment.choose_examples([copied, *train], validation, 3)
        self.assertEqual(examples, experiment.choose_examples(train, validation, 3))
        self.assertTrue({r['product_id'] for r in examples}.isdisjoint(
            {r['product_id'] for r in validation}))
        self.assertTrue({normalized(r['text']) for r in examples}.isdisjoint(
            {normalized(r['text']) for r in validation}))
        for row in examples:
            contract.parse_output(json.dumps(contract.teacher(row)), row)

    def test_prompt_alternates_demonstrations_before_the_unanswered_review(self):
        train = read_jsonl(contract.DATA / 'train.jsonl')
        validation = read_jsonl(contract.DATA / 'dev.jsonl')
        examples = experiment.choose_examples(train, validation, 3)
        messages = experiment.chat_messages(validation[0], examples)
        self.assertEqual([m['role'] for m in messages],
                         ['system', 'user', 'assistant', 'user', 'assistant',
                          'user', 'assistant', 'user'])
        self.assertEqual(messages[-1]['content'], contract.user_prompt(validation[0]))
        self.assertNotIn('mentions', json.loads(messages[-1]['content']))

    def test_overflow_fails_before_inference_instead_of_dropping_reviews(self):
        class OversizedTokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return 'oversized prompt'
            def __call__(self, *args, **kwargs):
                return {'input_ids': list(range(4000))}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            config = dict(protected_sha256={}, shots=[0, 1], examples=[],
                          max_new_tokens=768, max_sequence_length=3072)
            (path / 'configuration.json').write_text(json.dumps(config), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'no review has been truncated or excluded'):
                experiment.preflight(path, OversizedTokenizer())
            report = json.loads((path / 'preflight.json').read_text())
            self.assertEqual(len(report['overflow']), 120)
            self.assertFalse(report['passed'])


if __name__ == '__main__':
    unittest.main()
