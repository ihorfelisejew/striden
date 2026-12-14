"""Leakage, supervision masking and real optimizer-resume integration checks."""
import json
import tempfile
import unittest
from pathlib import Path

from absa.fewshot_training import encode_training, row_examples, DEFAULTS, resume_state
from absa.io import digest, save_json


class FewShotTrainingTests(unittest.TestCase):
    def test_target_and_related_products_are_not_demonstrations(self):
        target = dict(id='target', product_id='product', family_id='family', text='Good grip')
        bank = [target, dict(target, id='another-review'),
                dict(target, id='family-review', product_id='sibling')]
        bank += [dict(id=str(i), product_id='p'+str(i), family_id='f'+str(i), text='Text '+str(i)) for i in range(3)]
        selected = row_examples(target, bank, 3)
        self.assertEqual([r['id'] for r in selected], ['0', '1', '2'])

    def test_only_target_response_tokens_are_supervised(self):
        class Tokenizer:
            eos_token = '<end>'
            def apply_chat_template(self, messages, **kwargs):
                self.messages = messages
                return 'PROMPT'
            def __call__(self, text, **kwargs):
                return {'input_ids': [1, 2, 3] if text == 'PROMPT' else [4, 5]}
        def row(i):
            return dict(id=str(i), product_id='p'+str(i), family_id='f'+str(i),
                        text='Good '+str(i), product_title='Grip', product_type='sport', mentions=[])
        tokenizer = Tokenizer()
        encoded, audit = encode_training([row(0)], tokenizer, [row(i) for i in range(1, 4)], DEFAULTS)
        self.assertEqual(encoded[0]['labels'], [-100, -100, -100, 4, 5])
        self.assertEqual(encoded[0]['input_ids'], [1, 2, 3, 4, 5])
        self.assertEqual(audit[0]['demonstration_ids'], ['1', '2', '3'])
        self.assertEqual(tokenizer.messages[-1]['role'], 'user')

    def test_incomplete_checkpoint_is_ignored_and_committed_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            checkpoint = run / 'checkpoints/checkpoint-10'
            checkpoint.mkdir(parents=True)
            for name in ['adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt',
                         'scheduler.pt', 'trainer_state.json', 'rng_state.pth']:
                (checkpoint/name).write_bytes(b'checkpoint test bytes')
            save_json(checkpoint/'commit.json', dict(signature='verified', history=[],
                files={p.name: digest(p) for p in checkpoint.iterdir()}))
            (run/'checkpoints/checkpoint-20').mkdir()  # interrupted before commit
            restored, history = resume_state(run, dict(signature='verified'))
            self.assertEqual(restored, checkpoint)
            (checkpoint/'optimizer.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Checkpoint file changed'):
                resume_state(run, dict(signature='verified'))

    def test_actual_trainer_restores_optimizer_and_finishes_remaining_update(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM, TrainingArguments, TrainerCallback
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        from absa.train57 import trainer_class, collator
        torch.set_num_threads(2)
        def model():
            torch.manual_seed(72)
            return get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=23, hidden_size=16,
                intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=8)),
                LoraConfig(task_type='CAUSAL_LM', r=2, lora_alpha=4, target_modules='all-linear'))
        def make_trainer(path, callbacks=None):
            trainer = trainer_class(torch.float32)(model=model(), args=TrainingArguments(
                output_dir=str(path), use_cpu=True, max_steps=2, per_device_train_batch_size=1,
                gradient_accumulation_steps=2, learning_rate=.01, save_strategy='steps',
                save_steps=1, report_to='none', disable_tqdm=True, seed=72),
                train_dataset=[dict(input_ids=[1,2,3,4,5], labels=[-100,-100,3,4,5])]*4,
                data_collator=collator(0), callbacks=callbacks)
            trainer.model_accepts_loss_kwargs=True
            return trainer
        class StopAfterFirst(TrainerCallback):
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step==1:
                    control.should_save=True
                    control.should_training_stop=True
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)
            uninterrupted=make_trainer(path/'full')
            uninterrupted.train()
            expected={n:v.detach().clone() for n,v in get_peft_model_state_dict(uninterrupted.model).items()}
            interrupted=make_trainer(path/'resume', [StopAfterFirst()])
            interrupted.train()
            self.assertEqual(interrupted.state.global_step,1)
            resumed=make_trainer(path/'resume')
            resumed.train(resume_from_checkpoint=str(path/'resume/checkpoint-1'))
            self.assertEqual(resumed.state.global_step,2)
            for name,value in get_peft_model_state_dict(resumed.model).items():
                self.assertTrue(torch.equal(value,expected[name]), name)


if __name__=='__main__':
    unittest.main()
