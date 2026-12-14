"""Meaningful CPU checks for dataset encoding and actual optimizer integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from absa.dataset_pipeline import validate_dataset,encode_rows


class DatasetTests(unittest.TestCase):
    def test_original_corpus_validates_without_loading_weights(self):
        result=validate_dataset()
        self.assertEqual(result['counts'],dict(train=977,dev=60))
        self.assertFalse(result['test_read'])

    def test_prompt_tokens_are_masked_and_answer_tokens_are_supervised(self):
        class Tokenizer:
            eos_token='EOS'
            def apply_chat_template(self,*args,**kwargs):return [1,2,3]
            def __call__(self,text,**kwargs):return dict(input_ids=[4,5])
        row=dict(id='r',product_id='p',product_title='Grip',product_type='sport',text='No opinion',mentions=[])
        encoded=encode_rows([row],Tokenizer())[0]
        self.assertEqual(encoded['input_ids'],[1,2,3,4,5])
        self.assertEqual(encoded['labels'],[-100,-100,-100,4,5])


class TrainerTests(unittest.TestCase):
    def test_actual_response_trainer_performs_two_accumulated_updates(self):
        import torch
        from transformers import Qwen3Config,Qwen3ForCausalLM,TrainingArguments
        from peft import LoraConfig,get_peft_model
        from absa.train57 import trainer_class,collator
        torch.manual_seed(72);torch.set_num_threads(2)
        model=get_peft_model(Qwen3ForCausalLM(Qwen3Config(vocab_size=23,hidden_size=16,
            intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8)),
            LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,target_modules='all-linear'))
        before={n:p.detach().clone() for n,p in model.named_parameters() if p.requires_grad}
        with TemporaryDirectory() as directory:
            trainer=trainer_class(torch.float32)(model=model,args=TrainingArguments(output_dir=directory,
                use_cpu=True,max_steps=2,per_device_train_batch_size=1,gradient_accumulation_steps=2,
                learning_rate=.01,save_strategy='no',report_to='none',disable_tqdm=True),
                train_dataset=[dict(input_ids=[1,2,3,4,5],labels=[-100,-100,3,4,5])]*4,data_collator=collator(0))
            trainer.model_accepts_loss_kwargs=True;trainer.train()
            self.assertEqual(trainer.state.global_step,2)
            self.assertTrue(any(not torch.equal(before[n],p) for n,p in model.named_parameters() if n in before))
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
