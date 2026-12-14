"""Fresh, explicit QLoRA retraining using the measured57 task/configuration.

The selected historical57 is never overwritten or automatically replaced.
"""
import gc
import json
import math
import os
from pathlib import Path
from absa import model57_contract as contract
from absa.common import read_jsonl,write_jsonl,predict
from absa.core.contracts import fingerprint
from absa.io import digest,save_json
from absa.dataset_pipeline import encode_rows,validate_dataset

ROOT=contract.ROOT
OPTIONS=dict(epochs=3,rank=16,lora_alpha=32,lora_dropout=.05,gradient_accumulation=8,
    learning_rate=1e-4,seed=72,checkpoint_steps=10,max_sequence_length=3072,max_new_tokens=768)


def base_snapshot():
    from absa.config import TrainingConfig
    cfg=TrainingConfig()
    return Path(cfg.cache_dir)/('models--'+cfg.base_model.replace('/','--'))/'snapshots'/cfg.revision


def signature():
    return dict(version='fresh-model57-training-v1',options=OPTIONS,data=validate_dataset(),
        system_sha256=fingerprint(contract.system_prompt()),
        code={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),ROOT/'absa/dataset_pipeline.py',
            ROOT/'absa/model57_contract.py',ROOT/'absa/training_loss.py',ROOT/'absa/ml.py',ROOT/'absa/accuracy_metrics.py')},
        initialization='Pinned base WITHOUT old adapter; fresh LoRA and optimizer',
        selection='Maximum stable joint F1 at epoch end on consumedDEV; earliest tie',
        historical57_untouched=True,bitwise_reproduction_guaranteed=False)


def collator(pad):
    def batch(rows):
        import torch
        width=max(len(r['input_ids']) for r in rows)
        return dict(input_ids=torch.tensor([r['input_ids']+[pad]*(width-len(r['input_ids'])) for r in rows]),
            labels=torch.tensor([r['labels']+[-100]*(width-len(r['labels'])) for r in rows]),
            attention_mask=torch.tensor([[1]*len(r['input_ids'])+[0]*(width-len(r['input_ids'])) for r in rows]))
    return batch


def trainer_class(dtype):
    import torch
    from transformers import Trainer
    from absa.training_loss import chunked_response_loss
    class ResponseTrainer(Trainer):
        def compute_loss(self,model,inputs,return_outputs=False,num_items_in_batch=None):
            with torch.autograd.graph.save_on_cpu(pin_memory=False):
                loss,out=chunked_response_loss(model,inputs,num_items_in_batch,chunk_size=32,compute_dtype=dtype)
            return (loss,out) if return_outputs else loss
        def _load_optimizer_and_scheduler(self,checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if checkpoint:
                import torch
                from peft import get_peft_model_state_dict
                from safetensors.torch import load_file
                expected=load_file(str(Path(checkpoint)/'adapter_model.safetensors'),device='cpu')
                actual=get_peft_model_state_dict(self.model)
                if set(actual)!=set(expected):raise ValueError('Restored adapter key mismatch')
                for name,value in actual.items():
                    if not torch.equal(value.detach().cpu(),expected[name]):raise ValueError('Restored adapter mismatch: '+name)
                step=contract.read(Path(checkpoint)/'trainer_state.json')['global_step']
                steps=[int(s['step']) for s in self.optimizer.state.values() if 'step' in s]
                scheduler=getattr(self.lr_scheduler,'scheduler',self.lr_scheduler)
                if not steps or any(s!=step for s in steps) or scheduler.last_epoch!=step:
                    raise ValueError('Optimizer/scheduler did not restore the committed step')
    return ResponseTrainer


def infer_dev(model,tokenizer,rows,folder,identity):
    folder.mkdir(parents=True,exist_ok=True);path=folder/'predictions.jsonl'
    if (folder/'identity.json').exists() and contract.read(folder/'identity.json')!=identity:raise ValueError('Inference identity changed')
    save_json(folder/'identity.json',identity)
    saved=read_jsonl(path) if path.exists() else [];by={r['id']:r for r in saved}
    if len(by)!=len(saved) or not set(by)<={r['id'] for r in rows}:raise ValueError('Invalid inference cohort')
    for i,row in enumerate(rows,1):
        if row['id'] in by:continue
        raw=predict(model,tokenizer,[contract.user_prompt(row)],system=contract.system_prompt(),max_new_tokens=768)[0]
        record=dict(id=row['id'],product_id=row['product_id'],raw=raw,status='failed',mentions=[],
            source_sha256=fingerprint({k:row[k] for k in ('id','product_id','text','product_title','product_type')}))
        try:record.update(status='done',mentions=contract.parse_output(raw,row))
        except (ValueError,TypeError,KeyError) as error:record['error']=str(error)
        by[row['id']]=record;write_jsonl(path,[by[r['id']] for r in rows if r['id'] in by])
        print('DEV',i,'/',len(rows),record['status'],flush=True)
    report,_=contract.score(rows,[by[r['id']] for r in rows]);save_json(folder/'report.json',report)
    return report


def files(folder):return {str(p.relative_to(folder)):digest(p) for p in folder.rglob('*') if p.is_file()}


def train(run=None,resume=False):
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments,TrainerCallback,set_seed
    from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
    from absa.ml import load_base
    from absa.training_loss import prepare_frozen_io
    run=Path(run or ROOT/'outputs/retrained57').resolve()
    if not run.is_relative_to((ROOT/'outputs').resolve()):raise ValueError('Use a separate outputs run directory')
    if run==ROOT/'outputs/model57':raise ValueError('Historical57 results are immutable')
    spec=signature();checkpoint=None;history=[];best_score=-1
    if run.exists():
        if not resume:raise FileExistsError('Run exists. Explicit resume required; no silent restart')
        if contract.read(run/'manifest.json')!=spec:raise ValueError('Resume code/data/options changed')
        if (run/'result.json').exists():
            result=contract.read(run/'result.json')
            if files(run/'best_adapter')!=result['adapter_files']:raise ValueError('Completed candidate changed')
            return result
        commits=sorted((run/'checkpoints').glob('checkpoint-*/commit.json'),key=lambda p:int(p.parent.name.split('-')[-1]))
        if not commits:raise ValueError('No complete checkpoint; inspect interrupted run')
        checkpoint=commits[-1].parent;commit=contract.read(commits[-1])
        if commit['manifest_sha256']!=digest(run/'manifest.json'):raise ValueError('Checkpoint manifest changed')
        required={'adapter_model.safetensors','adapter_config.json','optimizer.pt','scheduler.pt','trainer_state.json','rng_state.pth'}
        if not required<=set(commit['files']):raise ValueError('Incomplete optimizer/RNG checkpoint')
        for name,h in commit['files'].items():
            if digest(checkpoint/name)!=h:raise ValueError('Checkpoint changed: '+name)
        history=commit['history'];best_score=commit['best_score']
        if commit['best_snapshot']:
            snapshot=run/commit['best_snapshot']
            if files(snapshot)!=commit['best_files']:raise ValueError('Selected snapshot changed')
            from shutil import copytree
            copytree(snapshot,run/'best_adapter',dirs_exist_ok=True)
    if not torch.cuda.is_available():raise RuntimeError('CUDA-enabled kernel required')
    if torch.cuda.mem_get_info()[0]<5*2**30:raise RuntimeError('Free5GiB VRAM before training')
    lock=ROOT/'outputs/model57/session.lock';lock.parent.mkdir(parents=True,exist_ok=True)
    try:fd=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError('Another57 session or stale lock exists') from None
    os.write(fd,str(os.getpid()).encode());trainer=model=tokenizer=None
    try:
        set_seed(72);model,tokenizer,dtype=load_base(str(base_snapshot()))
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':True})
        model=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear'))
        prepare_frozen_io(model,dtype)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        rows=read_jsonl(contract.DATA/'train.jsonl');dev=read_jsonl(contract.DATA/'dev.jsonl');encoded=encode_rows(rows,tokenizer)
        run.mkdir(parents=True,exist_ok=True);save_json(run/'manifest.json',spec)
        class Monitor(TrainerCallback):
            def on_log(self,args,state,control,logs=None,**kwargs):
                save_json(run/'progress.json',dict(step=state.global_step,total=state.max_steps,epoch=state.epoch,logs=logs,
                    allocated_gib=torch.cuda.memory_allocated()/2**30,peak_gib=torch.cuda.max_memory_allocated()/2**30))
            def on_epoch_end(self,args,state,control,**kwargs):
                nonlocal best_score
                if any(h['step']==state.global_step for h in history):return
                live=kwargs['model'];live.eval()
                try:
                    # Bind caches to actual adapter values, including interrupted epochs.
                    from peft import get_peft_model_state_dict
                    import hashlib
                    h=hashlib.sha256()
                    for name,tensor in sorted(get_peft_model_state_dict(live).items()):
                        h.update(name.encode());h.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
                    folder=run/('dev-'+str(state.global_step))
                    report=infer_dev(live,tokenizer,dev,folder,dict(adapter=h.hexdigest(),manifest=digest(run/'manifest.json')))
                    score=report['stable_dimensions']['metrics']['joint_evidence']['f1']
                    if score>best_score:
                        from shutil import copytree
                        best=run/'best_adapter';live.save_pretrained(best);tokenizer.save_pretrained(best)
                        save_json(best/'task_config.json',dict(contract=contract.CONTRACT,system=contract.system_prompt(),
                            base_model='Qwen/Qwen3-4B-Instruct-2507',revision=base_snapshot().name))
                        snapshot=run/'selection'/('step-'+str(state.global_step))
                        if snapshot.exists() and files(snapshot)!=files(best):raise ValueError('Uncommitted selected snapshot differs')
                        if not snapshot.exists():copytree(best,snapshot)
                        best_score=score
                    history.append(dict(step=state.global_step,stable_joint_f1=score,
                        fine_joint_f1=report['original_fine_properties']['metrics']['joint_evidence']['f1']))
                    save_json(run/'history.json',history);control.should_save=True
                finally:live.train();torch.cuda.empty_cache()
            def on_save(self,args,state,control,**kwargs):
                path=Path(args.output_dir)/('checkpoint-'+str(state.global_step))
                best_step=max(history,key=lambda h:h['stable_joint_f1'])['step'] if history else None
                snapshot=run/'selection'/('step-'+str(best_step)) if best_step else None
                save_json(path/'commit.json',dict(manifest_sha256=digest(run/'manifest.json'),history=history,best_score=best_score,
                    best_snapshot=str(snapshot.relative_to(run)) if snapshot else None,best_files=files(snapshot) if snapshot else {},
                    files={p.name:digest(p) for p in path.iterdir() if p.is_file() and p.name!='commit.json'}))
        args=TrainingArguments(output_dir=str(run/'checkpoints'),num_train_epochs=3,per_device_train_batch_size=1,
            gradient_accumulation_steps=8,learning_rate=1e-4,bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
            gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':True},optim='paged_adamw_8bit',
            save_strategy='steps',save_steps=10,save_total_limit=3,logging_steps=1,report_to='none',seed=72,torch_empty_cache_steps=1)
        trainer=trainer_class(dtype)(model=model,args=args,train_dataset=Dataset.from_list(encoded),
            data_collator=collator(tokenizer.pad_token_id),callbacks=[Monitor()])
        trainer.model_accepts_loss_kwargs=True
        trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
        if trainer.state.global_step!=math.ceil(len(rows)/8)*3 or len(history)!=3:raise RuntimeError('Training incomplete')
        result=dict(completed=True,steps=trainer.state.global_step,history=history,adapter_files=files(run/'best_adapter'),
            selected_step=max(history,key=lambda h:h['stable_joint_f1'])['step'],historical57_untouched=True,automatically_activated=False)
        save_json(run/'result.json',result);return result
    finally:
        if trainer is not None:
            import sys
            bnb=sys.modules.get('bitsandbytes')
            if bnb is not None and model is not None:
                manager=bnb.optim.GlobalOptimManager.get_instance();owned={id(m) for m in model.modules()}
                manager.module_weight_config_triple[:]=[x for x in manager.module_weight_config_triple if id(x[0]) not in owned]
            trainer.accelerator.free_memory()
        trainer=model=tokenizer=None;gc.collect();torch.cuda.empty_cache();os.close(fd);lock.unlink(missing_ok=True)
