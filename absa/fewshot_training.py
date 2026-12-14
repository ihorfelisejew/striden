"""Fresh few-shot QLoRA training, isolated from the deployed adapter."""
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager
from types import SimpleNamespace
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
import shutil

from absa.config import ROOT
from absa import model57_contract as contract
from absa.common import read_jsonl, normalized
from absa.core.contracts import fingerprint
from absa.dataset_pipeline import validate_dataset
from absa.io import digest, save_json
from absa.fewshot_experiment import (
    choose_examples, chat_messages, prompt_text, protected_files,
    check_protected, evaluate_variant, preflight as inference_preflight,
)
from absa.model57 import verify_model
from absa.train57 import collator, trainer_class

RUNS = ROOT / 'outputs/experiments/fewshot_training'
DEFAULTS = dict(epochs=3, shots=3, rank=16, lora_alpha=32, lora_dropout=.05,
    learning_rate=1e-4, gradient_accumulation=8, seed=72,
    checkpoint_steps=10, max_sequence_length=3072, max_new_tokens=768,
    selection_metric='fine_joint_f1')


def files(folder):
    return {str(p.relative_to(folder)): digest(p) for p in Path(folder).rglob('*') if p.is_file()}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def assert_run(run):
    run = Path(run).resolve()
    if run.parent != RUNS.resolve():
        raise ValueError('Training must use a direct child of outputs/experiments/fewshot_training.')
    manifest = read(run / 'manifest.json')
    if fingerprint({k: v for k, v in manifest.items() if k != 'signature'}) != manifest['signature']:
        raise ValueError('Run manifest was edited.')
    check_protected(manifest['protected'])
    for name, sha in manifest['code'].items():
        if digest(ROOT / name) != sha:
            raise ValueError('Training/evaluation code changed; start a new run: ' + name)
    return run, manifest


def setup(run_name='fewshot_lora_v1', **overrides):
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown training options: {unknown}')
    options = dict(DEFAULTS, **overrides)
    if (not 1 <= options['epochs'] <= 10 or not 1 <= options['shots'] <= 5
            or min(options[k] for k in ['rank', 'gradient_accumulation', 'checkpoint_steps']) < 1
            or options['learning_rate'] <= 0 or options['selection_metric'] not in
            ['fine_joint_f1', 'stable_joint_f1']):
        raise ValueError('Invalid training options.')
    if options['max_sequence_length'] != 3072 or options['max_new_tokens'] != 768:
        raise ValueError('This experiment preserves the established context and generation budgets.')
    run = (RUNS / run_name).resolve()
    if run.parent != RUNS.resolve():
        raise ValueError('Use a simple isolated run name.')
    base = verify_model()['base_directory']
    dataset = validate_dataset()
    train_rows = read_jsonl(contract.DATA / 'train.jsonl')
    validation = read_jsonl(contract.DATA / 'dev.jsonl')
    bank = choose_examples(train_rows, validation, options['shots'] + 3)
    code_paths = ['absa/fewshot_training.py', 'absa/fewshot_experiment.py', 'absa/train57.py',
                  'absa/training_loss.py', 'absa/ml.py', 'absa/model57_contract.py',
                  'absa/accuracy_metrics.py', 'absa/dataset_pipeline.py', 'absa/common.py']
    spec = dict(version='fresh-fewshot-qlora-v1', options=options, example_bank=bank,
        base_directory=base, dataset=dataset, protected=protected_files(),
        code={name: digest(ROOT / name) for name in code_paths},
        initialization='Pinned base weights with a newly initialized LoRA adapter; no deployed adapter loaded',
        selection='Maximum declared validation metric; then other Joint F1; earliest exact tie',
        labels='Automatic reference; consumed validation split used for selection',
        packages={name: importlib.metadata.version(name) for name in
                  ['torch', 'transformers', 'peft', 'bitsandbytes', 'accelerate', 'datasets']},
        automatically_activated=False)
    spec['signature'] = fingerprint(spec)
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / 'manifest.json'
    if manifest.exists():
        if read(manifest) != spec:
            raise ValueError('Existing run has different code, data, environment or options. Use a new name.')
    else:
        if any(run.iterdir()):
            raise ValueError('Nonempty run directory without a manifest.')
        save_json(manifest, spec)
    return run, spec


def row_examples(row, bank, count):
    candidates = [r for r in bank if r['id'] != row['id']
                  and r['product_id'] != row['product_id']
                  and normalized(r['text']) != normalized(row['text'])
                  and not (r.get('family_id') and r.get('family_id') == row.get('family_id'))]
    if len(candidates) < count:
        raise ValueError('Not enough demonstrations after excluding the target review/product/family.')
    return candidates[:count]


def encode_training(rows, tokenizer, bank, options):
    encoded, budgets = [], []
    for row in rows:
        examples = row_examples(row, bank, options['shots'])
        prefix = tokenizer(prompt_text(tokenizer, row, examples), add_special_tokens=False)['input_ids']
        response = tokenizer(json.dumps(contract.teacher(row), ensure_ascii=False, separators=(',', ':'))
                             + tokenizer.eos_token, add_special_tokens=False)['input_ids']
        if (len(prefix) + max(len(response), options['max_new_tokens']) > options['max_sequence_length']
                or len(response) > options['max_new_tokens']):
            raise ValueError('Training context overflow; no truncation or exclusion: ' + row['id'])
        encoded.append(dict(input_ids=prefix + response, labels=[-100] * len(prefix) + response))
        budgets.append(dict(id=row['id'], prompt_tokens=len(prefix), response_tokens=len(response),
                            demonstration_ids=[r['id'] for r in examples]))
    return encoded, budgets


def preflight(run):
    from transformers import AutoTokenizer
    run, manifest = assert_run(run)
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / manifest['base_directory']), local_files_only=True)
    options = manifest['options']
    encoded, budgets = encode_training(read_jsonl(contract.DATA / 'train.jsonl'), tokenizer,
                                        manifest['example_bank'], options)
    inference = dict(shots=[0, options['shots']], examples=manifest['example_bank'][:options['shots']],
        max_sequence_length=options['max_sequence_length'], max_new_tokens=options['max_new_tokens'],
        protected_sha256=manifest['protected'], seed=options['seed'])
    location = run / 'context_check'
    location.mkdir(exist_ok=True)
    save_json(location / 'configuration.json', inference)
    validation = inference_preflight(location, tokenizer)
    report = dict(train_reviews=len(encoded), max_training_tokens=max(len(r['input_ids']) for r in encoded),
        max_prompt_tokens=max(r['prompt_tokens'] for r in budgets),
        max_response_tokens=max(r['response_tokens'] for r in budgets),
        validation=validation, demonstrations_and_instructions_masked=True,
        truncated_reviews=0, excluded_reviews=0)
    save_json(run / 'preflight.json', report)
    save_json(run / 'training_prompt_audit.json', budgets)
    return report


@contextmanager
def gpu_lease():
    lock = ROOT / 'outputs/model57/session.lock'
    lock.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Another model session holds the GPU lease. Do not remove a live session lock.') from None
    os.write(fd, str(os.getpid()).encode())
    try:
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def resume_state(run, manifest):
    commits = sorted((run / 'checkpoints').glob('checkpoint-*/commit.json'),
                     key=lambda p: int(p.parent.name.split('-')[-1]))
    if not commits:
        return None, []
    path = commits[-1]
    commit = read(path)
    if commit['signature'] != manifest['signature']:
        raise ValueError('Checkpoint belongs to another experiment.')
    required = {'adapter_model.safetensors', 'adapter_config.json', 'optimizer.pt',
                'scheduler.pt', 'trainer_state.json', 'rng_state.pth'}
    if not required <= set(commit['files']):
        raise ValueError('Checkpoint does not contain complete optimizer/scheduler/RNG state.')
    for name, sha in commit['files'].items():
        if digest(path.parent / name) != sha:
            raise ValueError('Checkpoint file changed: ' + name)
    for entry in commit['history']:
        if files(run / entry['snapshot']) != entry['adapter_files']:
            raise ValueError('Epoch snapshot changed.')
    return path.parent, commit['history']


def adapter_fingerprint(model):
    import torch
    from peft import get_peft_model_state_dict
    value = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        value.update(name.encode())
        value.update(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return value.hexdigest()


def selection_key(entry, metric):
    other = 'stable_joint_f1' if metric == 'fine_joint_f1' else 'fine_joint_f1'
    return entry[metric], entry[other], -entry['step']


def evaluation_config(manifest, adapter_sha):
    options = manifest['options']
    return dict(shots=[0, options['shots']], examples=manifest['example_bank'][:options['shots']],
        max_sequence_length=options['max_sequence_length'], max_new_tokens=options['max_new_tokens'],
        protected_sha256=manifest['protected'], seed=options['seed'],
        adapter_sha256=adapter_sha, run_signature=manifest['signature'])


def release_trainer(trainer, model):
    if trainer is None:
        return
    import sys
    bnb = sys.modules.get('bitsandbytes')
    if bnb is not None and model is not None:
        manager = bnb.optim.GlobalOptimManager.get_instance()
        owned = {id(m) for m in model.modules()}
        manager.module_weight_config_triple[:] = [x for x in manager.module_weight_config_triple if id(x[0]) not in owned]
    trainer.accelerator.free_memory()


def smoke_test(run):
    """One disposable update on the longest real training input; no weights are kept."""
    import torch
    from transformers import TrainingArguments, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from absa.ml import load_base
    from absa.training_loss import prepare_frozen_io
    run, manifest = assert_run(run)
    saved = run / 'gpu_smoke.json'
    if saved.exists() and read(saved).get('signature') == manifest['signature']:
        return read(saved)
    preflight(run)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5 * 2**30:
        raise RuntimeError('Free at least 5 GiB of CUDA memory before the GPU smoke test.')
    options = manifest['options']
    trainer = model = tokenizer = None
    with gpu_lease():
        try:
            set_seed(options['seed'])
            model, tokenizer, dtype = load_base(str(ROOT / manifest['base_directory']))
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={'use_reentrant': True})
            model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=options['rank'],
                lora_alpha=options['lora_alpha'], lora_dropout=options['lora_dropout'], target_modules='all-linear'))
            prepare_frozen_io(model, dtype)
            encoded, _ = encode_training(read_jsonl(contract.DATA / 'train.jsonl'), tokenizer,
                                          manifest['example_bank'], options)
            longest = max(encoded, key=lambda r: len(r['input_ids']))
            torch.cuda.reset_peak_memory_stats()
            args = TrainingArguments(output_dir=str(run / 'smoke'), max_steps=1,
                per_device_train_batch_size=1, gradient_accumulation_steps=1,
                learning_rate=options['learning_rate'], bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': True},
                optim='paged_adamw_8bit', save_strategy='no', logging_steps=1, report_to='none',
                seed=options['seed'], dataloader_num_workers=0)
            trainer = trainer_class(dtype)(model=model, args=args, train_dataset=[longest],
                                          data_collator=collator(tokenizer.pad_token_id))
            trainer.model_accepts_loss_kwargs = True
            output = trainer.train()
            if not __import__('math').isfinite(output.training_loss):
                raise RuntimeError('Non-finite training loss in GPU probe.')
            result = dict(signature=manifest['signature'], passed=True, steps=trainer.state.global_step,
                sequence_tokens=len(longest['input_ids']), loss=output.training_loss,
                peak_cuda_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                disposable_adapter=True, automatically_activated=False)
            save_json(saved, result)
            return result
        finally:
            release_trainer(trainer, model)
            trainer = model = tokenizer = None
            gc.collect(); torch.cuda.empty_cache()
            check_protected(manifest['protected'])


def train(run):
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments, TrainerCallback, set_seed
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from absa.ml import load_base
    from absa.training_loss import prepare_frozen_io
    run, manifest = assert_run(run)
    if (run / 'result.json').exists():
        result = read(run / 'result.json')
        if files(run / 'best_adapter') != result['adapter_files']:
            raise ValueError('Completed candidate adapter changed.')
        return result
    preflight(run)
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 5 * 2**30:
        raise RuntimeError('Use the CUDA krm_library kernel with at least 5 GiB of free GPU memory.')
    if shutil.disk_usage(run).free < 5 * 2**30:
        raise RuntimeError('At least 5 GiB of free disk space is required for resumable checkpoints.')
    checkpoint, history = resume_state(run, manifest)
    options = manifest['options']
    trainer = model = tokenizer = None
    with gpu_lease():
        try:
            set_seed(options['seed'])
            model, tokenizer, dtype = load_base(str(ROOT / manifest['base_directory']))
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                          gradient_checkpointing_kwargs={'use_reentrant': True})
            model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=options['rank'],
                lora_alpha=options['lora_alpha'], lora_dropout=options['lora_dropout'], target_modules='all-linear'))
            prepare_frozen_io(model, dtype)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            encoded, _ = encode_training(read_jsonl(contract.DATA / 'train.jsonl'), tokenizer,
                                          manifest['example_bank'], options)

            class Monitor(TrainerCallback):
                def on_log(self, args, state, control, logs=None, **kwargs):
                    save_json(run / 'progress.json', dict(step=state.global_step, total=state.max_steps,
                        epoch=state.epoch, logs=logs, timestamp=datetime.now(timezone.utc).isoformat(),
                        allocated_gib=torch.cuda.memory_allocated() / 2**30))
                    save_json(run / 'loss_history.json', state.log_history)

                def on_epoch_end(self, args, state, control, **kwargs):
                    if any(h['step'] == state.global_step for h in history):
                        return
                    live = kwargs['model']
                    live.eval()
                    # Preserve training RNG across generation; generation must not affect the next epoch.
                    import random
                    import numpy as np
                    rng = random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all()
                    try:
                        sha = adapter_fingerprint(live)
                        folder = run / 'epochs' / f'step-{state.global_step}-{sha[:12]}'
                        snapshot = folder / 'adapter'
                        if not snapshot.exists():
                            snapshot.mkdir(parents=True)
                            live.save_pretrained(snapshot)
                            tokenizer.save_pretrained(snapshot)
                            save_json(snapshot / 'fewshot_config.json', dict(
                                system_prompt=contract.system_prompt(), examples=manifest['example_bank'][:options['shots']],
                                shots=options['shots'], base_directory=manifest['base_directory'],
                                contract=contract.CONTRACT, experimental=True))
                        configuration = evaluation_config(manifest, sha)
                        if (folder / 'configuration.json').exists() and read(folder / 'configuration.json') != configuration:
                            raise ValueError('Epoch evaluation identity changed.')
                        save_json(folder / 'configuration.json', configuration)
                        report = evaluate_variant(folder, SimpleNamespace(model=live), tokenizer, options['shots'])
                        history.append(dict(step=state.global_step, epoch=state.epoch,
                            stable_joint_f1=report['stable_dimensions']['metrics']['joint_evidence']['f1'],
                            fine_joint_f1=report['original_fine_properties']['metrics']['joint_evidence']['f1'],
                            snapshot=str(snapshot.relative_to(run)), adapter_sha256=sha, adapter_files=files(snapshot)))
                        save_json(run / 'history.json', history)
                        check_protected(manifest['protected'])
                        control.should_save = True
                    finally:
                        random.setstate(rng[0]); np.random.set_state(rng[1]); torch.set_rng_state(rng[2]); torch.cuda.set_rng_state_all(rng[3])
                        live.train()
                        torch.cuda.empty_cache()

                def on_save(self, args, state, control, **kwargs):
                    folder = Path(args.output_dir) / f'checkpoint-{state.global_step}'
                    save_json(folder / 'commit.json', dict(signature=manifest['signature'], history=history,
                        files={p.name: digest(p) for p in folder.iterdir() if p.is_file() and p.name != 'commit.json'}))

            arguments = TrainingArguments(output_dir=str(run / 'checkpoints'),
                num_train_epochs=options['epochs'], per_device_train_batch_size=1,
                gradient_accumulation_steps=options['gradient_accumulation'], learning_rate=options['learning_rate'],
                bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
                gradient_checkpointing=True, gradient_checkpointing_kwargs={'use_reentrant': True},
                optim='paged_adamw_8bit', save_strategy='steps', save_steps=options['checkpoint_steps'],
                save_total_limit=3, logging_steps=1, report_to='none', seed=options['seed'],
                torch_empty_cache_steps=1, dataloader_num_workers=0)
            trainer = trainer_class(dtype)(model=model, args=arguments, train_dataset=Dataset.from_list(encoded),
                data_collator=collator(tokenizer.pad_token_id), callbacks=[Monitor()])
            trainer.model_accepts_loss_kwargs = True
            print('Training new adapter from base; resume checkpoint:', checkpoint, flush=True)
            trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
            if trainer.state.global_step != trainer.state.max_steps or len(history) != options['epochs']:
                raise RuntimeError('Training has not completed all declared epochs.')
            selected = max(history, key=lambda h: selection_key(h, options['selection_metric']))
            destination = run / 'best_adapter'
            if destination.exists():
                if files(destination) != selected['adapter_files']:
                    raise ValueError('Existing best adapter differs; inspect interrupted finalization.')
            else:
                shutil.copytree(run / selected['snapshot'], destination)
            result = dict(completed=True, history=history, selected=selected,
                adapter_files=files(destination), automatically_activated=False,
                initialization=manifest['initialization'])
            save_json(run / 'result.json', result)
            return result
        finally:
            release_trainer(trainer, model)
            trainer = model = tokenizer = None
            gc.collect()
            torch.cuda.empty_cache()
            check_protected(manifest['protected'])


def evaluate_selected(run):
    import torch
    from peft import PeftModel
    from absa.ml import load_base
    from absa.training_loss import prepare_frozen_io
    run, manifest = assert_run(run)
    result = read(run / 'result.json')
    if files(run / 'best_adapter') != result['adapter_files']:
        raise ValueError('Selected adapter changed.')
    folder = run / 'final_evaluation'
    folder.mkdir(exist_ok=True)
    config = evaluation_config(manifest, result['selected']['adapter_sha256'])
    if (folder / 'configuration.json').exists() and read(folder / 'configuration.json') != config:
        raise ValueError('Final evaluation identity changed.')
    save_json(folder / 'configuration.json', config)
    model = tokenizer = None
    with gpu_lease():
        try:
            model, tokenizer, dtype = load_base(str(ROOT / manifest['base_directory']))
            model = PeftModel.from_pretrained(model, str(run / 'best_adapter'), is_trainable=False, local_files_only=True)
            prepare_frozen_io(model, dtype)
            model.eval()
            for count in config['shots']:
                evaluate_variant(folder, SimpleNamespace(model=model), tokenizer, count)
        finally:
            model = tokenizer = None
            gc.collect(); torch.cuda.empty_cache()
            check_protected(manifest['protected'])
    return folder


def compare(run, control_run=None):
    run, manifest = assert_run(run)
    values = []
    sources = []
    if control_run:
        control = Path(control_run).resolve()
        config = read(control / 'configuration.json')
        if config.get('experiment') != 'lora-plus-fewshot-inference-v1':
            raise ValueError('Use the completed inference experiment as the control.')
        check_protected(config['protected_sha256'])
        sources.append(('Current adapter, 0-shot', control / 'shots_0'))
    sources += [(f'New adapter, {n}-shot', run / f'final_evaluation/shots_{n}')
                for n in [0, manifest['options']['shots']]]
    for label, folder in sources:
        report, _ = contract.score(read_jsonl(contract.DATA / 'dev.jsonl'), read_jsonl(folder / 'predictions.jsonl'))
        if report != read(folder / 'report.json'):
            raise ValueError('Saved evaluation no longer reproduces: ' + label)
        values.append(dict(variant=label,
            stable_joint_f1=report['stable_dimensions']['metrics']['joint_evidence']['f1'],
            fine_joint_f1=report['original_fine_properties']['metrics']['joint_evidence']['f1'],
            valid_fraction=report['stable_dimensions']['statuses'].get('done', 0) / report['stable_dimensions']['reviews']))
    save_json(run / 'comparison.json', values)
    with (run / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(values[0])); writer.writeheader(); writer.writerows(values)
    return values


def plot_results(run, control_run=None):
    import matplotlib.pyplot as plt
    run, _ = assert_run(run)
    history = read(run / 'history.json')
    values = compare(run, control_run)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, label, marker in [('stable_joint_f1', 'Stable Joint F1', 'o'), ('fine_joint_f1', 'Fine Joint F1', 's')]:
        axes[0].plot([h['epoch'] for h in history], [100 * h[key] for h in history], marker=marker, label=label)
    axes[0].set(xlabel='Epoch', ylabel='F1, %', ylim=(0, 100), title='Validation during few-shot training')
    axes[0].legend()
    for offset, key, label in [(-.18, 'stable_joint_f1', 'Stable Joint F1'), (.18, 'fine_joint_f1', 'Fine Joint F1')]:
        axes[1].bar([i + offset for i in range(len(values))], [100 * r[key] for r in values], .36, label=label)
    axes[1].set(xticks=range(len(values)), xticklabels=[r['variant'].replace(', ', '\n') for r in values],
                ylabel='F1, %', ylim=(0, 100), title='Selected candidate versus the current adapter')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(run / 'comparison.png', dpi=300); fig.savefig(run / 'comparison.svg')
    return fig
