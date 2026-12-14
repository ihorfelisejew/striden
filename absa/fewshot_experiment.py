"""Isolated inference experiment; never trains, promotes, or exports an adapter."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import json
import time

from absa.config import ROOT
from absa.common import read_jsonl, write_jsonl, normalized
from absa.core.contracts import fingerprint
from absa.io import digest
from absa import model57_contract as contract
from absa.model57 import Model57, verify_model

EXPERIMENTS = ROOT / 'outputs/experiments/lora_fewshot'


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def protected_files():
    files = list((ROOT / 'models/model57').glob('*'))
    files += [ROOT / 'absa/model57_contract.py', contract.DIMENSIONS,
              contract.DATA / 'train.jsonl', contract.DATA / 'dev.jsonl',
              ROOT / 'outputs/model57/dev/predictions.jsonl',
              ROOT / 'outputs/model57/dev/report.json']
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}


def check_protected(expected):
    for name, sha in expected.items():
        if digest(ROOT / name) != sha:
            raise RuntimeError(f'Protected production artifact changed: {name}')


def choose_examples(train, validation, count=3):
    """Fixed demonstrations chosen from training labels only; no validation gold used."""
    texts = {normalized(r['text']) for r in validation}
    ids = {r['id'] for r in validation}
    products = {r['product_id'] for r in validation}
    families = {r.get('family_id') for r in validation if r.get('family_id')}
    candidates = []
    for row in train:
        if (row['id'] in ids or normalized(row['text']) in texts
                or row['product_id'] in products
                or (row.get('family_id') and row['family_id'] in families)):
            continue
        if not row['mentions'] or len(row['mentions']) > 4:
            continue
        answer = contract.teacher(row)
        try:
            contract.parse_output(json.dumps(answer, ensure_ascii=False), row)
        except (ValueError, TypeError, KeyError):
            continue
        length = len(contract.user_prompt(row)) + len(json.dumps(answer, ensure_ascii=False))
        features = {m['sentiment'] for m in answer}
        if len(answer) > 1:
            features.add('multiple_aspects')
        if any(w in normalized(row['text']).split() for w in ['not', 'never', 'no']):
            features.add('negation')
        candidates.append((row, features, length))
    selected, covered, selected_products = [], set(), set()
    while len(selected) < count:
        pool = [c for c in candidates if c[0]['product_id'] not in selected_products]
        if not pool:
            raise ValueError('Insufficient leakage-free training demonstrations.')
        # Compact examples, with preference for new polarity and linguistic cases.
        row, features, _ = min(pool, key=lambda c: (
            c[2] / (1 + 2 * len(c[1] - covered)), c[2], str(c[0]['id'])))
        selected.append(row)
        covered.update(features)
        selected_products.add(row['product_id'])
    return selected


def chat_messages(row, examples):
    result = [dict(role='system', content=contract.system_prompt())]
    for example in examples:
        result += [dict(role='user', content=contract.user_prompt(example)),
                   dict(role='assistant', content=json.dumps(
                       contract.teacher(example), ensure_ascii=False, separators=(',', ':')))]
    result.append(dict(role='user', content=contract.user_prompt(row)))
    return result


def prompt_text(tokenizer, row, examples):
    return tokenizer.apply_chat_template(chat_messages(row, examples), tokenize=False,
                                         add_generation_prompt=True)


def prepare(run_name=None, shots=(0, 1, 3), max_new_tokens=768):
    verify_model()
    if not shots or shots[0] != 0 or len(set(shots)) != len(shots) or any(s < 0 for s in shots):
        raise ValueError('Use distinct nonnegative shot counts starting with 0.')
    if not 1 <= max_new_tokens <= contract.OPTIONS['max_new_tokens']:
        raise ValueError('Invalid generation budget.')
    train = read_jsonl(contract.DATA / 'train.jsonl')
    validation = read_jsonl(contract.DATA / 'dev.jsonl')
    examples = choose_examples(train, validation, max(shots))
    manifest = verify_model()
    protected = protected_files()
    configuration = dict(
        experiment='lora-plus-fewshot-inference-v1', shots=list(shots),
        max_sequence_length=contract.OPTIONS['max_sequence_length'],
        max_new_tokens=max_new_tokens, do_sample=False, seed=72,
        examples=examples, system_prompt=contract.system_prompt(),
        protected_sha256=protected, base_directory=manifest['base_directory'],
        reference_role='Consumed validation data with automatic labels; not an independent test',
        validation_ids=[[r['product_id'], r['id']] for r in validation])
    configuration['configuration_sha256'] = fingerprint(configuration)
    name = run_name or datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    directory = (EXPERIMENTS / name).resolve()
    if directory == EXPERIMENTS.resolve() or directory.parent != EXPERIMENTS.resolve():
        raise ValueError('Run name must identify a direct child of the isolated experiments folder.')
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / 'configuration.json'
    if file.exists():
        if json.loads(file.read_text(encoding='utf-8')) != configuration:
            raise ValueError('Existing run configuration differs; choose a new run name.')
    else:
        save_json(file, configuration)
    return directory, configuration, validation


def preflight(directory, tokenizer):
    """Check EVERY target with EVERY prompt; no truncation or silent shot reduction."""
    directory = Path(directory)
    config = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    check_protected(config['protected_sha256'])
    validation = read_jsonl(contract.DATA / 'dev.jsonl')
    summaries, overflow = [], []
    for count in config['shots']:
        lengths = []
        for row in validation:
            length = len(tokenizer(prompt_text(tokenizer, row, config['examples'][:count]),
                                   add_special_tokens=False)['input_ids'])
            lengths.append(length)
            if length + config['max_new_tokens'] > config['max_sequence_length']:
                overflow.append(dict(shots=count, id=row['id'], input_tokens=length))
        summaries.append(dict(shots=count, reviews=len(lengths), max_input_tokens=max(lengths),
                              reserved_output_tokens=config['max_new_tokens']))
    report = dict(variants=summaries, overflow=overflow, passed=not overflow)
    save_json(directory / 'preflight.json', report)
    if overflow:
        raise ValueError(f'{len(overflow)} prompts exceed the unchanged context budget. '
                         'Use fewer shots in a NEW run; no review has been truncated or excluded.')
    return report


def evaluate_variant(directory, runtime, tokenizer, count):
    import torch
    directory = Path(directory)
    config = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    if count not in config['shots']:
        raise ValueError('Shot count not registered in this run.')
    preflight(directory, tokenizer)
    rows = read_jsonl(contract.DATA / 'dev.jsonl')
    output = directory / f'shots_{count}'
    output.mkdir(exist_ok=True)
    file = output / 'predictions.jsonl'
    records = read_jsonl(file) if file.exists() else []
    by = {(r['product_id'], r['id']): r for r in records}
    if len(by) != len(records):
        raise ValueError('Duplicate cached predictions.')
    expected = {(r['product_id'], r['id']) for r in rows}
    if not set(by) <= expected:
        raise ValueError('Cached predictions belong to another split.')
    torch.manual_seed(config['seed'])
    torch.cuda.reset_peak_memory_stats()
    for index, row in enumerate(rows, 1):
        key = row['product_id'], row['id']
        source_sha = fingerprint({k: row[k] for k in ('id', 'product_id', 'text', 'product_title', 'product_type')})
        prompt = prompt_text(tokenizer, row, config['examples'][:count])
        prompt_sha = fingerprint(prompt)
        if key in by:
            if by[key]['source_sha256'] != source_sha or by[key]['prompt_sha256'] != prompt_sha:
                raise ValueError('Cached prediction source/prompt mismatch.')
            continue
        inputs = tokenizer(prompt, add_special_tokens=False, return_tensors='pt').to(runtime.model.device)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            generated = runtime.model.generate(**inputs, do_sample=False,
                max_new_tokens=config['max_new_tokens'], use_cache=True,
                pad_token_id=tokenizer.pad_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        raw = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        record = dict(id=row['id'], product_id=row['product_id'], source_sha256=source_sha,
                      prompt_sha256=prompt_sha, raw=raw, status='done', mentions=[],
                      elapsed_seconds=elapsed, input_tokens=int(inputs.input_ids.shape[1]))
        try:
            record['mentions'] = contract.parse_output(raw, row)
        except (ValueError, TypeError, KeyError) as error:
            record.update(status='failed', error=str(error))
        by[key] = record
        write_jsonl(file, [by[(r['product_id'], r['id'])] for r in rows if (r['product_id'], r['id']) in by])
        print(f'{count}-shot: {index}/{len(rows)} | {record["status"]} | {elapsed:.1f}s', flush=True)
        del generated, inputs
    ordered = [by[(r['product_id'], r['id'])] for r in rows]
    report, errors = contract.score(rows, ordered)
    save_json(output / 'report.json', report)
    save_json(output / 'errors.json', errors)
    save_json(output / 'runtime.json', dict(
        total_generation_seconds=sum(r['elapsed_seconds'] for r in ordered),
        mean_input_tokens=sum(r['input_tokens'] for r in ordered) / len(ordered),
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_memory_scope='Current invocation; cached rows were not regenerated'))
    check_protected(config['protected_sha256'])
    return report


def run(directory):
    """Fresh 0-shot control plus prompted variants; no adapter weights are saved."""
    directory = Path(directory)
    config = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(ROOT / config['base_directory']), local_files_only=True)
    preflight(directory, tokenizer)  # fail before reserving the GPU
    runtime = Model57()
    try:
        runtime._load()  # reuse the production loader and its exclusive GPU lease
        for count in config['shots']:
            evaluate_variant(directory, runtime, runtime.tokenizer, count)
    finally:
        runtime.close()
        check_protected(config['protected_sha256'])
    return summarize(directory)


def summarize(directory):
    directory = Path(directory)
    config = json.loads((directory / 'configuration.json').read_text(encoding='utf-8'))
    result = []
    for count in config['shots']:
        file = directory / f'shots_{count}/report.json'
        if not file.exists():
            raise ValueError(f'{count}-shot evaluation is incomplete; resume before comparing.')
        report = json.loads(file.read_text(encoding='utf-8'))
        speed = json.loads((file.parent / 'runtime.json').read_text(encoding='utf-8'))
        stable = report['stable_dimensions']
        fine = report['original_fine_properties']
        result.append(dict(shots=count,
            stable_joint_f1=stable['metrics']['joint_evidence']['f1'],
            fine_joint_f1=fine['metrics']['joint_evidence']['f1'],
            stable_pair_f1=stable['metrics']['aspect_sentiment']['f1'],
            fine_pair_f1=fine['metrics']['aspect_sentiment']['f1'],
            valid_fraction=stable['statuses'].get('done', 0) / stable['reviews'],
            **speed))
    for row in result:
        row['stable_gain_pp'] = 100 * (row['stable_joint_f1'] - result[0]['stable_joint_f1'])
        row['fine_gain_pp'] = 100 * (row['fine_joint_f1'] - result[0]['fine_joint_f1'])
    save_json(directory / 'comparison.json', result)
    with (directory / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    check_protected(config['protected_sha256'])
    return result


def plot(directory):
    import matplotlib.pyplot as plt
    directory = Path(directory)
    values = summarize(directory)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = list(range(len(values)))
    for offset, key, label in [(-.18, 'stable_joint_f1', 'Stable Joint F1'),
                                (.18, 'fine_joint_f1', 'Fine Joint F1')]:
        axes[0].bar([i + offset for i in x], [100 * r[key] for r in values], .36, label=label)
    axes[0].set(xticks=x, xticklabels=[f'{r["shots"]}-shot' for r in values], ylim=(0, 100),
                ylabel='F1, %', title='LoRA with in-context examples')
    axes[0].legend()
    axes[1].bar(x, [r['total_generation_seconds'] / 60 for r in values], color='#477d71')
    axes[1].set(xticks=x, xticklabels=[f'{r["shots"]}-shot' for r in values],
                ylabel='Generation time, minutes', title='Measured inference cost')
    fig.tight_layout()
    fig.savefig(directory / 'comparison.png', dpi=300)
    fig.savefig(directory / 'comparison.svg')
    return fig
