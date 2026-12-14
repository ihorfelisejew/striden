"""Validate the retained source-reviewed corpus and encode response-only SFT."""
from collections import Counter
import json
from pathlib import Path
from absa import model57_contract as contract
from absa.common import read_jsonl,write_jsonl
from absa.core.contracts import fingerprint
from absa.io import digest,save_json


def validate_dataset(source=None):
    source=Path(source or contract.DATA)
    manifest=contract.read(source/'manifest.json')
    for name,h in manifest['files'].items():
        if digest(source/name)!=h:raise ValueError('Reviewed source changed: '+name)
    if digest(contract.DIMENSIONS)!=manifest['definition_sha256']:raise ValueError('Dimensions changed')
    splits={s:read_jsonl(source/(s+'.jsonl')) for s in ('train','dev')}
    for split,rows in splits.items():
        if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate review IDs: '+split)
        for row in rows:
            if not all(isinstance(row[k],str) and row[k].strip() for k in ('id','product_id','family_id','text','product_title','product_type')):
                raise ValueError('Missing source identity')
            contract.parse_output(json.dumps(contract.teacher(row)),row)
        if len(rows)!=manifest['counts'][split]:raise ValueError('Source count mismatch')
    for key in ('family_id','product_id','text'):
        norm=lambda r:' '.join(r[key].casefold().split())
        if set(map(norm,splits['train']))&set(map(norm,splits['dev'])):raise ValueError('TRAIN/DEV overlap: '+key)
    return dict(contract=contract.CONTRACT,files={p.name:digest(p) for p in source.iterdir() if p.is_file()},
        counts={s:len(rs) for s,rs in splits.items()},
        targets={s:dict(Counter(m['target'] for r in rs for m in r['mentions'])) for s,rs in splits.items()},
        source_annotation='AI source review; not independent human gold',
        source_role='Already compiled, reviewed corpus. Historical annotation generation is not recreated.',
        dev_role='Consumed development data, used historically for checkpoint selection',test_read=False)


def encode_rows(rows,tokenizer):
    encoded=[]
    for row in rows:
        prefix=tokenizer.apply_chat_template([dict(role='system',content=contract.system_prompt()),
            dict(role='user',content=contract.user_prompt(row))],tokenize=True,add_generation_prompt=True)
        if hasattr(prefix,'keys'):prefix=prefix['input_ids']
        response=tokenizer(json.dumps(contract.teacher(row),ensure_ascii=False,separators=(',',':'))+
            tokenizer.eos_token,add_special_tokens=False)['input_ids']
        if len(prefix)+len(response)>3072 or len(response)>768:raise ValueError('Teacher budget exceeded; no truncation: '+row['id'])
        if len(prefix)+768>3072:raise ValueError('Generation budget exceeded; no truncation: '+row['id'])
        encoded.append(dict(input_ids=prefix+response,labels=[-100]*len(prefix)+response))
    return encoded


def prepare_dataset(destination=None,tokenizer=None):
    """Copy checked reviewed rows; never relabel them or invent supervision."""
    report=validate_dataset();destination=Path(destination or contract.ROOT/'data/training57')
    if destination.resolve()==contract.DATA.resolve():raise ValueError('Do not overwrite original reviewed data')
    rows={s:read_jsonl(contract.DATA/(s+'.jsonl')) for s in ('train','dev')}
    if tokenizer is not None:
        report['token_budgets']={}
        for split,items in rows.items():
            features=encode_rows(items,tokenizer)
            report['token_budgets'][split]=dict(maximum_tokens=max(len(x['input_ids']) for x in features),
                maximum_response_tokens=max(sum(y!=-100 for y in x['labels']) for x in features))
    report['system_sha256']=fingerprint(contract.system_prompt())
    report['rows_sha256']={s:fingerprint(rs) for s,rs in rows.items()}
    destination.mkdir(parents=True,exist_ok=True)
    if (destination/'manifest.json').exists():
        previous=contract.read(destination/'manifest.json')
        if {k:v for k,v in previous.items() if k!='token_budgets'}!={k:v for k,v in report.items() if k!='token_budgets'}:
            raise ValueError('Prepared packet differs; use a new destination')
        if 'token_budgets' in previous and 'token_budgets' not in report:report['token_budgets']=previous['token_budgets']
        if 'token_budgets' in previous and previous['token_budgets']!=report['token_budgets']:
            raise ValueError('Tokenizer budgets changed; use a new destination')
    for split,items in rows.items():write_jsonl(destination/(split+'.jsonl'),items)
    save_json(destination/'manifest.json',report)
    return report
