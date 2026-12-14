"""The selected model57 only: lazy offline inference and frozen CPU evaluation."""
import argparse
import gc
import json
import os
from pathlib import Path

from absa.config import ROOT
from absa.core.contracts import fingerprint
from absa.io import digest
from absa import model57_contract as contract

MODEL=ROOT/'models/model57'
MANIFEST=MODEL/'manifest.json'


def verify_model():
    value=json.loads(MANIFEST.read_text(encoding='utf-8'))
    if value['version']!='model57-clean-runtime-v1':raise ValueError('Unsupported model manifest')
    if value['contract']!=contract.CONTRACT:raise ValueError('Model contract mismatch')
    for name,expected in value['adapter_files'].items():
        if digest(MODEL/name)!=expected:raise ValueError('Model57 artifact changed: '+name)
    if digest(contract.DIMENSIONS)!=value['dimensions_sha256']:raise ValueError('Dimension definitions changed')
    base=(ROOT/value['base_directory']).resolve()
    if not base.is_relative_to(ROOT.resolve()):raise ValueError('Base model must be inside the project')
    for name,size in value['base_sizes'].items():
        # Historical local download ledger is not a Hugging Face model artifact.
        # A clean pinned snapshot download legitimately does not contain it.
        if name=='verified_download.json':continue
        if not (base/name).is_file() or (base/name).stat().st_size!=size:raise ValueError('Missing/incomplete base file: '+name)
    task=json.loads((MODEL/'task_config.json').read_text(encoding='utf-8'))
    if task['system']!=contract.system_prompt():raise ValueError('The trained57 prompt changed')
    return value


def evaluate_saved():
    from absa.common import read_jsonl
    verify_model()
    report,_=contract.score(read_jsonl(contract.DATA/'dev.jsonl'),
                            read_jsonl(ROOT/'outputs/model57/dev/predictions.jsonl'))
    expected=contract.read(ROOT/'outputs/model57/dev/report.json')
    if report!=expected:raise ValueError('Frozen57 development metrics no longer reproduce')
    return dict(stable=report['stable_dimensions']['metrics'],
                fine=report['original_fine_properties']['metrics'],
                statuses=report['stable_dimensions']['statuses'],reference='Consumed AI DEV; not independent human gold')


class Model57:
    """A review -> properties, sentiment, target and literal source evidence."""
    def __init__(self,*,extractor=None):
        self.manifest=verify_model();self.extractor=extractor
        self.model=self.tokenizer=None;self._lease=None

    def _load(self):
        import torch
        if not torch.cuda.is_available():raise RuntimeError('Select the CUDA-enabled krm_library kernel')
        if torch.cuda.mem_get_info()[0]<4*2**30:raise RuntimeError('Free4GiB GPU memory before loading model57')
        lock=ROOT/'outputs/model57/session.lock';lock.parent.mkdir(parents=True,exist_ok=True)
        try:self._lease=os.open(str(lock),os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:raise RuntimeError('A model57 session lock exists. Close the other session; after a crashed kernel inspect and remove outputs/model57/session.lock.') from None
        os.write(self._lease,str(os.getpid()).encode())
        try:
            from peft import PeftModel
            from absa.ml import load_base
            from absa.training_loss import prepare_frozen_io
            os.environ['HF_HUB_OFFLINE']='1'
            base=ROOT/self.manifest['base_directory']
            self.model,self.tokenizer,dtype=load_base(str(base))
            self.model=PeftModel.from_pretrained(self.model,str(MODEL),is_trainable=False,local_files_only=True)
            prepare_frozen_io(self.model,dtype);self.model.eval()
        except BaseException:self.close();raise

    def analyze(self,text,*,product_title='Sports product',product_type='sports_and_outdoors',product_id='input',review_id=None):
        if not isinstance(text,str) or not text.strip():raise ValueError('A nonempty English review is required')
        if any(not isinstance(v,str) for v in (product_title,product_type,product_id)):raise ValueError('Product metadata must be strings')
        if review_id is not None and not isinstance(review_id,str):raise ValueError('Review ID must be a string')
        row=dict(id=review_id or fingerprint([product_id,text])[:20],product_id=product_id,text=text,
                 product_title=product_title,product_type=product_type)
        if self.extractor is not None:raw=self.extractor(row)
        else:
            from absa.common import predict
            if self.model is None:self._load()
            prefix=self.tokenizer.apply_chat_template([dict(role='system',content=contract.system_prompt()),
                dict(role='user',content=contract.user_prompt(row))],tokenize=True,add_generation_prompt=True)
            if hasattr(prefix,'keys'):prefix=prefix['input_ids']
            if len(prefix)+contract.OPTIONS['max_new_tokens']>contract.OPTIONS['max_sequence_length']:
                raise ValueError('Review exceeds the validated57 context; no silent truncation')
            raw=predict(self.model,self.tokenizer,[contract.user_prompt(row)],system=contract.system_prompt(),
                        max_new_tokens=contract.OPTIONS['max_new_tokens'])[0]
        out=dict(id=row['id'],product_id=product_id,source_text=text,raw=raw,status='done',mentions=[],
                 system_mode='57',reference='Development-selected57; independent confirmation pending')
        try:out['mentions']=contract.parse_output(raw,row)
        except (ValueError,TypeError,KeyError) as error:out.update(status='failed',error=str(error))
        return out

    def close(self):
        self.model=self.tokenizer=None;gc.collect()
        if self._lease is not None:
            os.close(self._lease);self._lease=None
            (ROOT/'outputs/model57/session.lock').unlink(missing_ok=True)
        import sys
        torch=sys.modules.get('torch')
        if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


SportsABSASystem=Model57


def main(argv=None):
    parser=argparse.ArgumentParser(description='Selected model57. No training or experimental candidates.')
    sub=parser.add_subparsers(dest='command',required=True)
    sub.add_parser('check',help='Verify original adapter hashes and local base files on CPU')
    sub.add_parser('evaluate',help='Reproduce the saved60-review DEV result on CPU')
    infer=sub.add_parser('analyze',help='Analyze one English review on CUDA')
    infer.add_argument('--review',required=True);infer.add_argument('--title',default='Sports product')
    infer.add_argument('--type',default='sports_and_outdoors')
    args=parser.parse_args(argv)
    if args.command=='check':result=verify_model()
    elif args.command=='evaluate':result=evaluate_saved()
    else:
        with Model57() as model:result=model.analyze(args.review,product_title=args.title,product_type=args.type)
    print(json.dumps(result,ensure_ascii=False,indent=2));return 0
