"""Build the four thesis notebooks with concise, numbered step headings.

This script only writes notebook files; it never executes their code.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write(name, title, steps, metadata):
    cells = [dict(cell_type='markdown', id=name[:2]+'-title', metadata={}, source=[f'# {title}\n'])]
    for index, (heading, code) in enumerate(steps, 1):
        ast.parse(code)
        cells.append(dict(cell_type='markdown', id=f'{name[:2]}-step-{index}', metadata={},
                          source=[f'## Step {index}. {heading}\n']))
        cells.append(dict(cell_type='code', id=f'{name[:2]}-code-{index}', metadata={},
                          source=code.splitlines(keepends=True), execution_count=None, outputs=[]))
    notebook = dict(cells=cells, metadata=metadata, nbformat=4, nbformat_minor=5)
    path = ROOT / 'notebooks' / name
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


write('01_prepare_dataset.ipynb', '01 — Dataset Preparation', [
    ('Environment Setup', '''from pathlib import Path
import sys,json
ROOT=Path.cwd().resolve()
if not (ROOT/'absa').exists():ROOT=ROOT.parent
if not (ROOT/'absa').exists():raise RuntimeError('Open this notebook inside Master_ABSA')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
print('Project:',ROOT)
print('Python:',sys.executable)
'''),
    ('Data Integrity and Split Validation', '''from absa.dataset_pipeline import validate_dataset,prepare_dataset
report=validate_dataset()
print(json.dumps(report,ensure_ascii=False,indent=2))
'''),
    ('Review and Aspect Annotation Example', '''from absa.common import read_jsonl
from absa import model57_contract as contract
rows=read_jsonl(contract.DATA/'train.jsonl')
sample=next(r for r in rows if r['mentions'])
print(sample['text'])
print(json.dumps(contract.teacher(sample),ensure_ascii=False,indent=2))
'''),
    ('Sequence Length Validation and Dataset Preparation', '''TOKEN_PREFLIGHT=True
tokenizer=None
if TOKEN_PREFLIGHT:
    from transformers import AutoTokenizer
    from absa.train57 import base_snapshot
    path=base_snapshot()
    if not path.exists():raise RuntimeError('Download the pinned base first: python scripts/download_base_model.py')
    tokenizer=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
prepared=prepare_dataset(tokenizer=tokenizer)
print(json.dumps(prepared,ensure_ascii=False,indent=2))
print('Dataset preparation complete.')
'''),
], {'kernelspec': {'display_name': 'krm_library', 'name': 'krm_library', 'language': 'python'}, 'language_info': {'name': 'python', 'version': '3.11'}})

write('02_train_model.ipynb', '02 — Model Training', [
    ('Environment Setup', '''from pathlib import Path
import sys,json
ROOT=Path.cwd().resolve()
if not (ROOT/'absa').exists():ROOT=ROOT.parent
if not (ROOT/'absa').exists():raise RuntimeError('Open this notebook inside Master_ABSA')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
print('Project:',ROOT)
print('Python:',sys.executable)
'''),
    ('Training Data and Configuration', '''from absa.train57 import OPTIONS,signature,base_snapshot
from absa.dataset_pipeline import prepare_dataset
from transformers import AutoTokenizer
tokenizer=AutoTokenizer.from_pretrained(str(base_snapshot()),local_files_only=True)
packet=prepare_dataset(tokenizer=tokenizer)
print('Options:',OPTIONS)
print('Token budgets:',packet['token_budgets'])
print('Protocol:',signature()['initialization'])
'''),
    ('Start or Resume Training', '''RUN_TRAINING=False
RESUME=False
RUN_DIRECTORY=ROOT/'outputs/retrained57'
if RUN_TRAINING:
    from absa.train57 import train
    result=train(RUN_DIRECTORY,resume=RESUME)
    print(json.dumps(result,ensure_ascii=False,indent=2))
else:
    print('Training was not started. Set RUN_TRAINING=True to explicitly train a fresh candidate.')
'''),
    ('Training Metrics and Selected Checkpoint', '''if (RUN_DIRECTORY/'result.json').exists():
    result=json.loads((RUN_DIRECTORY/'result.json').read_text(encoding='utf-8'))
    print('Completed steps:',result['steps'],'Selected checkpoint:',result['selected_step'])
    print(json.dumps(result['history'],ensure_ascii=False,indent=2))
    print('Candidate weights saved.')
else:
    print('No completed fresh training result yet.')
'''),
], {'kernelspec': {'display_name': 'krm_library', 'name': 'krm_library', 'language': 'python'}, 'language_info': {'name': 'python', 'version': '3.11'}})

write('03_export_results_to_site.ipynb', '03 — Review Analysis and Website Export', [
    ('Environment Setup', '''from pathlib import Path
import sys,json
ROOT=Path.cwd().resolve()
if not (ROOT/'absa').exists():ROOT=ROOT.parent
if not (ROOT/'absa').exists():raise RuntimeError('Open this notebook inside Master_ABSA')
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
print('Project:',ROOT)
print('Python:',sys.executable)
'''),
    ('Review Selection and Aspect Analysis', '''from absa.site_export import export_site,DESTINATION
from absa.model57 import verify_model
verify_model()
print('Model verification passed.')
RUN_EXPORT=False
PRODUCT_IDS=['B09QV98XHT']
LIMIT_PER_PRODUCT=None
if RUN_EXPORT:
    result=export_site(PRODUCT_IDS,LIMIT_PER_PRODUCT)
    print(json.dumps(result,ensure_ascii=False,indent=2))
else:
    print('No new GPU inference started. Set RUN_EXPORT=True to process the selected reviews.')
'''),
    ('Analysis Coverage and Export Results', '''if DESTINATION.exists():
    payload=json.loads(DESTINATION.read_text(encoding='utf-8'))
    for product_id,product in payload['products'].items():
        print(product_id,product['coverage'])
        for topic in product['topics']:
            print(' ',topic['name'],topic['sentiments'])
else:
    print('No exported results yet. Products without a valid export hide the AI section.')
'''),
], {'kernelspec': {'display_name': 'krm_library', 'name': 'krm_library', 'language': 'python'}, 'language_info': {'name': 'python', 'version': '3.11'}})

write('04_use_model.ipynb', '04 — Trained Model Inference', [
    ('Model Verification and Saved Metrics', '''from pathlib import Path
import sys,json
ROOT=Path.cwd().resolve()
if not (ROOT/'absa').exists():ROOT=ROOT.parent
sys.path.insert(0,str(ROOT))
from absa.model57 import Model57 as Model,verify_model,evaluate_saved
verify_model()
print('Model verification passed.')
print(json.dumps(evaluate_saved(),ensure_ascii=False,indent=2))
'''),
    ('Aspect Analysis of a Custom Review', '''YOUR_REVIEW=""
if YOUR_REVIEW.strip():
    with Model() as model:
        answer=model.analyze(YOUR_REVIEW,product_title='Your sports product',product_type='sports_and_outdoors')
        print(json.dumps(answer,ensure_ascii=False,indent=2))
else:
    print('Enter an English review in YOUR_REVIEW to run the model. CPU checks above do not load the GPU.')
'''),
], {'kernelspec': {'display_name': 'krm_library', 'language': 'python', 'name': 'krm_library'}, 'language_info': {'name': 'python', 'version': '3.11'}})

print('Built 4 workflow notebooks.')
