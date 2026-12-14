"""Reproduce the retained DEV report on CPU without model files or ML packages."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from absa import model57_contract as contract
from absa.common import read_jsonl
from absa.dataset_pipeline import validate_dataset


def evaluate():
    dataset = validate_dataset()
    directory = ROOT / 'outputs/model57/dev'
    report, _ = contract.score(read_jsonl(contract.DATA / 'dev.jsonl'),
                               read_jsonl(directory / 'predictions.jsonl'))
    expected = json.loads((directory / 'report.json').read_text(encoding='utf-8'))
    if report != expected:
        raise ValueError('The retained development report does not match its predictions.')
    return dict(dataset=dataset['counts'],
                stable_joint_f1=report['stable_dimensions']['metrics']['joint_evidence']['f1'],
                fine_joint_f1=report['original_fine_properties']['metrics']['joint_evidence']['f1'],
                statuses=report['stable_dimensions']['statuses'],
                reference='Consumed AI DEV; not an independent human test',
                model_loaded=False)


if __name__ == '__main__':
    print(json.dumps(evaluate(), ensure_ascii=False, indent=2))
