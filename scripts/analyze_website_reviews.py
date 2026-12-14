"""GPU subprocess protocol for website reviews. No Django dependency."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from absa.model57 import Model57
from absa.core.contracts import fingerprint
from absa.semantic_pipeline import configuration,update_registry


def main():
    sys.stdin.reconfigure(encoding='utf-8')
    sys.stdout.reconfigure(encoding='utf-8',line_buffering=True)
    rows=json.load(sys.stdin)
    configuration()  # Check the semantic configuration before loading GPU weights.
    results=[]
    with Model57() as model:
        model_hash=model.manifest['adapter_files']['adapter_model.safetensors']
        for row in rows:
            try:
                result=model.analyze(row['text'],product_title=row['product_title'],product_type=row['product_type'],
                                     product_id=row['product_id'],review_id=row['id'])
            except Exception as error:
                result=dict(id=row['id'],product_id=row['product_id'],source_text=row['text'],
                            status='failed',mentions=[],raw='',error=str(error))
            result.update(source_sha256=fingerprint(row),model_sha256=model_hash)
            results.append(result)
    # Free Qwen/GPU resources first. New aliases are embedded on CPU and the
    # registry is committed before the web worker marks the reviews as done.
    update_registry(results)
    for result in results:
        print('ABSA_RESULT '+json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
