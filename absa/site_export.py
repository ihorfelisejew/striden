"""Hash-bound batch inference -> a GPU-free storefront read model."""
import json
from pathlib import Path
from absa.config import ROOT
from absa.core.contracts import fingerprint
from absa.io import digest,save_json
from absa.common import read_jsonl,write_jsonl
from absa.model57 import Model57,verify_model
from absa import model57_contract as contract
from storefront.store.aspect_aggregation import aggregate

CATALOG=ROOT/'storefront/catalog.json'
CACHE=ROOT/'outputs/site_model57'
DESTINATION=ROOT/'storefront/analysis/model57.json'


def source_row(product,review):
    return dict(id=review['id'],product_id=product['id'],text=review['text'],
        product_title=product.get('source_title') or product['name'],product_type=product['collection'])


def export_site(product_ids=None,limit_per_product=None,model_factory=Model57):
    catalog=json.loads(CATALOG.read_text(encoding='utf-8'));manifest=verify_model()
    if limit_per_product is not None and (type(limit_per_product) is not int or limit_per_product<1):raise ValueError('Positive integer limit required')
    products=catalog['products']
    if product_ids is not None:
        if not set(product_ids)<={p['id'] for p in products}:raise ValueError('Unknown catalogue product')
        products=[p for p in products if p['id'] in product_ids]
    CACHE.mkdir(parents=True,exist_ok=True)
    identity=dict(model_sha256=manifest['adapter_files']['adapter_model.safetensors'],catalog_sha256=digest(CATALOG),
        contract_sha256=digest(Path(contract.__file__)),export_sha256=digest(Path(__file__)))
    key=fingerprint(identity)[:16];cache=CACHE/(key+'.jsonl')
    # Reuse source/model-bound original inference after presentation-only changes.
    saved=read_jsonl(cache) if cache.exists() else []
    if not saved and DESTINATION.exists():
        previous=json.loads(DESTINATION.read_text(encoding='utf-8'))
        old=previous['identity'];old_cache=CACHE/(fingerprint(old)[:16]+'.jsonl')
        if all(old[k]==identity[k] for k in ('model_sha256','catalog_sha256','contract_sha256')) and old_cache.exists():
            saved=read_jsonl(old_cache)
    by={(r['product_id'],r['id']):r for r in saved}
    expected={(p['id'],r['id']):source_row(p,r) for p in catalog['products'] for r in p['reviews']}
    if len(by)!=len(saved) or not set(by)<=set(expected):raise ValueError('Cache cohort mismatch')
    for k,record in by.items():
        row=expected[k]
        if record['source_sha256']!=fingerprint(row):raise ValueError('Cached source changed')
        if record['status'] not in ('done','failed'):raise ValueError('Unknown record status')
        try:mentions=contract.parse_output(record['raw'],row)
        except (ValueError,TypeError,KeyError):
            if record['status']!='failed' or record['mentions']:raise ValueError('Inconsistent failed cache')
        else:
            if record['status']!='done' or record['mentions']!=mentions:raise ValueError('Cache parse mismatch')
    def publish():
        exported={}
        for product in catalog['products']:
            records=[by[product['id'],r['id']] for r in product['reviews'] if (product['id'],r['id']) in by]
            if records:exported[product['id']]=aggregate(product,records)
        payload=dict(schema_version=2,model='57',identity=identity,products=exported,
            meaning='Aspect-derived1..5sentiment scores, not customer stars or confidence',
            reference='Model57 selected on consumedAI DEV; source evidence retained')
        save_json(DESTINATION,payload)
        return exported
    write_jsonl(cache,sorted(by.values(),key=lambda r:(r['product_id'],r['id'])))
    publish()
    with model_factory() as model:
        for product in products:
            reviews=product['reviews'][:limit_per_product] if limit_per_product else product['reviews']
            for i,review in enumerate(reviews,1):
                row=source_row(product,review);k=(product['id'],review['id'])
                if k in by:continue
                record=model.analyze(row['text'],product_title=row['product_title'],product_type=row['product_type'],
                    product_id=row['product_id'],review_id=row['id'])
                record['source_sha256']=fingerprint(row);by[k]=record
                write_jsonl(cache,sorted(by.values(),key=lambda r:(r['product_id'],r['id'])))
                save_json(CACHE/'progress.json',dict(product=product['id'],review=i,total_product=len(reviews),cached_records=len(by)))
                publish()
                print('ABSA export',product['name'],i,'/',len(reviews),record['status'],flush=True)
    exported=publish()
    # The extractor is closed before CPU semantic encoding. Preserve catalog
    # order so a fresh registry and incremental replay use the same sequence.
    from absa.semantic_pipeline import update_registry
    semantic=update_registry([by[p['id'],r['id']]for p in catalog['products']for r in p['reviews']
                              if (p['id'],r['id'])in by])
    return dict(path=str(DESTINATION),products=len(exported),processed_reviews=len(by),cache=str(cache),
                semantic_registry=semantic['path'])
