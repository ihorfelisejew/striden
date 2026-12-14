"""Read precomputed ABSA output; never import torch or run models in Django."""
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from django.conf import settings
from .aspect_summary import build_summary
from .aspect_aggregation import aggregate
from .semantic_grouping import load_registry,apply_semantic_groups


def fingerprint(value):
    # Must match absa.core.contracts.fingerprint exactly.
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def product_insights(product):
    path=Path(getattr(settings,'ABSA_RESULTS_PATH',settings.BASE_DIR/'analysis/model57.json'))
    if not path.exists():return None
    try:
        payload=json.loads(path.read_text(encoding='utf-8'))
        if payload['schema_version'] not in (1,2) or payload['model']!='57':return None
        # load_catalog converts price toDecimal and adds display fields; compare
        # against the original raw product to avoid serializer discrepancies.
        original=json.loads(Path(settings.CATALOG_PATH).read_text(encoding='utf-8'))
        raw=next(p for p in original['products'] if p['id']==product['id'])
        if payload['identity']['catalog_sha256']!=hashlib.sha256(Path(settings.CATALOG_PATH).read_bytes()).hexdigest():return None
        result=payload['products'].get(product['id'])
        if result is None or result['source_sha256']!=fingerprint(raw):return None
        reviews={r['id']:r['text'] for r in raw['reviews']}
        local=[r for r in product['reviews'] if r.get('source')=='website']
        records=[]
        for review in local:
            reviews[review['id']]=review['text']
            if review['analysis_status'] not in ('done','failed'):continue
            record=review['analysis_result']
            if review['analysis_status']=='done':
                row=dict(id=review['id'],product_id=raw['id'],text=review['text'],
                    product_title=raw.get('source_title') or raw['name'],product_type=raw['collection'])
                if record.get('source_sha256')!=fingerprint(row) or record.get('model_sha256')!=payload['identity']['model_sha256']:
                    continue
                if record.get('id')!=review['id'] or record.get('source_text')!=review['text']:continue
                for mention in record['mentions']:
                    if review['text'][mention['start']:mention['end']]!=mention['evidence_quote']:raise ValueError('Invalid online source quote')
                records.append(record)
            else:records.append(dict(id=review['id'],status='failed',mentions=[]))
        if records:
            if 'all_topics' not in result:raise ValueError('Rebuild the batch export before merging online results')
            result=aggregate(product,records,base=result)
        elif local:
            result=dict(result,coverage=dict(result['coverage'],total=len(product['reviews'])),status='partial')
        semantic_path=getattr(settings,'ABSA_SEMANTIC_PATH',settings.BASE_DIR/'analysis/semantic_groups.json')
        registry=load_registry(semantic_path) if semantic_path else None
        if registry and 'all_topics' in result:
            identity=registry['identity']
            # A registry from another extractor is never applied to these votes.
            if identity.get('model_sha256')==payload['identity'].get('model_sha256'):
                state=registry['products'].get(product['id'])
                if state is not None:result=apply_semantic_groups(result,state,identity)
        positions={r['id']:i for i,r in enumerate(product['reviews'])}
        for topic in result['topics']:
            for evidence in topic['evidence']:
                text=reviews[evidence['review_id']]
                if text[evidence['start']:evidence['end']]!=evidence['quote']:return None
                position=positions[evidence['review_id']]
                review_key=quote(str(evidence['review_id']),safe='')
                evidence['source_url']='?page='+str(position//10+1)+'&source_review='+review_key+'#review-'+review_key
        return dict(result,summary=build_summary(result))
    except (ValueError,KeyError,TypeError,StopIteration,OSError):return None
