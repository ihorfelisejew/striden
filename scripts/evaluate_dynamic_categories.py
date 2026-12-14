"""Reproducible stream replay and controlled inference; production files are read-only."""
from pathlib import Path
from collections import Counter
from itertools import combinations
import argparse
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from absa.core.contracts import fingerprint
from absa.io import digest,save_json
from absa.common import read_jsonl,write_jsonl
from absa.model57 import Model57,verify_model
from absa import model57_contract as contract
from absa.site_export import source_row
from absa.fewshot_experiment import protected_files,check_protected
from storefront.store.aspect_aggregation import aggregate

OUT=ROOT/'outputs/dynamic_category_validation'
CASES=ROOT/'tests/fixtures/dynamic_category_cases.json'

def key(name):return ' '.join(name.casefold().split())
def names(profile):return {key(t['name']) for t in profile['all_topics']} if profile else set()
def comparable(profile):
    return {k:profile[k] for k in ['coverage','review_votes','all_topics','topics','status']}

def replay(folder):
    catalog_path=ROOT/'storefront/catalog.json'
    payload_path=ROOT/'storefront/analysis/model57.json'
    catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
    payload=json.loads(payload_path.read_text(encoding='utf-8'))
    if digest(catalog_path)!=payload['identity']['catalog_sha256']:raise ValueError('Catalog identity mismatch')
    model=verify_model()
    if model['adapter_files']['adapter_model.safetensors']!=payload['identity']['model_sha256']:
        raise ValueError('Published results belong to another model')
    cache=ROOT/'outputs/site_model57'/(fingerprint(payload['identity'])[:16]+'.jsonl')
    records=read_jsonl(cache)
    by={(r['product_id'],r['id']):r for r in records}
    expected={(p['id'],r['id']) for p in catalog['products'] for r in p['reviews']}
    if len(by)!=len(records) or set(by)!=expected:raise ValueError('Incomplete/duplicate replay cohort')
    products=[];events=[]
    for product in catalog['products']:
        state=None;ordered=[];added_after_first=0;growth_events=0;losses=0
        for index,review in enumerate(product['reviews']):
            record=by[product['id'],review['id']]
            row=source_row(product,review)
            if record['source_sha256']!=fingerprint(row):raise ValueError('Review source changed')
            try:parsed=contract.parse_output(record['raw'],row)
            except (ValueError,TypeError,KeyError):
                if record['status']!='failed' or record['mentions']:raise ValueError('Invalid failed prediction')
            else:
                if record['status']!='done' or parsed!=record['mentions']:raise ValueError('Prediction parsing changed')
            prefix=dict(product,reviews=product['reviews'][:index+1])
            before=names(state)
            old_votes={key(t['name']):t['review_votes'] for t in (state or {}).get('all_topics',[])}
            wanted={key(m['property_name']) for m in record['mentions'] if m['target']=='current'}-before
            state=aggregate(prefix,[record],base=state)
            after=names(state);added=after-before;lost=before-after
            if added!=wanted:raise AssertionError('Unexpected category additions')
            for topic in state['all_topics']:
                for rid,tones in old_votes.get(key(topic['name']),{}).items():
                    if not set(tones)<=set(topic['review_votes'].get(rid,[])):
                        raise AssertionError('Earlier review contribution lost')
            losses+=len(lost)
            if lost:raise AssertionError('Earlier category lost')
            if index:
                added_after_first+=len(added);growth_events+=bool(added)
            ordered.append(record)
            events.append(dict(product_id=product['id'],review_id=review['id'],step=index+1,
                categories_before=len(before),categories_after=len(after),added=sorted(added),
                prior_categories_preserved=not lost,status=record['status']))
        batch=aggregate(product,ordered)
        equal=comparable(state)==comparable(batch)
        if not equal:raise AssertionError('Streaming and batch profiles differ')
        products.append(dict(product_id=product['id'],slug=product['slug'],reviews=len(ordered),
            analyzed=sum(r['status']=='done' for r in ordered),failed=sum(r['status']!='done' for r in ordered),
            final_categories=len(state['all_topics']),new_categories_after_first=added_after_first,
            growth_events=growth_events,prior_categories_lost=losses,batch_equivalent=equal,
            final_profile=state))
    report=dict(products=len(products),reviews=len(records),analyzed=sum(p['analyzed'] for p in products),
        failed=sum(p['failed'] for p in products),new_categories_after_first=sum(p['new_categories_after_first'] for p in products),
        growth_events=sum(p['growth_events'] for p in products),prior_categories_lost=sum(p['prior_categories_lost'] for p in products),
        batch_equivalent_products=sum(p['batch_equivalent'] for p in products),
        ordering='Catalog order, not a claim of chronological arrival',
        grouping='Exact fine-property names after case/whitespace normalization; no semantic resolver',
        sources={'catalog':digest(catalog_path),'cache':digest(cache),'published':digest(payload_path),
                 'aggregation_code':digest(ROOT/'storefront/store/aspect_aggregation.py')},
        product_results=products)
    save_json(folder/'replay_report.json',report);save_json(folder/'replay_events.json',events)
    return report

def controls(folder):
    specification=json.loads(CASES.read_text(encoding='utf-8'))
    identity=dict(cases_sha256=digest(CASES),model=verify_model()['adapter_files']['adapter_model.safetensors'],
                  contract=digest(Path(contract.__file__)),aggregation=digest(ROOT/'storefront/store/aspect_aggregation.py'))
    if (folder/'control_identity.json').exists() and json.loads((folder/'control_identity.json').read_text())!=identity:
        raise ValueError('Controlled experiment changed; use a separate directory')
    save_json(folder/'control_identity.json',identity)
    path=folder/'control_predictions.jsonl'
    saved=read_jsonl(path) if path.exists() else []
    by={r['id']:r for r in saved}
    if len(by)!=len(saved) or not set(by)<={c['id'] for c in specification['cases']}:
        raise ValueError('Invalid control cache')
    with Model57() as model:
        for case in specification['cases']:
            if case['id'] in by:continue
            result=model.analyze(case['text'],product_title=specification['product_title'],
                product_type=specification['product_type'],product_id='dynamic-control',review_id=case['id'])
            by[case['id']]=result
            write_jsonl(path,[by[c['id']] for c in specification['cases'] if c['id'] in by])
            print('CONTROL',case['id'],result['status'],flush=True)
    product=dict(id='dynamic-control',name=specification['product_title'],reviews=[])
    state=None;steps=[];groups={}
    for case in specification['cases']:
        record=by[case['id']]
        if record['source_text']!=case['text']:raise ValueError('Control source mismatch')
        if record['status']=='done' and contract.parse_output(record['raw'],dict(text=case['text']))!=record['mentions']:
            raise ValueError('Control parser mismatch')
        before=names(state)
        product['reviews'].append(dict(id=case['id'],text=case['text']))
        state=aggregate(product,[record],base=state)
        after=names(state)
        current=[m for m in record['mentions'] if m['target']=='current']
        groups[case['id']]=key(current[0]['property_name']) if len(current)==1 else None
        added=sorted(after-before)
        steps.append(dict(**case,added=added,observed_new=bool(added),
            novelty_matches_expectation=bool(added)==case['expected_new'],
            prior_categories_preserved=before<=after,current_mentions=len(current),
            produced_names=[m['property_name'] for m in current],categories_after=len(after)))
    counts=Counter()
    relevant=[c for c in specification['cases'] if c['concept'] is not None]
    for a,b in combinations(relevant,2):
        expected_same=a['concept']==b['concept']
        predicted_same=groups[a['id']] is not None and groups[a['id']]==groups[b['id']]
        if expected_same and predicted_same:counts['tp']+=1
        if not expected_same and predicted_same:counts['fp']+=1
        if expected_same and not predicted_same:counts['fn']+=1
    tp,fp,fn=(counts[k] for k in ['tp','fp','fn'])
    score=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0,
        recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
    report=dict(role=specification['role'],cases=len(steps),
        novelty_checks_passed=sum(s['novelty_matches_expectation'] for s in steps),
        preservation_checks_passed=sum(s['prior_categories_preserved'] for s in steps),
        expected_semantic_categories=len({c['concept'] for c in relevant}),
        actual_property_groups=len(state['all_topics']),pairwise_grouping=score,
        unambiguous_single_property_cases=sum(groups[c['id']] is not None for c in relevant),
        steps=steps,final_profile=state)
    save_json(folder/'control_report.json',report)
    return report

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--control',action='store_true')
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    protected=protected_files()
    site={p:digest(ROOT/p) for p in ['storefront/catalog.json','storefront/analysis/model57.json']}
    try:
        report=replay(OUT)
        print({k:v for k,v in report.items() if k not in ['product_results','sources']},flush=True)
        if args.control:
            result=controls(OUT)
            print({k:v for k,v in result.items() if k not in ['steps','final_profile']},flush=True)
    finally:
        check_protected(protected)
        if any(digest(ROOT/p)!=sha for p,sha in site.items()):raise AssertionError('Production files changed')
        save_json(OUT/'preservation_check.json',dict(model_unchanged=True,catalog_and_published_results_unchanged=True))

if __name__=='__main__':main()
