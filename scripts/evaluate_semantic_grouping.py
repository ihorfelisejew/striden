"""Frozen extraction replay: select on calibration, evaluate separately, publish registry."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import argparse
import json
import shutil
import sqlite3
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from absa.core.contracts import fingerprint
from absa.io import digest,save_json
from absa.common import read_jsonl
from absa import model57_contract as contract
from absa.site_export import source_row
from absa.semantic_embeddings import update_cache,PropertyEncoder
from absa.semantic_pipeline import CONFIG,CACHE,DESTINATION,update_registry
from storefront.store.aspect_aggregation import aggregate
from storefront.store.semantic_grouping import SemanticRegistry,apply_semantic_groups,cosine,normalize_name

OUT=ROOT/'outputs/semantic_validation'


def metrics(tp,fp,fn,tn=0):
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp)if tp+fp else 0,
                recall=tp/(tp+fn)if tp+fn else 0,f1=2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else 0)


def pairs(spec,data,threshold):
    counts=Counter();details=[]
    for label in ['positive','negative']:
        for a,b in spec[label]:
            score=cosine(data['vectors'][normalize_name(a)],data['vectors'][normalize_name(b)])
            found=score>=threshold
            counts['tp'if found and label=='positive'else'fp'if found else'fn'if label=='positive'else'tn']+=1
            details.append(dict(a=a,b=b,expected_same=label=='positive',predicted_same=found,similarity=score))
    return dict(metrics=metrics(**{k:counts[k]for k in ['tp','fp','fn','tn']}),pairs=details)


def load_catalog_records():
    catalog=json.loads((ROOT/'storefront/catalog.json').read_text(encoding='utf-8'))
    payload=json.loads((ROOT/'storefront/analysis/model57.json').read_text(encoding='utf-8'))
    if payload['identity']['catalog_sha256']!=digest(ROOT/'storefront/catalog.json'):
        raise ValueError('Catalog identity changed')
    manifest=json.loads((ROOT/'models/model57/manifest.json').read_text(encoding='utf-8'))
    if payload['identity']['model_sha256']!=manifest['adapter_files']['adapter_model.safetensors']:
        raise ValueError('Extraction adapter changed')
    records=read_jsonl(ROOT/'outputs/site_model57'/(fingerprint(payload['identity'])[:16]+'.jsonl'))
    lookup={(r['product_id'],r['id']):r for r in records};ordered=[]
    if len(lookup)!=len(records):raise ValueError('Duplicate source records')
    for product in catalog['products']:
        for review in product['reviews']:
            row=source_row(product,review);record=lookup[product['id'],review['id']]
            if record['source_sha256']!=fingerprint(row):raise ValueError('Source changed')
            try:parsed=contract.parse_output(record['raw'],row)
            except (ValueError,TypeError,KeyError):
                if record['status']!='failed' or record['mentions']:raise
            else:
                if record['status']!='done' or record['mentions']!=parsed:raise ValueError('Parser changed')
            ordered.append(record)
    if len(ordered)!=len(records):raise ValueError('Unexpected source cohort')
    return catalog,ordered


def website_records(catalog):
    products={p['id']:p for p in catalog['products']};result=[]
    path=ROOT/'storefront/store.sqlite3'
    if not path.exists():return []
    with sqlite3.connect('file:'+str(path).replace('\\','/')+'?mode=ro',uri=True)as connection:
        for rid,pid,text,status,raw in connection.execute(
            'SELECT id,product_id,text,analysis_status,analysis_result FROM store_review ORDER BY created_at,id'):
            if status!='done' or pid not in products:continue
            row=dict(id='site-'+str(uuid.UUID(rid)),product_id=pid,text=text,
                     product_title=products[pid].get('source_title')or products[pid]['name'],product_type=products[pid]['collection'])
            record=json.loads(raw)
            if record.get('source_sha256')!=fingerprint(row)or record.get('model_sha256')!=json.loads((ROOT/'models/model57/manifest.json').read_text())['adapter_files']['adapter_model.safetensors']:
                continue
            if record['id']!=row['id']or record['source_text']!=text:continue
            if contract.parse_output(record['raw'],row)!=record['mentions']:raise ValueError('Invalid website source')
            result.append(record)
    return result


def controls(config,data):
    spec=json.loads((ROOT/'tests/fixtures/dynamic_category_cases.json').read_text(encoding='utf-8'))
    records=read_jsonl(ROOT/'outputs/dynamic_category_validation/control_predictions.jsonl')
    lookup={r['id']:r for r in records};registry=SemanticRegistry(data['vectors'],config['threshold'],config['margin'])
    assignments={};steps=[];counts=Counter()
    for case in spec['cases']:
        record=lookup[case['id']]
        if record['source_text']!=case['text']:raise ValueError('Control source changed')
        parsed=contract.parse_output(record['raw'],dict(text=case['text']))
        if parsed!=record['mentions']:raise ValueError('Control parsing changed')
        before={g['id']for g in registry.groups};current=[]
        for m in record['mentions']:
            if m['target']=='current':current.append(registry.add(m['property_name'],[m['dimension']]))
        after={g['id']for g in registry.groups}
        assignments[case['id']]=current[0]['group_id']if len(current)==1 else None
        steps.append(dict(id=case['id'],expected_new=case['expected_new'],observed_new=bool(after-before),
                          novelty_correct=bool(after-before)==case['expected_new'],groups=len(after),prior_groups_preserved=before<=after))
    relevant=[c for c in spec['cases']if c['concept']is not None]
    for a,b in combinations(relevant,2):
        expected=a['concept']==b['concept'];found=assignments[a['id']]is not None and assignments[a['id']]==assignments[b['id']]
        counts['tp'if expected and found else'fp'if found else'fn'if expected else'tn']+=1
    return dict(role=spec['role'],cases=len(spec['cases']),actual_groups=len(registry.groups),
                expected_groups=len({c['concept']for c in relevant}),
                novelty_passed=sum(s['novelty_correct']for s in steps),
                preservation_passed=sum(s['prior_groups_preserved']for s in steps),
                pairwise=metrics(**{k:counts[k]for k in ['tp','fp','fn','tn']}),steps=steps,state=registry.state())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--publish',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    protected=[ROOT/'models/model57/adapter_model.safetensors',ROOT/'models/model57/manifest.json',ROOT/'models/active.json',
               ROOT/'storefront/catalog.json',ROOT/'storefront/analysis/model57.json']
    hashes={str(p):digest(p)for p in protected}
    config=json.loads(CONFIG.read_text(encoding='utf-8'))
    calibration=json.loads((ROOT/'tests/fixtures/semantic_calibration.json').read_text(encoding='utf-8'))
    candidates=[]
    for file,model_id in [('embeddings.json','intfloat/multilingual-e5-base'),
                          ('mpnet_embeddings.json','sentence-transformers/all-mpnet-base-v2')]:
        if not (OUT/file).exists():
            update_cache([name for label in ['positive','negative']for pair in calibration[label]for name in pair],
                         OUT/file,encoder=PropertyEncoder(model_id=model_id))
        data=json.loads((OUT/file).read_text(encoding='utf-8'))
        scores=[dict(threshold=i/1000,**pairs(calibration,data,i/1000)['metrics'])for i in range(500,991,5)]
        best=max(scores,key=lambda row:(row['f1'],row['threshold']))
        candidates.append(dict(model=data['model'],best=best,grid=scores))
    selected=max(candidates,key=lambda row:(row['best']['f1'],row['best']['precision'],row['model']))
    if selected['model']!=config['encoder']or selected['best']['threshold']!=config['threshold']:
        raise ValueError('Frozen configuration does not match the declared calibration selection')
    save_json(OUT/'calibration_report.json',dict(role=calibration['role'],candidates=candidates,
              selected=selected['model'],config_sha256=digest(CONFIG),fixture_sha256=digest(ROOT/config['calibration'])))
    catalog,records=load_catalog_records();local=website_records(catalog)
    holdout=json.loads((ROOT/'tests/fixtures/semantic_holdout.json').read_text(encoding='utf-8'))
    calibration_names={normalize_name(v)for label in ['positive','negative']for pair in calibration[label]for v in pair}
    held_names={normalize_name(v)for label in ['positive','negative']for pair in holdout[label]for v in pair}
    if calibration_names & held_names:raise ValueError('Calibration and held-out names overlap')
    control_records=read_jsonl(ROOT/'outputs/dynamic_category_validation/control_predictions.jsonl')
    names={m['property_name']for r in records+local+control_records for m in r['mentions']if m['target']=='current'}|held_names
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(OUT/'mpnet_embeddings.json',CACHE)
    data=update_cache(names,CACHE)
    if data['model']!=config['encoder']or data['revision']!=config['revision']:
        raise ValueError('Evaluation cache uses the wrong semantic encoder')
    held=pairs(holdout,data,config['threshold'])
    held.update(role=holdout['role'],measured_component='Encoder cosine threshold only; no dimension/component/facet guards',
                fixture_sha256=digest(ROOT/'tests/fixtures/semantic_holdout.json'),
                exact_baseline=metrics(0,0,len(holdout['positive']),len(holdout['negative'])))
    save_json(OUT/'heldout_report.json',held)
    control=controls(config,data);save_json(OUT/'control_report.json',control)
    by={};profiles={};results=[]
    for record in records:by.setdefault(record['product_id'],[]).append(record)
    for product in catalog['products']:
        registry=SemanticRegistry(data['vectors'],config['threshold'],config['margin']);state=None;events=[]
        for index,record in enumerate(by[product['id']]):
            before={g['id']for g in registry.groups}
            for m in record['mentions']:
                if m['target']=='current':registry.add(m['property_name'],[m['dimension']])
            if not before<={g['id']for g in registry.groups}:raise AssertionError('Group identity lost')
            prefix=dict(product,reviews=product['reviews'][:index+1])
            state=aggregate(prefix,[record],base=state)
            semantic=apply_semantic_groups(state,registry.state())
            if semantic['semantic_grouping']['pending_names']:raise AssertionError('Missing registry aliases')
            events.append(dict(step=index+1,exact_groups=len(state['all_topics']),semantic_groups=len(semantic['all_topics'])))
        batch=aggregate(product,by[product['id']]);mapped=apply_semantic_groups(batch,registry.state())
        compare_keys=['coverage','review_votes','all_topics','topics','status','semantic_grouping']
        differences=[k for k in compare_keys if mapped[k]!=semantic[k]]
        if differences:raise AssertionError('Incremental and batch profiles differ: '+product['id']+' '+str(differences))
        if mapped['review_votes']!=batch['review_votes']or mapped['coverage']!=batch['coverage']:
            raise AssertionError('Source coverage or overall votes changed')
        texts={r['id']:r['text']for r in product['reviews']}
        for topic in mapped['all_topics']:
            for e in topic['evidence']:
                if texts[e['review_id']][e['start']:e['end']]!=e['quote']:raise AssertionError('Evidence changed')
        profiles[product['id']]=mapped
        results.append(dict(product_id=product['id'],slug=product['slug'],reviews=len(by[product['id']]),
            exact_groups=len(batch['all_topics']),semantic_groups=len(mapped['all_topics']),batch_equivalent=True,
            merges=[dict(name=t['name'],aliases=t['aliases'],reviews=t['review_count'])for t in mapped['all_topics']if len(t['aliases'])>1],events=events))
    save_json(OUT/'catalog_profiles.json',profiles)
    destination=DESTINATION if args.publish else OUT/'candidate_registry.json'
    publication=update_registry(records+local,destination=destination,reset=True)
    save_json(OUT/'registry_events.json',publication.pop('events'))
    old_control=json.loads((ROOT/'outputs/dynamic_category_validation/control_report.json').read_text(encoding='utf-8'))
    report=dict(config=config,calibration_selected_model=selected['model'],heldout=held['metrics'],
        heldout_measured_component=held['measured_component'],
        heldout_exact=held['exact_baseline'],control=dict(exact_groups=old_control['actual_property_groups'],semantic_groups=control['actual_groups'],
          exact_novelty_passed=old_control['novelty_checks_passed'],semantic_novelty_passed=control['novelty_passed'],
          exact_pairwise=old_control['pairwise_grouping'],semantic_pairwise=control['pairwise']),
        catalog=dict(products=len(results),reviews=len(records),website_reviews=len(local),
          exact_groups=sum(p['exact_groups']for p in results),semantic_groups=sum(p['semantic_groups']for p in results),
          batch_equivalent_products=sum(p['batch_equivalent']for p in results),product_results=results),
        publication=publication,scope='Authored pair tests and cached extraction replay; no claim of independent end-to-end accuracy',
        sources=dict(calibration=digest(ROOT/config['calibration']),holdout=digest(ROOT/'tests/fixtures/semantic_holdout.json'),
                     embeddings=digest(CACHE),config=digest(CONFIG)))
    if any(digest(Path(p))!=h for p,h in hashes.items()):raise AssertionError('Protected production file changed')
    report['preserved']=hashes
    save_json(OUT/'comparison_report.json',report)
    print(json.dumps({k:v for k,v in report.items()if k not in ['catalog','preserved']},ensure_ascii=False,indent=2),flush=True)
    print('CATALOG',report['catalog']['products'],report['catalog']['reviews'],report['catalog']['exact_groups'],report['catalog']['semantic_groups'],flush=True)


if __name__=='__main__':main()
