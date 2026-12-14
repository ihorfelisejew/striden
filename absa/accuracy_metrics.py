"""Frozen-reference end-to-end metrics. No semantic judge model or label tuning."""
from collections import Counter,defaultdict
from itertools import combinations
import random
import re
import unicodedata


def name(text):
    return ' '.join(re.findall(r'[\w#]+',unicodedata.normalize('NFKC',text).casefold().replace('_',' ')))


class AliasMap:
    def __init__(self,groups):
        self.parents={};self.rank={}
        def root(x):
            self.parents.setdefault(x,x)
            while self.parents[x]!=x:x=self.parents[x]
            return x
        for i,(canonical,aliases) in enumerate(groups.items()):
            canonical=name(canonical);self.rank.setdefault(canonical,i)
            for item in [canonical,*aliases]:
                item=name(item);a,b=root(canonical),root(item)
                if a!=b:self.parents[b]=a
        components=defaultdict(list)
        for x in self.parents:components[root(x)].append(x)
        self.mapping={}
        for values in components.values():
            preferred=min(values,key=lambda x:(self.rank.get(x,10**6),x))
            self.mapping.update({x:preferred for x in values})
    def __call__(self,text):return self.mapping.get(name(text),name(text))


def counts(tp=0,fp=0,fn=0):
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.,
            'recall':tp/(tp+fn) if tp+fn else 0.,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.}


def iou(a,b):
    intersection=max(0,min(a['end'],b['end'])-max(a['start'],b['start']))
    union=max(a['end'],b['end'])-min(a['start'],b['start'])
    return intersection/union if union else 0.


def match(gold,pred,compatible=lambda a,b:True):
    """Maximum-cardinality bipartite span matching, not greedy many-to-one."""
    edges={i:sorted([j for j,p in enumerate(pred) if compatible(g,p) and iou(g,p)>=.5],
                     key=lambda j:(-iou(g,pred[j]),j)) for i,g in enumerate(gold)}
    owner={}
    def visit(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or visit(owner[j],seen):owner[j]=i;return True
        return False
    for i in sorted(edges,key=lambda i:(len(edges[i]),i)):visit(i,set())
    return [(i,j) for j,i in sorted(owner.items())]


def current(items,canonical):
    return [m for m in items if m.get('target','current')=='current' and canonical(m['aspect'])!='#satisfaction']


def row_metrics(gold,pred,canonical):
    g=current(gold,canonical);p=current(pred,canonical)
    pairs_gold={(canonical(m['aspect']),m['sentiment']) for m in g}
    pairs_pred={(canonical(m['aspect']),m['sentiment']) for m in p}
    pair=counts(len(pairs_gold & pairs_pred),len(pairs_pred-pairs_gold),len(pairs_gold-pairs_pred))
    aspect_g={x[0] for x in pairs_gold};aspect_p={x[0] for x in pairs_pred}
    aspect=counts(len(aspect_g & aspect_p),len(aspect_p-aspect_g),len(aspect_g-aspect_p))
    compatible=lambda a,b:canonical(a['aspect'])==canonical(b['aspect']) and a['sentiment']==b['sentiment']
    joint=match(g,p,compatible)
    return {'aspect':aspect,'aspect_sentiment':pair,'joint_evidence':counts(len(joint),len(p)-len(joint),len(g)-len(joint))}


def aggregate(rows,key):return counts(**{k:sum(r[key][k] for r in rows) for k in ('tp','fp','fn')})


def sentiment_index(values):
    votes=defaultdict(set)
    for rid,sentiment in values:votes[rid].add(sentiment)
    c=Counter('mixed' if {'positive','negative'}<=s else 'positive' if 'positive' in s else 'negative' if 'negative' in s else 'neutral' for s in votes.values())
    if not votes:return None
    value=1+4*(c['positive']+.5*(c['mixed']+c['neutral']))/len(votes)
    return 5. if c['positive']==len(votes) else min(4.99,round(value,2))


def bootstrap(per_product,key,iterations=1000):
    if not per_product:return None
    rng=random.Random(45);values=[];items=list(per_product.values())
    for _ in range(iterations):
        sample=[rng.choice(items) for _ in items]
        values.append(counts(**{k:sum(r[key][k] for r in sample) for k in ('tp','fp','fn')})['f1'])
    values.sort()
    return {'low':values[int(.025*(len(values)-1))],'high':values[int(.975*(len(values)-1))],
            'method':'95% product-cluster bootstrap; sampling uncertainty, not annotation validity','resamples':iterations}


def evaluate(sources,reference,predictions,profiles,aliases):
    canonical=AliasMap(aliases);by_id={(r['parent_asin'],str(r['id'])):r for r in reference}
    pred_by_id={(r['parent_asin'],str(r['id'])):r for r in predictions}
    if len(by_id)!=len(reference) or len(pred_by_id)!=len(predictions):raise ValueError('Duplicate evaluation records')
    if set(by_id)!={(r['parent_asin'],str(r['id'])) for r in sources}:raise ValueError('Reference/source cohort mismatch')
    if set(pred_by_id)!=set(by_id):raise ValueError('Missing predictions must be represented as failed rows, not omitted')
    metrics=[];strict=[];by_product=defaultdict(list);by_group=defaultdict(list);unambiguous=[];errors=[]
    sentiment=[];scope=[];scope_gold=0;group_items=defaultdict(list);gold_scores=defaultdict(list);literal=0;proposed=0
    for source in sources:
        key=(source['parent_asin'],str(source['id']));ref=by_id[key];out=pred_by_id[key]
        pred=out['mentions'] if out['status'] in {'done','no_aspects'} else []
        for m in pred:
            proposed+=1;literal+=source['review_text'][m['start']:m['end']]==m['quote']
        value=row_metrics(ref['mentions'],pred,canonical);metrics.append(value)
        strict.append(row_metrics(ref['mentions'],pred,name));by_product[key[0]].append(value);by_group[source['equipment_group']].append(value)
        if not ref['annotation_uncertain']:unambiguous.append(value)
        g=current(ref['mentions'],canonical);p=current(pred,canonical)
        for i,j in match(g,p,lambda a,b:canonical(a['aspect'])==canonical(b['aspect'])):
            sentiment.append((g[i]['sentiment'],p[j]['sentiment']))
        aligned=dict(match(g,p))
        for i,m in enumerate(g):
            group_items[key[0]].append({'rid':key[1],'gold':canonical(m['aspect']),
                'pred':p[aligned[i]].get('category_id') if i in aligned else None})
            gold_scores[key[0],canonical(m['aspect'])].append((key[1],m['sentiment']))
        # Scope accuracy is conditional on an aligned proposed occurrence.
        unique={(m['start'],m['end'],m['target']):m for m in ref['mentions'] if canonical(m['aspect'])!='#satisfaction'}
        sg=list(unique.values());sp=out.get('scope_occurrences',[])
        scope_gold+=len(sg)
        scope.extend((sg[i]['target'],sp[j]['target']) for i,j in match(sg,sp))
        if value['aspect_sentiment']['fp'] or value['aspect_sentiment']['fn'] or out['status']=='failed':
            errors.append({'id':key[1],'product_id':key[0],'title':source['product_title'],'source':source['review_text'],
                'reference':ref['mentions'],'prediction':pred,'status':out['status'],'error':out.get('error'),'metrics':value,
                'reference_uncertain':ref['annotation_uncertain']})
    group_tp=group_fp=group_fn=group_covered=group_total=0
    for items in group_items.values():
        group_total+=len(items);group_covered+=sum(x['pred'] is not None for x in items)
        for a,b in combinations(items,2):
            if a['rid']==b['rid']:continue
            same_gold=a['gold']==b['gold'];same_pred=a['pred'] is not None and a['pred']==b['pred']
            group_tp+=same_gold and same_pred;group_fp+=not same_gold and same_pred;group_fn+=same_gold and not same_pred
    topic_predictions=defaultdict(list);conclusions=0
    for profile in profiles:
        for a in profile['aspects']:
            if canonical(a['name'])=='#satisfaction':continue
            topic_predictions[profile['product_id'],canonical(a['name'])].append(a)
            conclusions+=bool(a.get('conclusion_en'))
    score_diffs=[];score_matches=[]
    for key,values in gold_scores.items():
        topics=topic_predictions.get(key,[])
        if len(topics)!=1:continue
        expected=sentiment_index(values);actual=topics[0]['score'];score_diffs.append(abs(actual-expected))
        score_matches.append({'product_id':key[0],'aspect':key[1],'reference':expected,'predicted':actual,'absolute_error':abs(actual-expected)})
    product_metrics={pid:{k:aggregate(values,k) for k in ('aspect','aspect_sentiment','joint_evidence')} for pid,values in by_product.items()}
    confusion=lambda values,labels:{a:{b:sum(x==a and y==b for x,y in values) for b in labels} for a in labels}
    report={'reference_type':'Source-first AI reference, not independent human gold','reviews':len(sources),'products':len(by_product),
        'statuses':dict(Counter(r['status'] for r in predictions)),
        'metrics':{k:aggregate(metrics,k) for k in ('aspect','aspect_sentiment','joint_evidence')},
        'exact_names_no_aliases':{k:aggregate(strict,k) for k in ('aspect','aspect_sentiment','joint_evidence')},
        'f1_intervals':{k:bootstrap(product_metrics,k) for k in ('aspect_sentiment','joint_evidence')},
        'unambiguous_sensitivity':{'reviews':len(unambiguous),'metrics':{k:aggregate(unambiguous,k) for k in ('aspect','aspect_sentiment','joint_evidence')}},
        'by_equipment_group':{g:{'reviews':len(v),'metrics':{k:aggregate(v,k) for k in ('aspect','aspect_sentiment','joint_evidence')}} for g,v in by_group.items()},
        'conditional_sentiment':{'accuracy':sum(a==b for a,b in sentiment)/len(sentiment) if sentiment else None,'matched':len(sentiment),
            'gold_mentions':group_total,'confusion':confusion(sentiment,['positive','negative','neutral']),
            'meaning':'Conditional on correctly named property and overlapping evidence; not end-to-end accuracy'},
        'conditional_product_scope':{'accuracy':sum(a==b for a,b in scope)/len(scope) if scope else None,'matched':len(scope),
            'gold_occurrences':scope_gold,
            'confusion':confusion(scope,['current','other','unclear']),'meaning':'Only annotated occurrences aligned to a proposed span; missing spans penalized by end-to-end recall'},
        'grouping':{**counts(group_tp,group_fp,group_fn),'gold_mentions_matched':group_covered,'gold_mentions':group_total,
            'meaning':'Cross-review pairs within each product; missing gold pairs count as FN; unmatched hallucinations covered by main metrics'},
        'topic_scores':{'mae':sum(score_diffs)/len(score_diffs) if score_diffs else None,'matched_topics':len(score_diffs),
            'gold_topics':len(gold_scores),'comparison':score_matches,'meaning':'Matched, uniquely named topics only; report coverage alongside MAE'},
        'technical_grounding':{'exact_source_mentions':literal,'predicted_mentions':proposed,'rate':literal/proposed if proposed else None,
            'nonempty_conclusions':conclusions,'semantic_conclusion_accuracy_measured':False},
        'review_errors':len(errors),'by_product':product_metrics,
        'limits':['AI labels can be wrong; CI does not cover reference bias','Aliases and annotation granularity were frozen before inference',
                  'Evidence metric uses strict span IoU>=0.5; valid alternative boundaries can be penalized',
                  'Aspect/polarity pair F1 alone does not certify correct evidence or referent; also inspect joint F1 and scope',
                  'Short/medium reviews; five reviews/product; no guarantee for all future products','No training or activation in this notebook']}
    return report,errors
