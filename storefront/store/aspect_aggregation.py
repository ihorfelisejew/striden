"""Pure source-bound aggregation for batch and website review results."""
from collections import defaultdict
import hashlib
import json


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()


def aggregate(product,records,base=None):
    """Counts are distinct reviews per property/sentiment, never star ratings."""
    groups={};done=base['coverage']['analyzed'] if base else 0
    overall_votes=defaultdict(set,{rid:set(tones) for rid,tones in (base or {}).get('review_votes',{}).items()})
    for topic in (base or {}).get('all_topics',[]):
        key=' '.join(topic['name'].casefold().split())
        votes=topic['review_votes']
        groups[key]=dict(name=topic['name'],dimensions=set(topic.get('dimensions') or [topic['dimension']]),
            votes={tone:{rid for rid,tones in votes.items() if tone in tones} for tone in ('positive','negative','neutral')},
            evidence=[dict(e) for e in topic['evidence']])
    reviews={r['id']:r for r in product['reviews']}
    for record in records:
        if record['status']!='done':continue
        done+=1
        for mention in record['mentions']:
            if mention['target']!='current':continue
            overall_votes[record['id']].add(mention['sentiment'])
            # Exact property names are the displayed aspects. Inconsistent model
            # dimensions must not split the same named property into hidden rows.
            key=' '.join(mention['property_name'].casefold().split())
            group=groups.setdefault(key,dict(name=mention['property_name'],dimensions=set(),
                votes={s:set() for s in ('positive','negative','neutral')},evidence=[]))
            group['dimensions'].add(mention['dimension'])
            group['votes'][mention['sentiment']].add(record['id'])
            evidence=dict(review_id=record['id'],quote=mention['evidence_quote'],sentiment=mention['sentiment'],
                start=mention['start'],end=mention['end'])
            if evidence not in group['evidence']:group['evidence'].append(evidence)
    topics=[]
    for group in groups.values():
        unique=set().union(*group['votes'].values())
        votes={rid:sorted(s for s,ids in group['votes'].items() if rid in ids) for rid in sorted(unique)}
        # Keep negative evidence even if positives appeared first in the stream.
        evidence=sorted(group['evidence'],key=lambda e:(e['sentiment']!='negative',e['review_id'],e['start']))
        dimensions=sorted(group['dimensions'])
        topics.append(dict(name=group['name'],dimension=dimensions[0] if len(dimensions)==1 else None,
            dimensions=dimensions,review_count=len(unique),review_votes=votes,
            sentiments={s:len(ids) for s,ids in group['votes'].items()},evidence=evidence[:3]))
    topics.sort(key=lambda x:(-x['review_count'],x['name'].casefold()))
    result=dict(product_id=product['id'],source_sha256=base['source_sha256'] if base else fingerprint(product),
        coverage=dict(total=len(product['reviews']),processed=len(records)+(base['coverage']['processed'] if base else 0),analyzed=done,
            failed=sum(r['status']!='done' for r in records)+(base['coverage']['failed'] if base else 0)),
        review_votes={rid:sorted(tones) for rid,tones in sorted(overall_votes.items())},
        all_topics=topics,topics=topics[:5],status='complete' if len(records)+(base['coverage']['processed'] if base else 0)==len(reviews) else 'partial')
    return result


