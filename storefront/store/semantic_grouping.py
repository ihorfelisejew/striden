"""Incremental complete-link aspect clustering and rendering, with no ML imports."""
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re


def normalize_name(name):
    return ' '.join(name.casefold().split())


def cosine(a, b):
    if len(a) != len(b) or not a:
        raise ValueError('Embedding dimensions differ')
    if not all(math.isfinite(x) for x in (*a, *b)):
        raise ValueError('Non-finite embedding')
    norm = math.sqrt(sum(x*x for x in a) * sum(x*x for x in b))
    if norm <= 0:
        raise ValueError('Zero embedding')
    return max(-1.0, min(1.0, sum(x*y for x, y in zip(a, b)) / norm))


# These are incompatibility constraints, not a replacement synonym-to-group map.
# Embeddings still decide whether compatible, differently named properties merge.
FACETS = {
    'dimensions': {
        'length': r'\blength\b', 'width': r'\bwidth\b', 'diameter': r'\bdiameter\b',
        'thickness': r'\bthickness\b', 'height': r'\bheight\b', 'flatness': r'\bflatness\b',
        'opening': r'\bopening\b', 'overall_size': r'\bsize\b'},
    'delivery': {'timing':r'\b(?:speed|timeliness|time|fast|slow)\b',
                 'condition':r'\b(?:condition|damage|damaged|protection)\b'},
    'sport_performance': {'bounce':r'\bbounce\b','flight':r'\bflight\b',
                          'spin':r'\bspin\b','control':r'\bcontrol\b','consistency':r'\bconsistency\b'},
    'exercise_performance': {
        'effectiveness':r'\b(?:effectiveness|performance)\b',
        'intensity':r'\bintensity\b', 'resistance':r'\bresistance\b',
        'range_motion':r'\b(?:motion|movement)\b', 'whole_body':r'\bfull body\b'},
    'operation_usability': {'alignment':r'\balignment\b'},
    'package_contents': {'completeness':r'\b(?:completeness|contents)\b',
                         'clarity':r'\bclarity\b','organization':r'\borganization\b',
                         'convenience':r'\bconvenience\b','usefulness':r'\busefulness\b'},
    'color': {'preference':r'\bpreference\b','options':r'\b(?:variety|selection|options)\b'},
    'activity_suitability': {'versatility':r'\b(?:versatility|variety)\b','suitability':r'\bsuitability\b'},
    'odor_taste': {'transfer':r'\btransfer\b'},
}
COMPONENTS = {
    'seat':r'\b(?:seat|seating|sitting|saddle)\b', 'handle':r'\bhandles?\b',
    'motor':r'\bmotor\b','frame':r'\bframe\b','belt':r'\bbelt\b',
    'pedal':r'\bpedals?\b','spring':r'\bspring\b','zipper':r'\bzipper\b',
    'screen':r'\b(?:screen|display|monitor)\b','battery':r'\bbattery\b',
    'strap':r'\bstraps?\b','tool':r'\btools?\b',
}


def compatible_names(a, b, dimensions):
    """Preserve distinct measured axes, functions and explicit components."""
    for dimension in dimensions:
        rules = FACETS.get(dimension, {})
        left = {label for label, pattern in rules.items() if re.search(pattern, a)}
        right = {label for label, pattern in rules.items() if re.search(pattern, b)}
        if left != right and (left or right):
            return False
    left = {label for label, pattern in COMPONENTS.items() if re.search(pattern, a)}
    right = {label for label, pattern in COMPONENTS.items() if re.search(pattern, b)}
    if left and right and left != right:
        return False
    if set(dimensions).intersection({'durability','adjustability','package_contents'}) and left != right:
        return False
    # Explicit fine distinctions remain meaningful even if the coarse label
    # itself is inconsistent. Apply these guards to the names as well.
    for pattern in [r'\balignment\b',r'\b(?:height|tension|position)\b(?=.*\badjust)',
                    r'\b(?:abs|abdominal|leg|chest|back)\b',
                    r'\bpost[- ]exercise\b',r'\bunrolling\b',r'\brolling\b']:
        if bool(re.search(pattern,a)) != bool(re.search(pattern,b)):
            return False
    # A range of available resistance levels is different from an individual
    # level's strength and from the mechanism used to adjust it.
    if 'resistance' in a and 'resistance' in b:
        rules = {'range':r'\b(?:range|variety|options)\b',
                 'level':r'\b(?:level|levels|strength|intensity)\b',
                 'adjustment':r'\b(?:adjustment|adjustability)\b'}
        x={k for k,p in rules.items()if re.search(p,a)}
        y={k for k,p in rules.items()if re.search(p,b)}
        if x != y:return False
    return True


class SemanticRegistry:
    """Product-scoped online groups; existing assignments are never rewritten.

    A new alias must meet the threshold against every existing member, preventing
    a synonym chain from joining two endpoints with low semantic similarity.
    Exact aliases win even if the extractor changed its coarse dimension.
    """
    def __init__(self, vectors, threshold, margin=0.0, state=None):
        if not 0 < threshold <= 1 or not 0 <= margin < 1:
            raise ValueError('Invalid semantic thresholds')
        self.vectors = vectors
        self.threshold, self.margin = threshold, margin
        self.groups = deepcopy((state or {}).get('groups', []))
        self.aliases = {}
        for group in self.groups:
            for name in group['members']:
                if name in self.aliases:
                    raise ValueError('Alias belongs to multiple groups')
                self.aliases[name] = group['id']

    def add(self, name, dimensions=()):
        key = normalize_name(name)
        if not key:
            raise ValueError('Empty property name')
        dims = set(dimensions) - {None, 'new_property'}
        if key in self.aliases:
            group = next(g for g in self.groups if g['id'] == self.aliases[key])
            group['dimensions'] = sorted(set(group['dimensions']) | dims)
            return dict(group_id=group['id'], action='exact', similarity=1.0)
        if key not in self.vectors:
            raise ValueError('Missing semantic embedding: ' + key)
        candidates = []
        for group in self.groups:
            known = set(group['dimensions'])
            if dims and known and not dims.intersection(known):
                continue
            if not all(compatible_names(key, member, dims | known) for member in group['members']):
                continue
            score = min(cosine(self.vectors[key], self.vectors[member]) for member in group['members'])
            candidates.append((score, group['id'], group))
        candidates.sort(key=lambda row: (-row[0], row[1]))
        best = candidates[0] if candidates else None
        separation = best[0] - candidates[1][0] if len(candidates) > 1 else 1.0
        if best and best[0] >= self.threshold and separation >= self.margin:
            score, _, group = best
            group['members'].append(key)
            group['dimensions'] = sorted(set(group['dimensions']) | dims)
            action = 'semantic'
        else:
            group = dict(id='sg-' + sha256(key.encode()).hexdigest()[:20], name=name,
                         members=[key], dimensions=sorted(dims))
            self.groups.append(group)
            score = best[0] if best else None
            action = 'new'
        self.aliases[key] = group['id']
        return dict(group_id=group['id'], action=action, similarity=score)

    def state(self):
        return dict(groups=deepcopy(self.groups))


def apply_semantic_groups(profile, state, identity=None):
    """Merge review votes, never averages of precomputed aspect scores."""
    lookup = {member: group for group in state['groups'] for member in group['members']}
    merged = {}; missing = []
    for topic in profile.get('all_topics', profile['topics']):
        key = normalize_name(topic['name'])
        definition = lookup.get(key)
        if definition is None:
            missing.append(key)
            definition = dict(id='exact-' + key, name=topic['name'], members=[key])
        group = merged.setdefault(definition['id'], dict(name=definition['name'],
            group_id=definition['id'], aliases=[], dimensions=set(), review_votes={}, evidence=[]))
        group['aliases'].append(topic['name'])
        group['dimensions'].update(topic.get('dimensions') or [topic.get('dimension')])
        for rid, tones in topic.get('review_votes', {}).items():
            group['review_votes'].setdefault(rid, set()).update(tones)
        for evidence in topic['evidence']:
            if evidence not in group['evidence']:
                group['evidence'].append(dict(evidence))
    topics = []
    for group in merged.values():
        dimensions = sorted(v for v in group['dimensions'] if v is not None)
        votes = {rid: sorted(tones) for rid, tones in sorted(group['review_votes'].items())}
        group.update(dimensions=dimensions, dimension=dimensions[0] if len(dimensions) == 1 else None,
                     aliases=sorted(set(group['aliases']), key=normalize_name),
                     review_votes=votes, review_count=len(votes),
                     sentiments={tone: sum(tone in tones for tones in votes.values())
                                 for tone in ('positive', 'negative', 'neutral')},
                     evidence=sorted(group['evidence'], key=lambda e: (e['sentiment'] != 'negative', e['review_id'], e['start']))[:3])
        topics.append(group)
    topics.sort(key=lambda t: (-t['review_count'], normalize_name(t['name'])))
    return dict(profile, all_topics=topics, topics=topics[:5],
                semantic_grouping=dict(identity or {}, applied=True, pending_names=sorted(set(missing))))


@lru_cache(maxsize=2)
def _read_registry(path, modified, size):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 1:
        raise ValueError('Unsupported semantic registry')
    return data


def load_registry(path):
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    return _read_registry(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
