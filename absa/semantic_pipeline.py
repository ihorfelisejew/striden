"""Prepare source-bound semantic registries outside the Django request process."""
from contextlib import contextmanager
from pathlib import Path
import json
import os

from absa.config import ROOT
from absa.io import digest, save_json
from absa.core.contracts import fingerprint
from absa.semantic_embeddings import PropertyEncoder, update_cache
from storefront.store.semantic_grouping import SemanticRegistry, normalize_name

CONFIG = ROOT / 'configs/semantic_grouping.json'
CACHE = ROOT / 'models/semantic/embeddings.json'
DESTINATION = ROOT / 'storefront/analysis/semantic_groups.json'


def configuration():
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    manifest = json.loads((ROOT/'models/model57/manifest.json').read_text(encoding='utf-8'))
    identity = dict(encoder=config['encoder'], revision=config['revision'],
                    threshold=config['threshold'], margin=config['margin'], algorithm=config['algorithm'],
                    config_sha256=digest(CONFIG),
                    model_sha256=manifest['adapter_files']['adapter_model.safetensors'],
                    registry_code_sha256=digest(ROOT/'storefront/store/semantic_grouping.py'))
    return config, identity


@contextmanager
def registry_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b'0'); stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def update_registry(records, *, destination=DESTINATION, cache_path=CACHE, reset=False):
    config, identity = configuration()
    destination = Path(destination)
    records = list(records)
    with registry_lock(destination.with_suffix('.lock')):
        previous = json.loads(destination.read_text(encoding='utf-8')) if destination.exists() and not reset else None
        if previous and previous['identity'] != identity:
            raise ValueError('Semantic configuration changed: rebuild registry explicitly')
        names = {m['property_name'] for row in records if row['status']=='done'
                 for m in row['mentions'] if m['target']=='current'}
        names.update(member for state in (previous or {}).get('products', {}).values()
                     for group in state['groups'] for member in group['members'])
        data = json.loads(Path(cache_path).read_text(encoding='utf-8')) if Path(cache_path).exists() else None
        missing = {normalize_name(n) for n in names} - (data or {}).get('vectors', {}).keys()
        if missing:
            data = update_cache(names, cache_path, encoder=PropertyEncoder(model_id=config['encoder']))
        if data and (data['model'] != config['encoder'] or data['revision'] != config['revision']):
            raise ValueError('Incorrect semantic encoder cache')
        vectors = (data or {}).get('vectors', {})
        products = dict((previous or {}).get('products', {}))
        registries = {}
        events = []
        for row in records:
            if row['status'] != 'done':continue
            pid = row['product_id']
            if pid not in registries:
                registries[pid] = SemanticRegistry(vectors, config['threshold'], config['margin'], products.get(pid))
            registry = registries[pid]
            for mention in row['mentions']:
                if mention['target'] != 'current':continue
                event = registry.add(mention['property_name'], [mention['dimension']])
                events.append(dict(product_id=pid, review_id=row['id'], name=mention['property_name'], **event))
        for pid, registry in registries.items():products[pid] = registry.state()
        payload = dict(schema_version=1, identity=identity, products=products)
        save_json(destination, payload)
        return dict(path=str(destination), products=len(products),
                    groups=sum(len(p['groups']) for p in products.values()),
                    events=events, identity=identity)
