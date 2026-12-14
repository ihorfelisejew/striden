"""Offline CPU embeddings for aspect names; never imported by the web process."""
from pathlib import Path
import json
import os

MODEL_ID = 'intfloat/multilingual-e5-base'
REVISION = 'd128750597153bb5987e10b1c3493a34e5a4502a'
ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    MODEL_ID: dict(revision=REVISION, prefix='query: '),
    'sentence-transformers/all-mpnet-base-v2': dict(
        revision='e8c3b32edf5434bc2275fc9bab85f82640a19130', prefix=''),
}


def normalize_name(name):
    return ' '.join(name.casefold().split())


class PropertyEncoder:
    def __init__(self, model_path=None, model_id=MODEL_ID):
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.torch = torch
        self.model_id = model_id
        options = MODELS[model_id]
        self.prefix = options['prefix']
        if model_path is None:
            # Resolve an already cached, pinned revision, without network access.
            from huggingface_hub import snapshot_download
            model_path = snapshot_download(model_id, revision=options['revision'], local_files_only=True)
        self.path = Path(model_path).resolve()
        self.revision = self.path.name
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.path), local_files_only=True).cpu().eval()

    def encode(self, names, batch_size=24):
        names = list(dict.fromkeys(normalize_name(n) for n in names))
        output = {}
        for offset in range(0, len(names), batch_size):
            batch_names = names[offset:offset + batch_size]
            batch = self.tokenizer([self.prefix + n for n in batch_names],
                                   padding=True, truncation=False, return_tensors='pt')
            if batch['input_ids'].shape[1] > 512:
                raise ValueError('Aspect name exceeds the embedding context')
            with self.torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).bool()
                vectors = hidden.masked_fill(~mask, 0).sum(1) / mask.sum(1)
                vectors = self.torch.nn.functional.normalize(vectors, p=2, dim=1)
            output.update(zip(batch_names, vectors.tolist()))
        return output


def update_cache(names, path, encoder=None):
    from absa.io import save_json
    path = Path(path)
    data = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    if data and (data.get('model') not in MODELS or data.get('prefix') != MODELS[data['model']]['prefix']):
        raise ValueError('Incompatible semantic embedding cache')
    vectors = dict(data['vectors']) if data else {}
    missing = sorted({normalize_name(n) for n in names} - vectors.keys())
    if missing:
        encoder = encoder or PropertyEncoder(model_id=data['model'] if data else MODEL_ID)
        if data and data['model'] != encoder.model_id:
            raise ValueError('Embedding model changed; rebuild the cache')
        if data and data['revision'] != encoder.revision:
            raise ValueError('Embedding revision changed; rebuild the cache')
        vectors.update(encoder.encode(missing))
        data = dict(schema_version=1, model=encoder.model_id, revision=encoder.revision,
                    prefix=encoder.prefix, pooling='attention-mask mean; L2 normalization',
                    dimensions=768, vectors=vectors)
        save_json(path, data)
    return data
