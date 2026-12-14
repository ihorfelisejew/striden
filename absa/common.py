"""Shared format for OASIS supervision, evaluation and live inference."""
import json
import re
import unicodedata
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SYSTEM = (
    "Extract all opinions about the reviewed product. Return only a JSON array. "
    'Each object must have "aspect" (a product property), "opinions" (a list of '
    'verbatim excerpts from the review) and "sentiment" ("positive", "negative" '
    'or "neutral"). For an implied aspect, give its specific name. Use '
    '"#satisfaction" for overall satisfaction without a specific property. '
    "Group excerpts for the same aspect and sentiment. Use [] if there are none."
)


def messages(review, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": review}]


def adapter_system(adapter):
    path = Path(adapter) / "task_config.json"
    if not path.exists():
        return SYSTEM
    data = json.loads(path.read_text(encoding="utf-8"))
    system = data["system"]
    if not isinstance(system, str) or not system.strip():
        raise ValueError(f"Invalid system prompt in {path}")
    return system


def adapter_base_options(adapter):
    """Resolve the actual base of a saved adapter, including a pinned local cache."""
    adapter = Path(adapter)
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base = config["base_model_name_or_path"]
    task_path = adapter / "task_config.json"
    task = json.loads(task_path.read_text(encoding="utf-8")) if task_path.exists() else {}
    if task.get("base_model", base) != base:
        raise ValueError("Adapter and task configuration disagree about the base model")
    result = {"base_model": base}
    for key in ("cache_dir", "revision"):
        if task.get(key):
            result[key] = task[key]
    return result


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def parse_prediction(raw, review, *, require_verbatim=True):
    triples = json.loads(raw)
    if not isinstance(triples, list):
        raise ValueError("Expected a JSON array")
    source = normalized(review)
    for triple in triples:
        if not isinstance(triple, dict):
            raise ValueError("Expected an aspect object")
        aspect = triple.get("aspect")
        opinions = triple.get("opinions")
        if not isinstance(aspect, str) or not aspect.strip():
            raise ValueError("Missing aspect")
        if triple.get("sentiment") not in ("positive", "negative", "neutral"):
            raise ValueError("Invalid sentiment")
        if not isinstance(opinions, list) or not opinions or any(
            not isinstance(opinion, str) or not normalized(opinion)
            or (require_verbatim and normalized(opinion) not in source) for opinion in opinions
        ):
            raise ValueError("Opinion excerpts must appear in the review")
    return triples


def predict(model, tokenizer, reviews, max_new_tokens=384, system=None):
    import torch

    system = system if system is not None else getattr(model, "_absa_system", SYSTEM)
    prompts = [tokenizer.apply_chat_template(messages(review, system), tokenize=False,
                                             add_generation_prompt=True) for review in reviews]
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, padding=True, add_special_tokens=False,
                      return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**batch, do_sample=False, max_new_tokens=max_new_tokens,
                                   pad_token_id=tokenizer.pad_token_id, use_cache=True)
    return tokenizer.batch_decode(generated[:, batch.input_ids.shape[1]:], skip_special_tokens=True)


def aspect_key(term):
    return " ".join(re.findall(r"[\w’'’-]+", normalized(term)))
