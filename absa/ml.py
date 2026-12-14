"""Verified local Qwen NF4 loader and supervised-response tokenizer."""
import json
from collections.abc import Mapping
from absa.common import BASE_MODEL,SYSTEM,messages

def load_base(base_model=BASE_MODEL, cache_dir=None, revision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is unavailable. Use the krm_library kernel with CUDA-enabled PyTorch.")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    import bitsandbytes as bnb
    print(f"GPU={torch.cuda.get_device_name()} torch={torch.__version__} "
          f"CUDA={torch.version.cuda} bitsandbytes={bnb.__version__}", flush=True)
    try:
        probe = torch.randn(64, 64, device="cuda", dtype=dtype)
        quantized, state = bnb.functional.quantize_4bit(probe, quant_type="nf4",
                                                       compress_statistics=True)
        restored = bnb.functional.dequantize_4bit(quantized, state)
        if not torch.isfinite(restored).all().item():
            raise RuntimeError("NF4 probe produced non-finite values")
        del probe, quantized, state, restored
    except (AttributeError, RuntimeError, OSError) as error:
        raise RuntimeError(
            "CUDA NF4 quantization failed before loading Qwen. "
            "Check python -m bitsandbytes for CUDA library diagnostics."
        ) from error
    source_options = {k: v for k, v in {"cache_dir": cache_dir, "revision": revision}.items() if v is not None}
    source_options['local_files_only']=True
    tokenizer = AutoTokenizer.from_pretrained(base_model, **source_options)
    model = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=dtype, device_map={"": 0}, **source_options,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
    )
    model.config.use_cache = False
    return model, tokenizer, dtype


def encode_training(rows, tokenizer, max_length, system=SYSTEM):
    encoded, excluded = [], []
    for row in rows:
        prompt = tokenizer.apply_chat_template(messages(row["review_text"], system), tokenize=True,
                                               add_generation_prompt=True)
        if isinstance(prompt, Mapping):
            prompt = prompt["input_ids"]
        answer = tokenizer(json.dumps(row["triples"], ensure_ascii=False, separators=(",", ":"))
                           + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
        length = len(prompt) + len(answer)
        if length > max_length:
            excluded.append({"id": row["id"], "tokens": length, "reason": "exceeds_max_length"})
            continue
        encoded.append({"input_ids": prompt + answer, "labels": [-100] * len(prompt) + answer})
    if not encoded:
        raise ValueError(f"No training examples fit max_length={max_length}.")
    return encoded, {"input_rows": len(rows), "retained_rows": len(encoded),
                     "max_length": max_length, "excluded": excluded}

