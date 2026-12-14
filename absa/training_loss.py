"""Compute the same causal loss using logits only at supervised positions."""


def response_loss(model, inputs, num_items_in_batch=None):
    import torch
    import torch.nn.functional as F

    labels = inputs["labels"]
    # Token at position t predicts label t+1; the final position has no target.
    targets = F.pad(labels[:, 1:], (0, 1), value=-100)
    positions = torch.nonzero((targets != -100).any(dim=0), as_tuple=True)[0]
    if not positions.numel():
        raise ValueError("Batch has no supervised response tokens")
    outputs = model(**{k: v for k, v in inputs.items() if k != "labels"},
                    logits_to_keep=positions)
    loss = F.cross_entropy(outputs.logits.float().reshape(-1, outputs.logits.shape[-1]),
                           targets[:, positions].reshape(-1), ignore_index=-100,
                           reduction="mean" if num_items_in_batch is None else "sum")
    if num_items_in_batch is not None:
        loss = loss / num_items_in_batch
    outputs.loss = loss
    return loss, outputs


def chunked_response_loss(model, inputs, num_items_in_batch=None, chunk_size=128, compute_dtype=None):
    import torch
    if inputs["input_ids"].device.type == "cuda":
        # Calling the decoder directly bypasses Accelerate's wrapper around
        # CausalLM.forward. Restore the same AMP context explicitly.
        dtype = compute_dtype or (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        with torch.autocast("cuda", dtype=dtype):
            return _chunked_response_loss(model, inputs, num_items_in_batch, chunk_size)
    return _chunked_response_loss(model, inputs, num_items_in_batch, chunk_size)


def _chunked_response_loss(model, inputs, num_items_in_batch=None, chunk_size=128):
    """Same Qwen causal objective, recomputing small vocabulary projections in backward."""
    from types import SimpleNamespace
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if base.config.model_type not in ("qwen2", "qwen3"):
        raise ValueError("Chunked response loss supports the verified Qwen2/Qwen3 architectures only")
    labels = inputs["labels"]
    targets = F.pad(labels[:, 1:], (0, 1), value=-100)
    mask = targets != -100
    if not mask.any():
        raise ValueError("Batch has no supervised response tokens")
    hidden = base.get_decoder()(**{k: v for k, v in inputs.items() if k != "labels"},
                                use_cache=False, return_dict=True).last_hidden_state
    hidden, targets = hidden[mask], targets[mask]
    head = base.get_output_embeddings()
    def projected_loss(states, gold):
        return F.cross_entropy(head(states).float(), gold, reduction="sum")
    parts = [checkpoint(projected_loss, hidden[i:i+chunk_size], targets[i:i+chunk_size],
                        use_reentrant=False)
             for i in range(0, len(targets), chunk_size)]
    denominator = len(targets) if num_items_in_batch is None else num_items_in_batch
    loss = torch.stack(parts).sum() / denominator
    return loss, SimpleNamespace(loss=loss, logits=None)


def prepare_frozen_io(model, dtype):
    """Restore frozen embedding/head tables to compute precision; keep LoRA/norms FP32."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if base.config.model_type not in ("qwen2", "qwen3"):
        raise ValueError("Frozen IO optimization is verified for Qwen2/Qwen3 only")
    tables = [base.get_input_embeddings(), base.get_output_embeddings()]
    for table in tables:
        if any(p.requires_grad or not p.is_floating_point() for p in table.parameters()):
            raise ValueError("IO tables must be frozen floating-point modules")
        table.to(dtype=dtype)
    # Outside autocast (generation), normalization can still emit FP32 states.
    head = tables[1]
    if not getattr(head, "_absa_input_cast", False):
        head.register_forward_pre_hook(lambda module, args: (args[0].to(module.weight.dtype), *args[1:]))
        head._absa_input_cast = True
