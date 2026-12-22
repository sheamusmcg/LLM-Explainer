"""Inference utilities: tokenization, full model run, and generation."""

import numpy as np
import torch


MAX_INPUT_TOKENS = 128  # Limit to keep memory safe on Streamlit Cloud


def tokenize(text, tokenizer):
    """Tokenize text and return token strings and IDs.

    Truncates to MAX_INPUT_TOKENS to stay within memory limits.
    """
    full_token_ids = tokenizer(text, return_offsets_mapping=False,
                               truncation=False)["input_ids"]
    encoded = tokenizer(text, return_offsets_mapping=False,
                        truncation=True, max_length=MAX_INPUT_TOKENS)
    token_ids = encoded["input_ids"]
    tokens = [tokenizer.decode([tid]) for tid in token_ids]
    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "original_token_count": len(full_token_ids),
        "truncated": len(full_token_ids) > MAX_INPUT_TOKENS,
    }


def run_inference(text, tokenizer, model):
    """Run full model inference and extract all intermediate outputs.

    Returns dict with attention_weights, hidden_states, logits, probabilities, top_tokens.
    """
    inputs = tokenizer(text, return_tensors="pt",
                       truncation=True, max_length=MAX_INPUT_TOKENS)

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, output_attentions=True)

    # Attention weights: tuple of (layer,) each [batch, heads, seq, seq]
    attention_weights = {}
    for layer_idx, attn in enumerate(outputs.attentions):
        attention_weights[layer_idx] = attn[0].numpy()  # [heads, seq, seq]

    # Hidden states: tuple of (layer+1,) each [batch, seq, hidden]
    hidden_states = {}
    for layer_idx, hs in enumerate(outputs.hidden_states):
        hidden_states[layer_idx] = hs[0].numpy()  # [seq, hidden]

    # Logits for the last token position
    logits = outputs.logits[0, -1].numpy()  # [vocab_size]

    # Probabilities via softmax
    probabilities = _softmax(logits)

    # Top-50 tokens
    top_indices = np.argsort(probabilities)[::-1][:50]
    top_tokens = [
        {"token": tokenizer.decode([idx]), "token_id": int(idx), "probability": float(probabilities[idx])}
        for idx in top_indices
    ]

    return {
        "attention_weights": attention_weights,
        "hidden_states": hidden_states,
        "logits": logits,
        "probabilities": probabilities,
        "top_tokens": top_tokens,
    }


def apply_temperature(logits, temperature):
    """Apply temperature scaling to logits and return new probabilities + top tokens."""
    scaled = logits / max(temperature, 1e-8)
    probs = _softmax(scaled)
    return probs


def generate_step(text, tokenizer, model, temperature=1.0, top_k=50, top_p=0.9, strategy="Top-K"):
    """Generate a single next token with full intermediate state.

    Returns dict with next_token, probability, alternatives, and the full text.
    """
    inputs = _recent_context_inputs(text, tokenizer)

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=False)

    logits = outputs.logits[0, -1]  # [vocab_size]

    # Apply temperature
    scaled_logits = logits / max(temperature, 1e-8)

    # Apply sampling strategy. sampling_probs is the distribution actually sampled.
    if strategy == "Greedy":
        sampling_probs = torch.softmax(scaled_logits, dim=-1)
        next_token_id = torch.argmax(logits).item()
        distribution_label = "temperature-scaled model distribution (greedy selects its argmax)"
    elif strategy == "Top-K":
        sampling_probs = _top_k_sampling(scaled_logits, top_k)
        next_token_id = torch.multinomial(sampling_probs, 1).item()
        distribution_label = f"filtered Top-K sampling distribution (K={top_k})"
    else:  # Top-P
        sampling_probs = _top_p_sampling(scaled_logits, top_p)
        next_token_id = torch.multinomial(sampling_probs, 1).item()
        distribution_label = f"filtered Top-P sampling distribution (P={top_p:.2f})"

    model_probs_np = torch.softmax(scaled_logits, dim=-1).numpy()
    sampling_probs_np = sampling_probs.numpy()
    next_token = tokenizer.decode([next_token_id])
    probability = float(sampling_probs_np[next_token_id])
    model_probability = float(model_probs_np[next_token_id])

    # Alternatives reflect the distribution used to select the next token.
    top_indices = np.argsort(sampling_probs_np)[::-1][:10]
    alternatives = [
        {"token": tokenizer.decode([int(idx)]), "probability": float(sampling_probs_np[idx])}
        for idx in top_indices
        if sampling_probs_np[idx] > 0
    ]

    return {
        "next_token": next_token,
        "next_token_id": next_token_id,
        "probability": probability,
        "model_probability": model_probability,
        "distribution_label": distribution_label,
        "alternatives": alternatives,
        "full_text": text + next_token,
    }


def _recent_context_inputs(text, tokenizer):
    """Tokenize generation context and retain its most recent tokens."""
    inputs = tokenizer(text, return_tensors="pt", truncation=False)
    return {
        name: values[:, -MAX_INPUT_TOKENS:]
        for name, values in inputs.items()
    }


def _softmax(x):
    """Numerically stable softmax."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()


def _top_k_sampling(logits, k):
    """Apply top-k filtering then softmax."""
    top_k_vals, _ = torch.topk(logits, k)
    threshold = top_k_vals[-1]
    filtered = torch.where(logits >= threshold, logits, torch.tensor(float('-inf')))
    return torch.softmax(filtered, dim=-1)


def _top_p_sampling(logits, p):
    """Apply top-p (nucleus) filtering then softmax."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

    # Remove tokens with cumulative probability above the threshold
    sorted_mask = cumulative_probs - torch.softmax(sorted_logits, dim=-1) >= p
    sorted_logits[sorted_mask] = float('-inf')

    # Scatter back to original indices
    filtered = torch.zeros_like(logits).fill_(float('-inf'))
    filtered.scatter_(0, sorted_indices, sorted_logits)
    return torch.softmax(filtered, dim=-1)
