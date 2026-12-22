import streamlit as st


def init_state():
    """Initialize all session state keys with defaults. Called once per app load."""
    defaults = {
        # Text input
        "input_text": "The quick brown fox jumps",
        "tokenization_text": "The quick brown fox jumps",
        "tokenization_selected_example": "Custom text",
        # Tokenization
        "tokens": None,
        "token_ids": None,
        # Inference results (cached per input_text)
        "inference_cache_key": None,
        "attention_weights": None,
        "hidden_states": None,
        "logits": None,
        "probabilities": None,
        "top_tokens": None,
        # Generation
        "generation_history": [],
        "generated_text": "",
        "generation_signature": None,
        "generation_params": {
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.9,
            "max_length": 30,
        },
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def is_text_tokenized() -> bool:
    return st.session_state.get("tokens") is not None


def is_model_loaded() -> bool:
    return True  # Model loads via @st.cache_resource, always available after first call


def is_inference_done() -> bool:
    return st.session_state.get("attention_weights") is not None


def clear_downstream(from_stage: str):
    """Clear session state for stages downstream of a given stage."""
    stages = {
        "text": [
            "tokens", "token_ids",
            "inference_cache_key", "attention_weights", "hidden_states",
            "logits", "probabilities", "top_tokens",
            "generation_history", "generated_text",
            "generation_signature",
        ],
        "inference": [
            "logits", "probabilities", "top_tokens",
            "generation_history", "generated_text",
            "generation_signature",
        ],
        "generation": ["generation_history", "generated_text", "generation_signature"],
    }
    keys_to_clear = stages.get(from_stage, [])
    defaults = {"generation_history": [], "generated_text": ""}
    for key in keys_to_clear:
        st.session_state[key] = defaults.get(key, None)


def generation_signature(prompt, strategy, temperature, top_k, top_p, max_tokens):
    """Return a stable identity for settings that affect generated tokens."""
    return (prompt, strategy, float(temperature), int(top_k), float(top_p), int(max_tokens))


def sync_generation_state(signature):
    """Reset stale output when the prompt or sampling settings change.

    Returns True when existing output was cleared.
    """
    previous = st.session_state.get("generation_signature")
    had_output = bool(st.session_state.get("generation_history"))
    changed = previous is not None and previous != signature
    if changed:
        clear_downstream("generation")
    st.session_state["generation_signature"] = signature
    return changed and had_output
