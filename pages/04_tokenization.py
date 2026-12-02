import streamlit as st
from components.model_utils import load_tokenizer, load_model
from components.inference import MAX_INPUT_TOKENS, tokenize, run_inference
from components.state_manager import clear_downstream
from components.html_component import render_component
from components.ui_helpers import key_takeaway, learning_intro, next_step_button
from components import explanations, tooltips

st.title("Tokenization")
st.write(
    "Models work with numbered entries in a fixed vocabulary, not words directly. A tokenizer "
    "splits text into reusable pieces so common words can stay whole while uncommon words can be "
    "represented as several subword tokens."
)
learning_intro(
    "Why models use tokens and how one word can become several pieces.",
    "Choose **Subword splitting**, then try an unusual or technical word of your own.",
    "Spaces and word boundaries can be part of tokens, and token count is not the same as word count.",
)

# ── Load model and tokenizer ──────────────────────────────────────────────
tokenizer = load_tokenizer()
model = load_model()

# ── Text Input ─────────────────────────────────────────────────────────────
st.header("1. Enter Text")

EXAMPLES = {
    "Simple sentence": "The quick brown fox jumps over the lazy dog.",
    "Technical text": "Machine learning algorithms process large datasets efficiently.",
    "Subword splitting": "Unhappiness and misunderstanding are uncomfortable feelings.",
    "Numbers and code": "The price is $42.99 and the function returns array[0].",
    "Repeated tokens": "Buffalo buffalo Buffalo buffalo buffalo buffalo Buffalo buffalo.",
}

example = st.selectbox(
    "Try an example",
    ["Custom text"] + list(EXAMPLES.keys()),
    help=tooltips.TOKENIZATION["example_sentences"],
)

if example != st.session_state.get("tokenization_selected_example"):
    if example != "Custom text":
        st.session_state["tokenization_text"] = EXAMPLES[example]
    st.session_state["tokenization_selected_example"] = example

text = st.text_area(
    "Input text",
    key="tokenization_text",
    height=100,
    help=tooltips.TOKENIZATION["input_text"],
)

if not text.strip():
    st.warning("Please enter some text to tokenize.")
    st.stop()

# ── Tokenize ───────────────────────────────────────────────────────────────
# Check if text changed
if text != st.session_state.get("input_text"):
    st.session_state["input_text"] = text
    clear_downstream("text")

result = tokenize(text, tokenizer)
st.session_state["tokens"] = result["tokens"]
st.session_state["token_ids"] = result["token_ids"]

if result["truncated"]:
    st.warning(
        f"Your text produced {result['original_token_count']} tokens. To protect memory, this app "
        f"uses only the first {MAX_INPUT_TOKENS}; the visualization and downstream pages show that truncated input."
    )
else:
    st.metric("Token count", len(result["token_ids"]))

# ── Visualization ──────────────────────────────────────────────────────────
st.header("2. Token Visualization")

render_component("tokenizer_viz", {
    "text": text,
    "tokens": result["tokens"],
    "token_ids": result["token_ids"],
    "vocab_size": tokenizer.vocab_size,
}, height=280)

# ── Run inference (needed by downstream pages) ─────────────────────────────
if st.session_state.get("inference_cache_key") != text:
    with st.spinner("Running model inference..."):
        inference_result = run_inference(text, tokenizer, model)
        st.session_state["inference_cache_key"] = text
        st.session_state["attention_weights"] = inference_result["attention_weights"]
        st.session_state["hidden_states"] = inference_result["hidden_states"]
        st.session_state["logits"] = inference_result["logits"]
        st.session_state["probabilities"] = inference_result["probabilities"]
        st.session_state["top_tokens"] = inference_result["top_tokens"]

# ── Learn More ─────────────────────────────────────────────────────────────
st.header("3. Learn More")

with st.expander("How does Byte-Pair Encoding work?"):
    st.markdown(explanations.BYTE_PAIR_ENCODING)

with st.expander("Why not just use whole words?"):
    st.markdown(explanations.WHY_SUBWORDS)

key_takeaway(
    "Tokenization maps text to a bounded vocabulary of IDs. A word may be one token or several, "
    "and this app uses at most 128 tokens for each model run."
)

# ── Navigation ─────────────────────────────────────────────────────────────
next_step_button("pages/05_embeddings.py", "Next: Embeddings & Position")
