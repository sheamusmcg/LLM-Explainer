import streamlit as st

from components import explanations, tooltips
from components.html_component import render_component
from components.inference import MAX_INPUT_TOKENS, generate_step
from components.model_utils import load_model, load_tokenizer
from components.state_manager import generation_signature, sync_generation_state
from components.ui_helpers import key_takeaway, learning_intro


st.title("Text Generation")
st.write(
    "A causal language model predicts **one next token**, appends the selected token to its input, "
    "and repeats. The selection rule determines whether generation is fixed or sampled."
)
learning_intro(
    "How repeated next-token prediction becomes generated text.",
    "Generate one token at a time, reset, then compare Greedy with Top-K or Top-P.",
    "Every chosen token becomes context for the next step, so early choices affect later predictions.",
)

tokenizer = load_tokenizer()
model = load_model()

st.header("1. Configure the experiment")
prompt = st.text_input(
    "Prompt",
    value=st.session_state.get("input_text", "The quick brown fox jumps"),
    help=tooltips.GENERATION["prompt"],
)
col1, col2, col3, col4 = st.columns(4)
with col1:
    strategy = st.radio(
        "Selection strategy", ["Greedy", "Top-K", "Top-P"],
        help=tooltips.GENERATION["strategy"],
    )
with col2:
    temperature = st.slider(
        "Temperature", 0.1, 2.0, 1.0, 0.1,
        help=tooltips.GENERATION["temperature"],
    )
with col3:
    top_k = st.slider(
        "Top-K", 1, 100, 50,
        help=tooltips.GENERATION["top_k"], disabled=strategy != "Top-K",
    )
with col4:
    top_p = st.slider(
        "Top-P", 0.1, 1.0, 0.9, 0.05,
        help=tooltips.GENERATION["top_p"], disabled=strategy != "Top-P",
    )
max_tokens = st.slider(
    "Max tokens to generate", 1, 50, 20,
    help=tooltips.GENERATION["max_tokens"],
)

st.markdown(
    "- **Greedy** always chooses the highest-logit token. Temperature changes displayed probabilities but not that argmax choice.\n"
    "- **Top-K** keeps the K highest-scoring candidates, renormalizes them, and samples.\n"
    "- **Top-P** keeps the smallest high-probability group whose cumulative probability reaches P, then samples."
)

signature = generation_signature(prompt, strategy, temperature, top_k, top_p, max_tokens)
if sync_generation_state(signature):
    st.info("The prompt or generation settings changed, so the previous output was cleared to keep experiments separate.")

prompt_token_count = len(tokenizer(prompt, truncation=False)["input_ids"]) if prompt else 0
valid_prompt = bool(prompt.strip())
if not valid_prompt:
    st.warning("Enter a prompt before generating.")
elif prompt_token_count > MAX_INPUT_TOKENS:
    st.warning(
        f"This prompt has {prompt_token_count} tokens. Each generation step uses at most "
        f"{MAX_INPUT_TOKENS} tokens to stay within the app's memory limit. The most recent tokens "
        "are retained so newly generated text remains in context."
    )

st.header("2. Generate one step at a time")
col_step, col_all, col_reset = st.columns(3)
with col_reset:
    if st.button("Reset", use_container_width=True):
        st.session_state["generation_history"] = []
        st.session_state["generated_text"] = ""
        st.rerun()

history = st.session_state["generation_history"]
current_text = prompt + st.session_state["generated_text"]


def record_step(result):
    history.append({
        "step": len(history) + 1,
        "token": result["next_token"],
        "probability": result["probability"],
        "model_probability": result["model_probability"],
        "distribution_label": result["distribution_label"],
        "alternatives": result["alternatives"],
    })
    st.session_state["generated_text"] += result["next_token"]
    st.session_state["generation_history"] = history


with col_step:
    if st.button(
        "Generate Next Token", use_container_width=True, type="primary",
        disabled=not valid_prompt or len(history) >= max_tokens,
    ):
        result = generate_step(current_text, tokenizer, model, temperature, top_k, top_p, strategy)
        record_step(result)
        st.rerun()

with col_all:
    if st.button(
        "Generate All", use_container_width=True,
        disabled=not valid_prompt or len(history) >= max_tokens,
    ):
        remaining = max_tokens - len(history)
        progress = st.progress(0)
        for index in range(remaining):
            current = prompt + st.session_state["generated_text"]
            result = generate_step(current, tokenizer, model, temperature, top_k, top_p, strategy)
            record_step(result)
            progress.progress((index + 1) / remaining)
        st.rerun()

if history:
    st.header("3. Observe the generated sequence")
    render_component("generation_viz", {
        "prompt": prompt,
        "steps": history,
        "strategy": strategy,
        "temperature": temperature,
    }, height=250)
    st.subheader("Full text")
    st.markdown(f"> {prompt}**{st.session_state['generated_text']}**")
    st.subheader("Step details")
    st.caption("Probabilities below are explicitly labeled as the distribution used for selection.")
    for step in reversed(history[-10:]):
        with st.expander(f"Step {step['step']}: {step['token']!r} ({step['probability']:.1%})"):
            st.write(f"**Selected token:** `{step['token']}`")
            st.write(f"**Selected-token probability after strategy filtering:** {step['probability']:.2%}")
            st.write(f"**Before Top-K/Top-P filtering:** {step['model_probability']:.2%}")
            st.caption(step["distribution_label"])
            st.write("**Top alternatives in the selection distribution:**")
            for alternative in step["alternatives"][:5]:
                marker = " ← selected" if alternative["token"] == step["token"] else ""
                st.text(f"  {alternative['token']!r}: {alternative['probability']:.1%}{marker}")
    st.caption(f"Generated {len(history)} / {max_tokens} tokens")
else:
    st.info("Click **Generate Next Token** to watch one prediction at a time.")

st.header("4. Explain the result")
st.write(
    "Sampling does not plan a complete sentence before writing. At each step, the current text "
    "produces a new distribution, one token is selected, and the cycle begins again."
)
with st.expander("Advanced: autoregressive generation"):
    st.markdown(explanations.AUTOREGRESSIVE_GENERATION)
with st.expander("Advanced: temperature, Top-K, and Top-P"):
    st.markdown(explanations.SAMPLING_STRATEGIES)

key_takeaway(
    "Generation is repeated next-token selection. Greedy uses a fixed argmax; Top-K and Top-P "
    "sample from filtered, renormalized distributions, so results can vary between runs."
)
