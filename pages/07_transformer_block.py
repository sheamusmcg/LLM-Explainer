import streamlit as st
import numpy as np
from components.state_manager import is_inference_done
from components.ui_helpers import key_takeaway, learning_intro, require_inference, next_step_button

st.title("The Transformer Block")
st.write(
    "Now you've seen the individual pieces — embeddings, attention, activation functions. "
    "This page shows how they fit together into the **transformer block** used repeatedly in "
    "this GPT-style language model."
)
learning_intro(
    "How attention, feed-forward networks, residual paths, and normalization form one block.",
    "Choose a token and compare how its vector changes across DistilGPT-2's six blocks.",
    "Each block refines a representation; magnitude and cosine similarity describe change, not meaning by themselves.",
)

require_inference()

tokens = st.session_state["tokens"]
hidden_states = st.session_state["hidden_states"]
attention_weights = st.session_state["attention_weights"]
num_layers = len(attention_weights)

# ── Architecture Diagram ─────────────────────────────────────────────────
st.header("1. The Block")
st.write("A DistilGPT-2 block combines these operations:")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown("### Attend")
    st.write("Causal multi-head self-attention gathers information from allowed earlier context.")
with col2:
    st.markdown("### Normalize")
    st.write("GPT-2 normalizes before each attention or feed-forward sub-layer.")
with col3:
    st.markdown("### Feed-Forward")
    st.write("Two linear layers with GELU. Expands to 4× model dimension, then back. Most parameters live here.")
with col4:
    st.markdown("### Add")
    st.write("Each sub-layer's result is added back through a residual path.")

st.info(
    "DistilGPT-2 stacks **6 blocks**. Other transformer families can change normalization placement, "
    "activation, position method, attention variants, feed-forward design, depth, width, and more."
)

# ── Residual Connections ─────────────────────────────────────────────────
st.header("2. Why Residual Connections Matter")
st.write(
    "Each sub-layer's output is **added** to its input: `output = input + F(input)`. "
    "This skip path helps information and gradients move through many layers during training."
)

st.latex(r"x' = x + \text{Attention}(\text{LayerNorm}(x))")
st.latex(r"\text{output} = x' + \text{FFN}(\text{LayerNorm}(x'))")
st.caption("This pre-normalization order matches GPT-2/DistilGPT-2; other transformer architectures may differ.")

st.write("Residual paths help information and gradients travel through deep stacks, making optimization easier.")

# ── Layer-by-Layer Exploration ───────────────────────────────────────────
st.header("3. Watch Representations Evolve")
st.write(
    "As a token passes through each layer, its hidden state is refined. "
    "Research often finds different kinds of information across depth, but these charts only measure "
    "the selected vector's size and direction—not a direct semantic interpretation."
)

# Show how the hidden state magnitude changes across layers
st.write("**Hidden state magnitude per layer** for each token:")

selected_token = st.selectbox(
    "Select a token",
    range(len(tokens)),
    format_func=lambda i: f'Token {i}: "{tokens[i].strip() or repr(tokens[i])}"',
    key="block_token_select",
)

# hidden_states[0] is the embedding output, hidden_states[1] is after layer 0, etc.
layer_labels = ["Embedding"] + [f"Layer {i}" for i in range(num_layers)]
magnitudes = []
for layer_idx in range(num_layers + 1):
    vec = hidden_states[layer_idx][selected_token]
    magnitudes.append(float(np.linalg.norm(vec)))

st.bar_chart(
    {"Layer": layer_labels, "Magnitude": magnitudes},
    x="Layer",
    y="Magnitude",
    height=300,
)
st.caption(
    "Magnitude is vector length. A change shows that the representation changed; a larger value does "
    "not automatically mean a richer or better representation."
)

# ── Cosine similarity across layers ──────────────────────────────────────
st.header("4. How Much Does Each Layer Change?")
st.write(
    "Cosine similarity between a token's representation at consecutive layers. "
    "Low similarity = that layer made a big change. High = minor refinement."
)

similarities = []
for i in range(1, num_layers + 1):
    vec_prev = hidden_states[i - 1][selected_token]
    vec_curr = hidden_states[i][selected_token]
    cos_sim = float(np.dot(vec_prev, vec_curr) / (np.linalg.norm(vec_prev) * np.linalg.norm(vec_curr) + 1e-8))
    similarities.append(cos_sim)

sim_labels = [f"→ Layer {i}" for i in range(num_layers)]
st.bar_chart(
    {"Transition": sim_labels, "Cosine Similarity": similarities},
    x="Transition",
    y="Cosine Similarity",
    height=300,
)
st.caption(
    "Lower similarity means a larger directional change at that transition. The chart alone cannot "
    "tell us what information caused the change."
)

# ── Feed-Forward Network ─────────────────────────────────────────────────
st.header("5. The Feed-Forward Network")
st.write(
    "After attention gathers context, the feed-forward network (FFN) processes each token "
    "independently. It's where most of the model's parameters live."
)

st.latex(r"\text{FFN}(x) = \text{GELU}(xW_1 + b_1)W_2 + b_2")

st.write(
    "The FFN expands the representation to 4× the model dimension (768 → 3072), applies GELU "
    "activation, then projects back down (3072 → 768). This expansion gives the model room "
    "to compute complex transformations before compressing back."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Input dim", "768")
with col2:
    st.metric("Expanded dim", "3,072")
with col3:
    st.metric("Output dim", "768")

# ── The Full Pipeline ────────────────────────────────────────────────────
st.header("6. Putting It All Together")
st.write("The complete path from text to prediction:")

steps = [
    ("Text", "\"The quick brown fox\""),
    ("Tokenize", "Split into subword tokens"),
    ("Embed + Position", "Each token → 768-dim vector with position info"),
    ("× 6 Transformer Blocks", "Pre-norm attention + residual → pre-norm FFN + residual"),
    ("Final Hidden State", "Rich contextual representation of each token"),
    ("Linear + Softmax", "Project to vocabulary → probability over ~50K tokens"),
    ("Next Token", "Sample from the distribution → append → repeat"),
]

for i, (step, desc) in enumerate(steps):
    if i > 0:
        st.markdown("↓")
    st.markdown(f"**{step}** — {desc}")

st.info(
    "This is the high-level path for DistilGPT-2. Other decoder-only language models share the "
    "next-token objective but can differ substantially in their block and attention designs."
)

# ── Learn More ───────────────────────────────────────────────────────────
st.header("7. Learn More")

with st.expander("What is Layer Normalization?"):
    st.markdown(
        "**Layer normalization** standardizes values across a token's hidden dimensions, then applies "
        "learned scale and shift parameters. It helps stabilize optimization. GPT-2 uses layer "
        "normalization before attention and before the feed-forward network, plus a final layer norm."
    )

with st.expander("Encoder vs. Decoder — what's the difference?"):
    st.markdown(
        "The original 2017 Transformer had both an **encoder** (bidirectional — each token sees all others) "
        "and a **decoder** (causal — each token only sees previous tokens).\n\n"
        "- **Encoder-only** (BERT): Good for understanding tasks — classification, embeddings, search.\n"
        "- **Decoder-only** (GPT-2 and many chat-model foundations): Common for generation.\n"
        "- **Encoder-decoder** (T5, BART): Good for translation and summarization.\n\n"
        "DistilGPT-2 is decoder-only and uses causal attention."
    )

with st.expander("What are scaling laws?"):
    st.markdown(
        "Research has shown that model performance improves **predictably** as you increase model size, "
        "dataset size, and compute — following a mathematical power law. Two key papers:\n\n"
        "**Kaplan et al. (OpenAI, 2020):** Loss decreases as a power law with model size, dataset "
        "size, and compute. This meant you could forecast a model's capability before training it. "
        "This led to GPT-3 (175B parameters) — but it was trained on less data than optimal.\n\n"
        "**Chinchilla (DeepMind, 2022):** Revised the rules — both model size and training tokens "
        "should scale equally. For every doubling of parameters, you should also double training data. "
        "Chinchilla (70B params, 4× more training tokens) matched GPT-3's performance, proving "
        "GPT-3 was significantly undertrained.\n\n"
        "**What this means in practice:**\n"
        "- Bigger doesn't always mean better — a well-trained 7B model often beats an undertrained 70B model\n"
        "- Fine-tuning a small model on high-quality domain data can outperform a much larger base model\n"
        "- Every increase in model size increases inference cost — capability and cost are always in tension"
    )

key_takeaway(
    "A DistilGPT-2 block uses pre-normalized causal attention and a feed-forward network, with a "
    "residual addition around each. Transformer families can make different architectural choices."
)

# ── Navigation ───────────────────────────────────────────────────────────
next_step_button("pages/08_output.py", "Next: Output & Probabilities")
