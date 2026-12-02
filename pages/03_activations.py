import numpy as np
import streamlit as st

from components.ui_helpers import key_takeaway, learning_intro, next_step_button


def gelu(value):
    return 0.5 * value * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (value + 0.044715 * value**3)))


st.title("Activation Functions")
st.write(
    "A network needs more than repeated weighted sums. An activation bends or gates the result, "
    "allowing layers together to represent patterns that a single straight-line calculation cannot."
)
learning_intro(
    "Why nonlinear activations make multilayer networks useful.",
    "Move the input through negative, near-zero, and positive values; compare ReLU with GELU.",
    "ReLU has a hard zero gate, while GELU changes values smoothly. Softmax serves a different role.",
)

st.header("1. Try ReLU and GELU")
input_val = st.slider("Input value", -5.0, 5.0, -1.0, 0.1)
relu_out = max(0.0, input_val)
gelu_out = gelu(input_val)
relu_col, gelu_col = st.columns(2)
with relu_col:
    st.subheader("ReLU")
    st.metric("Output", f"{relu_out:.3f}")
    st.write("Negative values become zero; positive values pass through.")
with gelu_col:
    st.subheader("GELU")
    st.metric("Output", f"{gelu_out:.3f}")
    st.write("Values pass through a smooth gate. GPT-2 uses GELU in its feed-forward networks.")
st.info(
    "**What to look for:** try −1.0, 0.0, and 1.0. ReLU changes abruptly at zero. GELU makes a "
    "smoother transition and can retain a small negative output."
)
x = np.linspace(-5, 5, 200)
st.line_chart(
    {"Input": x, "ReLU": np.maximum(0, x), "GELU": gelu(x)},
    x="Input", y=["ReLU", "GELU"], height=300,
)

st.header("2. Softmax has a different job")
st.write(
    "ReLU and GELU transform individual hidden values inside a network. **Softmax** takes a whole "
    "set of scores (logits) and converts them into non-negative probabilities that add to 100%."
)
cols = st.columns(3)
labels = ["cat", "dog", "fish"]
defaults = [3.2, 1.5, 0.8]
logits = np.array([
    col.slider(f'“{label}” score', -5.0, 10.0, default, 0.1)
    for col, label, default in zip(cols, labels, defaults)
])
exp_logits = np.exp(logits - np.max(logits))
probabilities = exp_logits / exp_logits.sum()
for label, score, probability in zip(labels, logits, probabilities):
    st.write(f"`{label}`: score {score:.1f} → probability **{probability:.1%}**")
st.caption(f"Probability total: {probabilities.sum():.0%}")

with st.expander("Advanced: equations and temperature"):
    st.latex(r"\mathrm{ReLU}(x)=\max(0,x)")
    st.latex(r"\mathrm{softmax}(z_i)=\frac{e^{z_i}}{\sum_j e^{z_j}}")
    st.write(
        "Temperature scales all logits before softmax. Lower values sharpen the distribution; higher "
        "values flatten it. You will compare this with real model logits on Output & Probabilities."
    )
key_takeaway(
    "ReLU and GELU add nonlinearity inside the network. Softmax is different: it turns a set of "
    "output scores into a probability distribution."
)
next_step_button("pages/04_tokenization.py", "Next: Tokenization")
