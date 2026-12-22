import streamlit as st

from components.calculations import format_signed_sum, neuron_calculation
from components.ui_helpers import key_takeaway, learning_intro, next_step_button


st.title("Neural Network Foundations")
st.write(
    "A neural network learns useful numerical calculations from examples. Start with one "
    "small calculation—a neuron—then see how training connects many of them."
)
learning_intro(
    "How inputs, weights, bias, and an activation produce one score.",
    "Use the starting values, then change the bias to −1.0 and compare ReLU with Linear.",
    "A weight can strengthen or oppose an input; ReLU turns negative totals into zero.",
)

st.header("1. Understand a neuron before the formula")
st.write("Think of a neuron as a small numerical scoring calculation:")
st.markdown(
    "- **Inputs** are the numbers the neuron receives. In a language model, they come from numerical token representations.\n"
    "- **Weights** are learned numbers that control each input's contribution. A positive weight keeps the input's direction; a negative weight reverses it. The signs of both the input and weight matter.\n"
    "- **Bias** is another learned number added to the score. It shifts when the neuron becomes active.\n"
    "- **Activation** is a rule applied last. ReLU keeps positive totals and replaces negative totals with zero."
)

with st.expander("Show the mathematical notation"):
    st.latex(r"\text{output} = f(x_1 w_1 + x_2 w_2 + x_3 w_3 + b)")
    st.caption("x = input, w = weight, b = bias, and f = activation function")

st.header("2. Try the neuron")
st.write("The controls begin with the guided experiment values. Every calculation below updates with the sliders.")
st.info(
    "**What could these input numbers represent?** In a tiny teaching example, inputs might measure "
    "features such as the presence of positive wording, a negation, or emphatic punctuation. A weight "
    "would show how strongly each feature changes the score. Real language models do not use a short "
    "list of human-named features: they process learned vectors with hundreds of interacting values."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Inputs**")
    x1 = st.slider("x₁", -2.0, 2.0, 1.0, 0.1)
    x2 = st.slider("x₂", -2.0, 2.0, 0.5, 0.1)
    x3 = st.slider("x₃", -2.0, 2.0, -0.3, 0.1)
with col2:
    st.markdown("**Weights**")
    w1 = st.slider("w₁", -2.0, 2.0, 0.8, 0.1)
    w2 = st.slider("w₂", -2.0, 2.0, -0.5, 0.1)
    w3 = st.slider("w₃", -2.0, 2.0, 1.2, 0.1)
with col3:
    st.markdown("**Bias and activation**")
    bias = st.slider("bias (b)", -2.0, 2.0, 0.1, 0.1)
    activation = st.selectbox("Activation", ["ReLU", "Linear"])

inputs = [x1, x2, x3]
weights = [w1, w2, w3]
products, weighted_sum, output = neuron_calculation(inputs, weights, bias, activation)

st.subheader("Observe the calculation")
for index, (x, w, product) in enumerate(zip(inputs, weights, products), start=1):
    st.write(f"{index}. `{x:.1f} × {w:.1f} = {product:.2f}`")
st.write(f"4. Add bias: `{format_signed_sum(products, bias)}`")
st.write(f"5. Weighted sum: **{weighted_sum:.2f}**")
if activation == "ReLU":
    st.write(f"6. ReLU output: `max(0, {weighted_sum:.2f})` = **{output:.2f}**")
else:
    st.write(f"6. Linear output leaves the sum unchanged: **{output:.2f}**")

sum_col, output_col = st.columns(2)
sum_col.metric("Weighted sum", f"{weighted_sum:.2f}")
output_col.metric("Neuron output", f"{output:.2f}")

st.subheader("What happened and why?")
if activation == "ReLU" and weighted_sum < 0:
    st.info(
        "The inputs, weights, and bias produced a negative weighted sum. ReLU is a gate: "
        "it outputs zero for any negative value. Switch to **Linear** to reveal the negative sum."
    )
elif activation == "ReLU":
    st.info(
        "The weighted sum is positive, so ReLU lets it pass through unchanged. Now set the bias "
        "to **−1.0**: with the starting inputs and weights, the sum becomes −0.81 and ReLU outputs 0."
    )
else:
    st.info(
        "Linear applies no gate, so the output equals the weighted sum—even when it is negative. "
        "Switch back to ReLU to see negative totals become zero."
    )

st.caption(
    "We use ReLU here because its zero gate makes activation easy to see. DistilGPT-2 uses a smoother "
    "activation called GELU inside its feed-forward networks; you will explore it on the next page."
)

st.header("3. Connect neurons into layers")
st.markdown(
    "**Input representations** → **Hidden layers** → **Output predictions**\n\n"
    "- Input representations are numbers describing the data, such as token and position embeddings.\n"
    "- Hidden layers transform those numbers into increasingly context-sensitive representations.\n"
    "- Output calculations turn the final representation into scores for possible predictions."
)
st.caption(
    "This is a foundation, not a complete transformer diagram. Transformers also use attention, "
    "normalization, residual connections, and feed-forward networks."
)

st.header("4. Explain how training works")
st.markdown(
    "1. **Forward pass** — use the current parameters to produce a prediction.\n"
    "2. **Loss** — measure how far that prediction is from the training target.\n"
    "3. **Backpropagation** — calculate gradients showing how each parameter affected the loss.\n"
    "4. **Weight update** — an optimizer adjusts parameters by a small amount."
)
st.warning(
    "The sliders in this demonstration are manual controls for learning. During real training, an "
    "optimizer automatically updates millions or billions of parameters. During **inference**, as in "
    "the later pages, the trained parameters stay fixed while the model makes predictions."
)

with st.expander("Advanced: loss, gradients, and learning rate"):
    st.write(
        "Language models commonly use cross-entropy loss for next-token prediction. A gradient "
        "measures how a small parameter change would affect that loss, and the learning rate controls "
        "the update size. Useful loss values depend on the task, data, vocabulary, and evaluation setup; "
        "there is no universal target value."
    )

key_takeaway(
    "A neuron combines inputs with learned weights and a bias, then applies an activation. Training "
    "adjusts those parameters automatically; inference uses the learned values without changing them."
)
st.page_link(
    "pages/04_tokenization.py",
    label="Next on Quick Tour: Tokenization",
    icon=":material/fast_forward:",
)
next_step_button("pages/03_activations.py", "Continue full path: Activation Functions")
