import streamlit as st


st.title("Transformer Explainer")
st.write("*A beginner-friendly, interactive look inside DistilGPT-2—no coding required.*")
st.write(
    "Follow a short tour or explore all nine lessons. The app uses a real language model, so "
    "the tokens, attention patterns, and predictions you see are genuine model outputs."
)

quick_tour, full_path = st.tabs(["Quick Tour · about 10 minutes", "Explore Everything"])
with quick_tour:
    st.write("Visit four existing lessons; no duplicate course or setup is needed.")
    st.markdown(
        "1. **Neural Networks** — keep the starting values, then change bias from `0.1` to `−1.0` and observe ReLU.\n"
        "2. **Tokenization** — enter a sentence and see it become tokens. This also prepares the model results used by later visualization pages.\n"
        "3. **Output & Probabilities** — compare low and high temperature. **Run Tokenization first.**\n"
        "4. **Text Generation** — generate several tokens one at a time and compare strategies."
    )
    st.page_link("pages/02_neural_networks.py", label="Start the Quick Tour", icon=":material/arrow_forward:")
with full_path:
    st.write("Follow the sidebar from top to bottom for the complete learning sequence:")
    st.markdown(
        "1. Welcome\n2. Neural Networks\n3. Activation Functions\n4. Tokenization\n"
        "5. Embeddings & Position\n6. Attention\n7. Transformer Block\n"
        "8. Output & Probabilities\n9. Text Generation"
    )
    st.info(
        "**Run Tokenization before pages 5–8.** It stores the current tokens and one model inference "
        "result so Embeddings, Attention, Transformer Block, and Output can use consistent data."
    )

st.header("The journey through the model")
cols = st.columns(5)
steps = [
    ("1. Tokenize", "Split text into reusable pieces"),
    ("2. Embed", "Turn pieces and positions into numbers"),
    ("3. Attend", "Use relevant earlier context"),
    ("4. Transform", "Refine each representation"),
    ("5. Predict", "Score the possible next tokens"),
]
for col, (title, description) in zip(cols, steps):
    with col:
        st.markdown(f"**{title}**")
        st.write(description)

st.header("About this model")
st.info(
    "DistilGPT-2 is a smaller GPT-style, decoder-only transformer with 6 layers, 12 attention "
    "heads, and about 82 million parameters. It is useful for teaching core mechanics; newer and "
    "larger models can use different architectural choices and behave differently."
)
with st.expander("Key terms for first-time learners"):
    st.markdown(
        "- A **token** is a text piece the model can represent with an ID.\n"
        "- An **embedding** is a learned vector of numbers.\n"
        "- **Attention** mixes relevant context into token representations.\n"
        "- A **language model** estimates which token could come next.\n"
        "- A **transformer** combines attention with other neural-network operations in repeated blocks."
    )
st.page_link("pages/02_neural_networks.py", label="Begin: Neural Network Foundations", icon=":material/arrow_forward:")
