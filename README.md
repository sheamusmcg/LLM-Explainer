# Transformer Explainer

A beginner-friendly Streamlit app for exploring how DistilGPT-2 processes text and predicts one token at a time. It supports ODSC AI training courses, including AI Engineering Fundamentals, and requires no prior machine-learning experience.

Try the deployed app: https://llm-explainer.streamlit.app/

## Learning paths

**Quick Tour (about 10 minutes):** change a neuron's bias, tokenize text, compare temperatures, and generate tokens one step at a time.

**Explore Everything:** follow all nine pages in order:

1. Welcome
2. Neural Networks
3. Activation Functions
4. Tokenization
5. Embeddings & Position
6. Attention
7. Transformer Block
8. Output & Probabilities
9. Text Generation

Tokenization runs the model once and prepares consistent data for the Embeddings, Attention, Transformer Block, and Output pages. Inputs are limited to 128 tokens to keep memory use suitable for Streamlit Community Cloud.

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Run the lightweight automated checks with:

```bash
python -m unittest discover -s tests -v
```

The first model-backed page downloads DistilGPT-2 from Hugging Face. Streamlit then caches the model and tokenizer as resources so reruns do not reload them unnecessarily.

## Deployment

Streamlit Community Cloud runs `streamlit_app.py` using `requirements.txt` and the Python version in `runtime.txt`. Updates to the configured GitHub branch trigger a rebuild; no paid API or API key is required. Model inference runs in the Streamlit app process.

## Stack

- Streamlit
- Python
- PyTorch
- Hugging Face Transformers
- DistilGPT-2
