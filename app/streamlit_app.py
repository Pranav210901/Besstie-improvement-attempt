# Public CPU-friendly BESSTIE prediction demo.

import json
import logging
import os

import streamlit as st
import torch
from huggingface_hub import hf_hub_download

# transformers 4.57 logs "incorrect regex pattern ... will lead to incorrect tokenization"
# for any sentencepiece tokenizer it converts. The message targets Mistral tokenizers and
# is false here: the exported DeBERTa-v3 tokenizer was compared against the canonical one
# across all 1211 official validation examples with zero mismatches, and
# tests/test_tokenizer_parity.py keeps that guarantee. Suppress the line so viewers of the
# deployed app are not shown a spurious correctness warning.
logging.getLogger("transformers.convert_slow_tokenizer").setLevel(logging.ERROR)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_REPOSITORIES = {
    "Sarcasm": "ppokhrel2109/besstie-sarcasm-deberta-v3",
    "Sentiment": "ppokhrel2109/besstie-sentiment-deberta-v3",
}

@st.cache_resource
def load_model(repository: str):
    tokenizer = AutoTokenizer.from_pretrained(repository)
    model = AutoModelForSequenceClassification.from_pretrained(repository).eval()
    try:
        metadata_path = hf_hub_download(repository, "calibration.json")
        with open(metadata_path) as handle:
            metadata = json.load(handle)
    except Exception:
        metadata = {"thresholds": {"Sentiment": 0.5, "Sarcasm": 0.5}, "temperatures": {}}
    return tokenizer, model, metadata

def predict(text, tokenizer, model, temperature):
    inputs = tokenizer(text, truncation=True, max_length=192, return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits / temperature
        probabilities = torch.softmax(logits, dim=-1)[0]
    return float(probabilities[1])

def setting(metadata, key, task, variety, default):
    # Read either a task-wide or per-variety calibration setting.
    value = metadata.get(key, {}).get(task, default)
    if isinstance(value, dict):
        value = value.get(variety, value.get("pooled", default))
    return float(value)

st.set_page_config(page_title="BESSTIE dialect robustness", page_icon="💬")
st.title("Dialect-aware English text classification")
st.caption("A research demo for sentiment and sarcasm across UK, Australian, and Indian English.")

task = st.selectbox("Task", ["Sarcasm", "Sentiment"])
variety = st.selectbox("English variety", ["en-UK", "en-AU", "en-IN"])
text = st.text_area("Text", placeholder="Enter a sentence or short passage…")

if st.button("Predict", type="primary", disabled=not text.strip()):
    repository = os.environ.get(f"BESSTIE_{task.upper()}_MODEL_REPO", DEFAULT_REPOSITORIES[task])
    tokenizer, model, metadata = load_model(repository)
    threshold = setting(metadata, "thresholds", task, variety, 0.5)
    temperature = setting(metadata, "temperatures", task, variety, 1.0)
    positive_probability = predict(text, tokenizer, model, temperature)
    positive = positive_probability >= threshold
    labels = {"Sarcasm": ("not sarcastic", "sarcastic"), "Sentiment": ("negative", "positive")}
    label = labels[task][int(positive)]
    confidence = positive_probability if positive else 1 - positive_probability
    st.metric("Prediction", label)
    st.metric("Calibrated confidence", f"{confidence:.1%}")
    st.caption(f"Decision threshold: {threshold:.2f} · selected variety: {variety}")
    st.info("Predictions are experimental and may be less reliable for identities and contexts not represented in the training data.")
