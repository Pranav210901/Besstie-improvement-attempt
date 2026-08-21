# Streamlit demo: runs both classifiers on one input.

import json
import logging
import os
from pathlib import Path

import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# transformers logs a false "incorrect regex pattern" warning for any sentencepiece
# tokenizer it converts; verified identical to canonical across the full validation split.
logging.getLogger("transformers.convert_slow_tokenizer").setLevel(logging.ERROR)

REPOSITORIES = {
    "Sarcasm": os.environ.get("BESSTIE_SARCASM_MODEL_REPO",
                              "ppokhrel2109/besstie-sarcasm-deberta-v3"),
    "Sentiment": os.environ.get("BESSTIE_SENTIMENT_MODEL_REPO",
                                "ppokhrel2109/besstie-sentiment-deberta-v3"),
}
LABELS = {"Sarcasm": ("Not sarcastic", "Sarcastic"),
          "Sentiment": ("Negative", "Positive")}

# Off-the-shelf, not trained here and not part of the benchmark. Included so the demo can
# show a finer emotional reading alongside the binary labels; 329MB, the only one small
# enough to sit beside two 738MB encoders on a free CPU host.
EMOTION_REPO = "j-hartmann/emotion-english-distilroberta-base"

# Real validation examples, chosen to span varieties and both labels. The model does not
# get every one of these right in general - precision on sarcasm is 0.56.
EXAMPLES = [
    ("oh brilliant, another delayed train. just what i needed.", "Sarcastic · en-UK"),
    ("genuinely lovely staff and the food was excellent", "Sincere · en-UK"),
    ("It was never intended to win over experts. It was intended to win over "
     "Australia's least intelligent voters.", "Sarcastic · en-AU"),
    (">This government is best at managing headlines, not the country. #This!",
     "Sarcastic · en-IN"),
]


@st.cache_resource(show_spinner=False)
def load(task):
    repo = REPOSITORIES[task]
    tokenizer = AutoTokenizer.from_pretrained(repo)
    model = AutoModelForSequenceClassification.from_pretrained(repo).eval()
    # A local directory is used for testing; the Hub is used in deployment.
    local = Path(repo) / "calibration.json"
    try:
        path = local if local.is_file() else Path(hf_hub_download(repo, "calibration.json"))
        meta = json.loads(path.read_text())
        calibrated = True
    except Exception as exc:
        # Falling back to argmax at 0.5 is the exact failure this project exists to avoid,
        # so say so loudly rather than serving a silently broken model.
        st.warning(
            f"Could not load calibration for {task} ({exc}). Falling back to argmax at "
            "0.5, which is a poor operating point for an imbalanced class."
        )
        meta = {"thresholds": {task: 0.5}, "temperatures": {task: 1.0}}
        calibrated = False
    return tokenizer, model, meta, calibrated


def setting(meta, key, task, default):
    value = meta.get(key, {}).get(task, default)
    if isinstance(value, dict):
        value = next(iter(value.values()), default)
    return float(value)


def predict(task, text):
    tokenizer, model, meta, _ = load(task)
    temperature = setting(meta, "temperatures", task, 1.0)
    threshold = setting(meta, "thresholds", task, 0.5)
    encoded = tokenizer(text, truncation=True, max_length=192, return_tensors="pt")
    with torch.inference_mode():
        # temperature first, then threshold - they are fitted in the same space and
        # composing them the other way round labels every input positive
        probability = torch.softmax(model(**encoded).logits / temperature, dim=-1)[0, 1].item()
    return probability, threshold, temperature


@st.cache_resource(show_spinner=False)
def load_emotion():
    tokenizer = AutoTokenizer.from_pretrained(EMOTION_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(EMOTION_REPO).eval()
    return tokenizer, model


def emotions(text):
    tokenizer, model = load_emotion()
    encoded = tokenizer(text, truncation=True, max_length=192, return_tensors="pt")
    with torch.inference_mode():
        scores = torch.softmax(model(**encoded).logits, dim=-1)[0]
    labels = model.config.id2label
    pairs = [(labels[i].capitalize(), float(scores[i])) for i in range(len(scores))]
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)


st.set_page_config(page_title="Dialect-aware text classifier", page_icon="💬",
                   layout="centered")

st.title("Dialect-aware text classification")
st.caption(
    "Sarcasm and sentiment across British, Australian and Indian English. "
    "Both run on every input — a sentence has a sentiment *and* a sarcasm status, "
    "they are not alternatives."
)

if "text" not in st.session_state:
    st.session_state.text = ""

st.write("**Try one of these**")
columns = st.columns(len(EXAMPLES))
for column, (example, variety) in zip(columns, EXAMPLES):
    if column.button(variety, help=example, use_container_width=True):
        st.session_state.text = example

text = st.text_area("Text", key="text", height=110,
                    placeholder="Type or paste a sentence…")
show_emotions = st.toggle("Also show emotion breakdown", value=True,
                          help="Adds a third, off-the-shelf model (329MB)")

if st.button("Classify", type="primary", disabled=not text.strip(),
             use_container_width=True):
    left, right = st.columns(2)
    for column, task in ((left, "Sentiment"), (right, "Sarcasm")):
        with column:
            with st.spinner(f"{task}…"):
                probability, threshold, temperature = predict(task, text)
            positive = probability >= threshold
            label = LABELS[task][int(positive)]
            confidence = probability if positive else 1 - probability

            st.subheader(task)
            st.markdown(f"### {label}")
            st.progress(min(max(probability, 0.0), 1.0))
            st.caption(
                f"p(positive class) = {probability:.3f} · decision threshold "
                f"{threshold:.2f} · calibrated confidence {confidence:.0%}"
            )

    if show_emotions:
        st.divider()
        st.subheader("Emotion")
        with st.spinner("Emotion…"):
            ranked = emotions(text)
        top, score = ranked[0]
        st.markdown(f"### {top} &nbsp;<small>({score:.0%})</small>", unsafe_allow_html=True)
        st.bar_chart({name: value for name, value in ranked}, height=220)
        st.caption(
            f"`{EMOTION_REPO}` — a third-party model, not trained in this project and not "
            "part of the BESSTIE benchmark. Shown for interest alongside the two "
            "classifiers that were."
        )

    st.divider()
    with st.expander("Why a threshold rather than argmax?"):
        st.markdown(
            "Sarcasm is roughly 14% of the benchmark's data. At that imbalance `argmax` "
            "at 0.5 is close to the worst available operating point — it produces a model "
            "that never predicts the minority class. The threshold above was tuned on "
            "validation to maximise macro-F1 and is applied unchanged here, after "
            "temperature scaling."
        )

with st.sidebar:
    st.header("About")
    st.markdown(
        "Two DeBERTa-v3 encoders (184M parameters each), ~25 ms per prediction on CPU.\n\n"
        "**The served model is not the benchmark model.** Benchmark results are "
        "*in-dialect* — one model per variety, tested on its own variety. This demo runs a "
        "single model trained on all three pooled, which is what a deployed model actually "
        "faces.\n\n"
        "| | macro-F1 |\n|---|---|\n"
        "| benchmark (in-dialect, DeBERTa-v3-large) | 0.703 |\n"
        "| this deployed model (all varieties) | 0.703 |\n"
    )
    st.markdown(
        "[Code and full results]"
        "(https://github.com/Pranav210901/BESSTIE-Dialect-Robustness) · "
        "[Sarcasm model](https://huggingface.co/ppokhrel2109/besstie-sarcasm-deberta-v3) · "
        "[Sentiment model](https://huggingface.co/ppokhrel2109/besstie-sentiment-deberta-v3)"
    )
    st.caption(
        "Sentiment was trained on a coursework subset rather than the official release, "
        "so its numbers are not comparable to the published benchmark."
    )
