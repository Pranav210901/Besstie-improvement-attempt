---
title: BESSTIE Dialect Classifier
emoji: 💬
colorFrom: indigo
colorTo: purple
sdk: streamlit
sdk_version: 1.61.1
app_file: app.py
pinned: false
license: mit
---

# Dialect-aware sentiment and sarcasm classification

Sentiment and sarcasm for Australian, British and Indian English, from the
[BESSTIE benchmark](https://aclanthology.org/2025.findings-acl.1049/).

A 184M-parameter DeBERTa-v3 encoder, ~25 ms per prediction on CPU. Predictions apply
temperature scaling and a decision threshold tuned on validation — `argmax` is the wrong
operating point when the positive class is a minority.

The served model is trained on all three varieties pooled, which is the situation a
deployed model faces. The benchmark results are in-dialect and therefore higher; both sets
of numbers are in the repository.

Code, full results and reproduction steps:
https://github.com/Pranav210901/Besstie-improvement-attempt
