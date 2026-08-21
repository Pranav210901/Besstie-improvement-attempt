# Focused classical baselines: linear TF-IDF and Complement Naive Bayes.

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from datasets import Dataset
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

@dataclass
class ClassicalRun:
    model: Pipeline
    validation_probabilities: np.ndarray

    def probabilities(self, dataset: Dataset) -> np.ndarray:
        return self.model.predict_proba(dataset["text"])[:, 1]

def build_classical(name: str, *, seed: int = 42) -> Pipeline:
    if name == "tfidf_logreg":
        return Pipeline(
            [
                ("features", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced", max_iter=2000, random_state=seed
                    ),
                ),
            ]
        )
    if name == "count_complement_nb":
        return Pipeline(
            [
                ("features", CountVectorizer(ngram_range=(1, 2), min_df=2)),
                ("classifier", ComplementNB()),
            ]
        )
    raise ValueError("name must be 'tfidf_logreg' or 'count_complement_nb'")

def train_classical(
    train: Dataset, validation: Dataset, *, task: str, name: str, seed: int = 42
) -> ClassicalRun:
    model = build_classical(name, seed=seed)
    model.fit(train["text"], np.asarray(train[task], dtype=int))
    return ClassicalRun(model, model.predict_proba(validation["text"])[:, 1])
