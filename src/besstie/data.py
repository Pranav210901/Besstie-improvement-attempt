# Dataset access helpers for BESSTIE

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset

DATASET_NAME = "surrey-nlp/BESSTIE-CW-26"
SPLIT_NAMES = ("train", "validation", "test")
VARIETIES = ("en-UK", "en-AU", "en-IN")
TASKS = ("Sentiment", "Sarcasm")

def load_splits(
    dataset_name: str = DATASET_NAME,
    *,
    cache_dir: str | None = None,
) -> DatasetDict:
    # Load and validate the official dataset partitions from the Hugging Face Hub.
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)
    missing = [name for name in SPLIT_NAMES if name not in dataset]
    if missing:
        raise ValueError(f"Dataset is missing official split(s): {', '.join(missing)}")
    return DatasetDict({name: dataset[name] for name in SPLIT_NAMES})

def filter_variety(dataset: Dataset, variety: str) -> Dataset:
    # Return rows from one English variety while preserving row order.
    if variety not in VARIETIES:
        raise ValueError(f"Unknown variety {variety!r}; expected one of {VARIETIES}")
    if "variety" not in dataset.column_names:
        raise ValueError("Dataset has no 'variety' column")
    return dataset.filter(lambda row: row["variety"] == variety)

def training_statistics(splits: Mapping[str, Dataset]) -> dict[str, Any]:
    # Compute descriptive counts using *only* the official training split.
    if "train" not in splits:
        raise ValueError("A 'train' split is required")
    train = splits["train"]
    stats: dict[str, Any] = {"split": "train", "n": len(train), "tasks": {}}
    for task in TASKS:
        if task not in train.column_names:
            raise ValueError(f"Training split has no {task!r} column")
        labels = [int(value) for value in train[task]]
        stats["tasks"][task] = {
            "counts": {str(label): labels.count(label) for label in (0, 1)},
            "positive_rate": sum(labels) / len(labels) if labels else 0.0,
        }
    stats["varieties"] = {
        variety: {
            "n": len(subset := filter_variety(train, variety)),
            **{
                f"{task.lower()}_positive_rate": (
                    sum(int(v) for v in subset[task]) / len(subset) if len(subset) else 0.0
                )
                for task in TASKS
            },
        }
        for variety in VARIETIES
    }
    return stats
