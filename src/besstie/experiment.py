# Cross-variety 3x3 experiment runner with validation-only threshold selection.

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from .data import VARIETIES, filter_variety
from .official import reddit_only, google_only
from .metrics import evaluate
from .thresholds import apply_threshold, tune_threshold

DEFAULT_SEEDS = (42, 123, 456, 789, 2024)

def run_cross_variety(
    splits,
    train_one: Callable,
    *,
    experiment: str,
    task: str = "Sarcasm",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "results",
) -> dict:
    # Train per variety and evaluate each run on every test variety.
    if len(seeds) < 5:
        raise ValueError("Reported experiments require at least five seeds")
    output: dict = {
        "experiment": experiment,
        "task": task,
        "seeds": list(seeds),
        "threshold_selection": "validation_macro_f1",
        "cells": {},
    }
    for train_variety in VARIETIES:
        train = filter_variety(splits["train"], train_variety)
        validation = filter_variety(splits["validation"], train_variety)
        output["cells"][train_variety] = {}
        for seed in seeds:
            run = train_one(train, validation, seed=seed)
            threshold, validation_score = tune_threshold(
                validation[task], run.validation_probabilities
            )
            for test_variety in VARIETIES:
                test = filter_variety(splits["test"], test_variety)
                probabilities = run.probabilities(test)
                predictions = apply_threshold(probabilities, threshold)
                result = evaluate(
                    test[task],
                    predictions,
                    seed=seed,
                    train_variety=train_variety,
                    test_variety=test_variety,
                    seed_used=seed,
                    threshold=threshold,
                    validation_macro_f1=validation_score,
                )
                output["cells"][train_variety].setdefault(test_variety, []).append(
                    result.to_dict()
                )
    output["summary"] = summarize_cells(output["cells"])
    destination = Path(output_dir) / f"{experiment}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    return output

def run_pooled(
    splits,
    train_one: Callable,
    *,
    experiment: str,
    task: str = "Sarcasm",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "results",
) -> dict:
    # Train once on all varieties pooled, evaluate separately on each test variety.
    if len(seeds) < 5:
        raise ValueError("Reported experiments require at least five seeds")
    train = splits["train"]
    validation = splits["validation"]
    positives = int(np.asarray(train[task], dtype=int).sum())
    print(f"[pooled] training on {len(train)} examples, {positives} positive ({task})")

    output: dict = {
        "experiment": experiment,
        "task": task,
        "seeds": list(seeds),
        "training_mode": "pooled",
        "positive_training_examples": positives,
        "threshold_selection": "validation_macro_f1",
        "cells": {},
    }
    for seed in seeds:
        run = train_one(train, validation, seed=seed)
        threshold, validation_score = tune_threshold(
            validation[task], run.validation_probabilities
        )
        for test_variety in VARIETIES:
            test = filter_variety(splits["test"], test_variety)
            predictions = apply_threshold(run.probabilities(test), threshold)
            result = evaluate(
                test[task],
                predictions,
                seed=seed,
                train_variety="pooled",
                test_variety=test_variety,
                seed_used=seed,
                threshold=threshold,
                validation_macro_f1=validation_score,
            )
            output["cells"].setdefault("pooled", {}).setdefault(test_variety, []).append(
                result.to_dict()
            )
    output["summary"] = summarize_cells(output["cells"])
    destination = Path(output_dir) / f"{experiment}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    return output

def run_benchmark(
    splits,
    train_one: Callable,
    *,
    experiment: str,
    task: str = "Sarcasm",
    subset: str = "reddit",
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = "official/results",
    tune_fraction: float = 0.15,
    train_on: str = "per-variety",
) -> dict:
    # Evaluate against the published BESSTIE protocol.
    if len(seeds) < 5:
        raise ValueError("Reported experiments require at least five seeds")
    if "test" in splits:
        raise ValueError("run_benchmark expects the official release, which has no test split")

    select = {"reddit": reddit_only, "google": google_only, "all": lambda d: d}[subset]
    evaluation = select(splits["validation"])
    # Filter TRAIN by the same subset. The paper reports Google and Reddit as separate
    # splits per variety (their Table 3), so training on both while evaluating on one is
    # both a protocol mismatch and actively harmful: Google contributes ~1800 rows per
    # variety with almost no sarcasm, dragging en-UK's positive rate from 21.7% down to
    # 7.8% and pushing the model toward the majority class.
    training_pool = select(splits["train"])

    output: dict = {
        "experiment": experiment,
        "task": task,
        "subset": subset,
        "seeds": list(seeds),
        "dataset": "unswnlporg/BESSTIE",
        "evaluated_on": "official validation split (their test split is withheld)",
        "threshold_selection": f"macro-F1 on a {tune_fraction:.0%} slice held out of train",
        "trained_on": f"{subset} subset only (matches the paper's per-subset splits)",
        "cells": {},
    }

    # "pooled" trains one model over all varieties. The per-variety matrix answers the
    # research question, but a deployed model sees mixed input, which is the case pooling
    # is meant for and which the matrix never tests.
    train_groups = [("pooled", training_pool)] if train_on == "pooled" else [
        (v, filter_variety(training_pool, v)) for v in VARIETIES]
    output["training_mode"] = train_on

    for train_variety, full in train_groups:
        # Explicit stratified split by index. `train_test_split(stratify_by_column=...)`
        # requires a ClassLabel feature, and casting to one risks silently remapping the
        # label values - not worth it for a 2-class split we can do directly.
        labels = np.asarray(full[task], dtype=int)
        if train_on == "pooled":
            print(f"[pooled] {len(full)} training rows, {int(labels.sum())} positive")
        generator = np.random.default_rng(0)
        tuning_indices: list[int] = []
        for label_value in (0, 1):
            of_class = np.where(labels == label_value)[0]
            generator.shuffle(of_class)
            take = max(1, int(round(len(of_class) * tune_fraction)))
            tuning_indices.extend(int(i) for i in of_class[:take])
        tuning_indices = sorted(tuning_indices)
        train_indices = sorted(set(range(len(labels))) - set(tuning_indices))
        inner_train, tuning = full.select(train_indices), full.select(tuning_indices)
        output["cells"][train_variety] = {}
        for seed in seeds:
            run = train_one(inner_train, tuning, seed=seed)
            threshold, tuning_score = tune_threshold(tuning[task], run.validation_probabilities)
            for test_variety in VARIETIES:
                evaluation_subset = filter_variety(evaluation, test_variety)
                predictions = apply_threshold(run.probabilities(evaluation_subset), threshold)
                result = evaluate(
                    evaluation_subset[task], predictions, seed=seed,
                    train_variety=train_variety, test_variety=test_variety,
                    seed_used=seed, threshold=threshold, tuning_macro_f1=tuning_score,
                    subset=subset,
                )
                output["cells"][train_variety].setdefault(test_variety, []).append(result.to_dict())
    output["summary"] = summarize_cells(output["cells"])
    destination = Path(output_dir) / f"{experiment}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")
    return output

def summarize_cells(cells: dict) -> dict:
    # Mean/std summaries while retaining the majority floor beside every score.
    summary = {}
    for train_variety, row in cells.items():
        summary[train_variety] = {}
        for test_variety, runs in row.items():
            summary[train_variety][test_variety] = {
                "macro_f1_mean": float(np.mean([r["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["macro_f1"] for r in runs], ddof=1)),
                "sarcasm_f1_mean": float(
                    np.mean([r["per_class"]["1"]["f1"] for r in runs])
                ),
                "sarcasm_f1_std": float(
                    np.std([r["per_class"]["1"]["f1"] for r in runs], ddof=1)
                ),
                "majority_macro_f1": float(runs[0]["majority_macro_f1"]),
            }
    return summary
