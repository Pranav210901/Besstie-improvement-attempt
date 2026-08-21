#!/usr/bin/env python
# Run a reproducible 3x3 BESSTIE experiment.

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from besstie.classical import train_classical
from besstie.data import load_splits
from besstie.official import load_official
from besstie.encoders import EncoderConfig, train_encoder
from besstie.experiment import run_pooled, run_benchmark, DEFAULT_SEEDS, run_cross_variety

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "experiment",
        choices=["deberta", "deberta_large", "roberta", "tfidf_logreg", "count_complement_nb", "phi2_baseline", "phi2_tuned", "qwen_tuned"],
    )
    parser.add_argument("--task", choices=["Sarcasm", "Sentiment"], default="Sarcasm")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--cache-dir")
    parser.add_argument(
        "--train-on", choices=["per-variety", "pooled"], default="per-variety",
        help="per-variety = the 3x3 research matrix; pooled = one model on all varieties "
             "(more minority data; use this for the deployed model)",
    )
    parser.add_argument(
        "--base-model",
        help="override the encoder starting point, e.g. artifacts/sarc_pretrained from "
             "scripts/pretrain_sarc.py (intermediate-task pretraining)",
    )
    parser.add_argument(
        "--dataset", choices=["coursework", "official"], default="coursework",
        help="official = unswnlporg/BESSTIE, the published release (2.4x more sarcastic "
             "examples); evaluates on their validation split since test is withheld",
    )
    parser.add_argument(
        "--subset", choices=["reddit", "google", "all"], default="reddit",
        help="official only. The paper evaluates sarcasm on reddit only; scoring "
             "combined inflates macro-F1 by ~0.06",
    )
    args = parser.parse_args()
    splits = load_official() if args.dataset == "official" else load_splits(cache_dir=args.cache_dir)
    if args.experiment in {"deberta", "deberta_large", "roberta"}:
        defaults = {"deberta": "microsoft/deberta-v3-base",
                    "deberta_large": "microsoft/deberta-v3-large",
                    "roberta": "roberta-base"}
        model = args.base_model or defaults[args.experiment]
        train_one = partial(train_encoder, config=EncoderConfig(model_name=model, task=args.task))
    elif args.experiment in {"tfidf_logreg", "count_complement_nb"}:
        train_one = partial(train_classical, task=args.task, name=args.experiment)
    else:
        from besstie.llm_lora import PHI2_BASELINE, PHI2_TUNED, QWEN_TUNED, train_lora

        configs = {"phi2_baseline": PHI2_BASELINE, "phi2_tuned": PHI2_TUNED, "qwen_tuned": QWEN_TUNED}
        config = configs[args.experiment]
        if args.task != config.task:
            config = type(config)(**{**config.__dict__, "task": args.task})
        train_one = partial(train_lora, config=config)
    if args.dataset == "official":
        run_benchmark(
            splits, train_one,
            experiment=(f"{args.experiment}_{args.task.lower()}_{args.subset}"
                        + ("_sarc" if args.base_model else "")
                        + ("_pooled" if args.train_on == "pooled" else "")),
            task=args.task, subset=args.subset, seeds=args.seeds,
            train_on=args.train_on,
        )
    elif args.train_on == "pooled":
        run_pooled(
            splits, train_one,
            experiment=f"{args.experiment}_{args.task.lower()}_pooled",
            task=args.task, seeds=args.seeds,
        )
    else:
        run_cross_variety(
            splits, train_one, experiment=f"{args.experiment}_{args.task.lower()}", task=args.task, seeds=args.seeds
        )

if __name__ == "__main__":
    main()
