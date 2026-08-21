# Class-weighted fine-tuning for compact encoder classifiers.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

SUPPORTED_MODELS = (
    "microsoft/deberta-v3-base",
    "microsoft/deberta-v3-large",
    "roberta-base",
)

def balanced_class_weights(labels) -> torch.Tensor:
    # Inverse-frequency binary class weights, normalized to mean one.
    counts = np.bincount(np.asarray(labels, dtype=int), minlength=2)
    if np.any(counts == 0):
        raise ValueError("Both classes must occur in the training data")
    return torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float32)

class WeightedTrainer(Trainer):
    # Trainer using class-weighted cross entropy for imbalanced labels.

    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = torch.as_tensor(class_weights, dtype=torch.float32)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        labels = inputs.pop("labels").to(torch.long)
        outputs = model(**inputs)
        loss = torch.nn.functional.cross_entropy(
            outputs.logits, labels, weight=self.class_weights.to(outputs.logits.device)
        )
        return (loss, outputs) if return_outputs else loss

@dataclass(frozen=True)
class EncoderConfig:
    model_name: str = "microsoft/deberta-v3-base"
    task: str = "Sarcasm"
    output_dir: str = "artifacts/encoder"
    max_length: int = 192
    learning_rate: float = 2e-5
    epochs: float = 3.0
    train_batch_size: int = 16
    eval_batch_size: int = 32
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1

@dataclass
class EncoderRun:
    trainer: Trainer
    tokenizer: object
    validation_probabilities: np.ndarray

    def probabilities(self, dataset: Dataset) -> np.ndarray:
        encoded = _tokenize(dataset, self.tokenizer, self.trainer.label_names[0])
        logits = prediction_logits(self.trainer.predict(encoded).predictions)
        return torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()

    def save(self, path: str | Path) -> None:
        self.trainer.save_model(str(path))
        self.tokenizer.save_pretrained(str(path))

def model_slug(model_name: str) -> str:
    # Filesystem-safe identifier for the starting checkpoint.
    name = Path(model_name).name if Path(model_name).is_dir() else model_name
    return name.replace("/", "__")

def _tokenize(dataset: Dataset, tokenizer, task: str, max_length: int = 192) -> Dataset:
    if task not in dataset.column_names:
        raise ValueError(f"Dataset has no task column {task!r}")

    def encode(batch):
        output = tokenizer(batch["text"], truncation=True, max_length=max_length)
        output["labels"] = [int(label) for label in batch[task]]
        return output

    return dataset.map(encode, batched=True, remove_columns=dataset.column_names)

def prediction_logits(predictions) -> np.ndarray:
    # Extract classification logits when Trainer also returns auxiliary outputs.
    if isinstance(predictions, (tuple, list)):
        candidates = [np.asarray(value) for value in predictions]
    else:
        candidates = [np.asarray(predictions)]
    matches = [value for value in candidates if value.ndim == 2 and value.shape[1] == 2]
    if len(matches) != 1:
        shapes = [value.shape for value in candidates]
        raise ValueError(f"Expected one binary-logit array shaped (n, 2), got {shapes}")
    return matches[0]

def train_encoder(
    train: Dataset,
    validation: Dataset,
    *,
    seed: int,
    config: EncoderConfig | None = None,
) -> EncoderRun:
    # Fine-tune one encoder and return validation probabilities for model selection.
    config = config or EncoderConfig()
    # A local directory is allowed so a SARC-pretrained checkpoint can be used as the
    # starting point; hub identifiers still have to be on the supported list.
    if config.model_name not in SUPPORTED_MODELS and not Path(config.model_name).is_dir():
        raise ValueError(
            f"Unsupported encoder {config.model_name!r} - expected one of {SUPPORTED_MODELS} "
            "or a path to a local checkpoint directory"
        )
    set_seed(seed)
    # A pooled training set still carries a "variety" column, so keying off the first row
    # would file pooled checkpoints under whichever variety happened to come first - and
    # silently overwrite that variety's per-variety run. Key off how many are present.
    if "variety" in train.column_names:
        present = set(train["variety"])
        train_variety = next(iter(present)) if len(present) == 1 else "pooled"
    else:
        train_variety = "pooled"
    tokenizer = AutoTokenizer.from_pretrained(config.model_name, use_fast=True)
    train_encoded = _tokenize(train, tokenizer, config.task, config.max_length)
    val_encoded = _tokenize(validation, tokenizer, config.task, config.max_length)
    weights = balanced_class_weights(train[config.task])
    model = AutoModelForSequenceClassification.from_pretrained(config.model_name, num_labels=2)
    args = TrainingArguments(
        output_dir=str(Path(config.output_dir) / model_slug(config.model_name)
                       / config.task.lower() / train_variety / f"seed-{seed}"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=config.learning_rate,
        num_train_epochs=config.epochs,
        per_device_train_batch_size=config.train_batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        weight_decay=config.weight_decay,
        warmup_ratio=config.warmup_ratio,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=seed,
        data_seed=seed,
        full_determinism=True,
        save_total_limit=1,
        report_to=[],
    )

    def metrics(prediction):
        pred = np.asarray(prediction.predictions).argmax(axis=-1)
        return {"macro_f1": f1_score(prediction.label_ids, pred, average="macro", zero_division=0)}

    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_encoded,
        eval_dataset=val_encoded,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=metrics,
        class_weights=weights,
    )
    trainer.train()
    logits = prediction_logits(trainer.predict(val_encoded).predictions)
    val_prob = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    # Used by EncoderRun.probabilities without retaining task separately.
    trainer.label_names = [config.task]
    return EncoderRun(trainer, tokenizer, val_prob)
