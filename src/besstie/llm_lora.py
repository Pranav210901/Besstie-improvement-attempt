# LoRA sequence-classification training for Phi-2 and Qwen 2.5.

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from peft import AutoPeftModelForSequenceClassification
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    TrainingArguments,
    set_seed,
)

from .encoders import EncoderRun, WeightedTrainer, _tokenize, balanced_class_weights, prediction_logits

SUPPORTED_LLMS = ("microsoft/phi-2", "Qwen/Qwen2.5-1.5B-Instruct")

@dataclass(frozen=True)
class LoraExperimentConfig:
    model_name: str
    learning_rate: float
    class_weighted: bool
    task: str = "Sarcasm"
    epochs: float = 5.0
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.05
    max_length: int = 128

PHI2_BASELINE = LoraExperimentConfig("microsoft/phi-2", 1e-5, False)
PHI2_TUNED = LoraExperimentConfig("microsoft/phi-2", 2e-4, True)
QWEN_TUNED = LoraExperimentConfig("Qwen/Qwen2.5-1.5B-Instruct", 2e-4, True)

def linear_module_suffixes(model) -> set[str]:
    return {name.rsplit(".", 1)[-1] for name, module in model.named_modules() if isinstance(module, torch.nn.Linear)}

def target_modules(model_name: str, model) -> list[str]:
    available = linear_module_suffixes(model)
    requested = (
        ["q_proj", "k_proj", "v_proj", "dense"]
        if model_name == "microsoft/phi-2"
        else ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    missing = set(requested) - available
    if missing:
        raise ValueError(f"LoRA target modules absent from {model_name}: {sorted(missing)}")
    return requested

def prepare_lora_model(config: LoraExperimentConfig):
    if config.model_name not in SUPPORTED_LLMS:
        raise ValueError(f"Unsupported decoder model {config.model_name!r}")
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model_config = AutoConfig.from_pretrained(config.model_name, num_labels=2)
    model_config.pad_token_id = tokenizer.eos_token_id
    model_config.problem_type = "single_label_classification"
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        config=model_config,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
    )
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config.rank,
        lora_alpha=config.alpha,
        lora_dropout=config.dropout,
        target_modules=target_modules(config.model_name, model),
        modules_to_save=["score"],
    )
    return get_peft_model(model, lora), tokenizer

def train_lora(
    train: Dataset,
    validation: Dataset,
    *,
    seed: int,
    config: LoraExperimentConfig,
    output_dir: str = "artifacts/lora",
) -> EncoderRun:
    # Train a decoder classifier with either the historical or corrected recipe.
    set_seed(seed)
    train_variety = str(train["variety"][0]) if "variety" in train.column_names else "pooled"
    recipe = "tuned" if config.class_weighted else "baseline"
    model_slug = config.model_name.rsplit("/", 1)[-1]
    run_dir = Path(output_dir) / model_slug / recipe / config.task.lower() / train_variety / f"seed-{seed}"
    checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))
    # Compatibility with checkpoints created before recipe names were added.
    if not checkpoints and recipe == "baseline":
        legacy = Path(output_dir) / model_slug / config.task.lower() / train_variety / f"seed-{seed}"
        checkpoints = sorted(legacy.glob("checkpoint-*"), key=lambda path: int(path.name.split("-")[-1]))

    if checkpoints:
        tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
        model = AutoPeftModelForSequenceClassification.from_pretrained(
            checkpoints[-1],
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32,
            is_trainable=False,
        )
        model.config.pad_token_id = tokenizer.eos_token_id
    else:
        model, tokenizer = prepare_lora_model(config)
    train_encoded = _tokenize(train, tokenizer, config.task, config.max_length)
    val_encoded = _tokenize(validation, tokenizer, config.task, config.max_length)
    weights = (
        balanced_class_weights(train[config.task])
        if config.class_weighted
        else torch.ones(2, dtype=torch.float32)
    )
    args = TrainingArguments(
        output_dir=str(run_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        learning_rate=config.learning_rate,
        num_train_epochs=config.epochs,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=2,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        seed=seed,
        data_seed=seed,
        save_total_limit=1,
        report_to=[],
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_encoded,
        eval_dataset=val_encoded,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        class_weights=weights,
    )
    if not checkpoints:
        trainer.train()
    logits = prediction_logits(trainer.predict(val_encoded).predictions)
    probabilities = torch.softmax(torch.as_tensor(logits, dtype=torch.float32), dim=-1)[:, 1].numpy()
    trainer.label_names = [config.task]
    return EncoderRun(trainer, tokenizer, probabilities)
