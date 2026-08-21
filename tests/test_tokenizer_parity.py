# Guard against the exported tokenizer silently diverging from the canonical one.
from pathlib import Path

import pytest
from transformers import AutoTokenizer

EXPORT = Path(__file__).resolve().parents[1] / "artifacts" / "export" / "sarcasm"

SAMPLES = [
    "oh brilliant, another delayed train. just what i needed.",
    "yaar this movie was superb 😂",
    "don't @ me — it's fine…",
    "parampara pratistha anusaasan by RSS",
    "   leading and trailing whitespace   ",
    "MiXeD CaSe and 12345 numerals",
]

@pytest.mark.skipif(not EXPORT.is_dir(), reason="model not exported yet")
def test_exported_tokenizer_matches_canonical():
    exported = AutoTokenizer.from_pretrained(str(EXPORT))
    canonical = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=True)
    for text in SAMPLES:
        assert exported(text)["input_ids"] == canonical(text)["input_ids"], text

@pytest.mark.skipif(not EXPORT.is_dir(), reason="model not exported yet")
def test_exported_tokenizer_is_the_fast_implementation():
    exported = AutoTokenizer.from_pretrained(str(EXPORT))
    assert type(exported).__name__.endswith("Fast")
