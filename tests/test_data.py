import pytest
from datasets import Dataset, DatasetDict

from besstie.data import filter_variety, load_splits, training_statistics

def _split(marker, varieties=("en-UK", "en-AU", "en-IN")):
    n = len(varieties)
    return Dataset.from_dict(
        {
            "text": [f"{marker}-{i}" for i in range(n)],
            "variety": list(varieties),
            "source": [marker] * n,
            "Sentiment": [i % 2 for i in range(n)],
            "Sarcasm": [int(i == 1) for i in range(n)],
        }
    )

def test_filter_variety_preserves_order_and_columns():
    data = _split("train", ("en-AU", "en-UK", "en-AU"))
    result = filter_variety(data, "en-AU")
    assert result.column_names == data.column_names
    assert result["text"] == ["train-0", "train-2"]

def test_filter_variety_rejects_unknown_name():
    with pytest.raises(ValueError, match="Unknown variety"):
        filter_variety(_split("train"), "en-US")

def test_training_statistics_never_reads_validation_or_test_labels():
    train = _split("train")
    # Deliberately omit label columns outside train: use of either split would fail.
    other = Dataset.from_dict({"text": ["x"], "variety": ["en-UK"]})
    stats = training_statistics(DatasetDict(train=train, validation=other, test=other))
    assert stats["split"] == "train"
    assert stats["n"] == 3
    assert stats["tasks"]["Sarcasm"]["counts"] == {"0": 2, "1": 1}

def test_load_splits_preserves_only_official_partitions(monkeypatch):
    supplied = DatasetDict(
        train=_split("train"), validation=_split("validation"), test=_split("test"),
        extra=_split("extra"),
    )
    monkeypatch.setattr("besstie.data.load_dataset", lambda *args, **kwargs: supplied)
    loaded = load_splits("example/dataset")
    assert list(loaded) == ["train", "validation", "test"]
    assert loaded["validation"]["text"][0] == "validation-0"
