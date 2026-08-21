# Tests for the official-release loader
import pandas as pd
import pytest

from besstie.official import (
    load_official, reddit_only, google_only, describe, _normalise, VARIETIES,
)

@pytest.fixture
def raw_frame():
    return pd.DataFrame({
        "source": ["reddit", "google", "REDDIT ", "Google"],
        "variety": ["en-AU"] * 4,
        "text": ["a", "b", "c", "d"],
        "sentiment": [1, 0, 1, 0],
        "sarcasm": [1, 0, 0, 0],
    })

def test_normalise_fixes_source_case(raw_frame):
    out = _normalise(raw_frame)
    assert set(out["source"]) == {"Reddit", "Google"}

def test_normalise_fixes_column_case(raw_frame):
    out = _normalise(raw_frame)
    assert "Sarcasm" in out.columns and "Sentiment" in out.columns
    assert "sarcasm" not in out.columns and "sentiment" not in out.columns

def test_normalise_rejects_unknown_source(raw_frame):
    raw_frame.loc[0, "source"] = "twitter"
    with pytest.raises(ValueError, match="unrecognised source"):
        _normalise(raw_frame)

def test_load_official_has_no_test_split():
    # The official test set is withheld; silently inventing one would be worse.
    splits = load_official()
    assert set(splits) == {"train", "validation"}

def test_load_official_normalises_everything():
    splits = load_official()
    train = splits["train"]
    assert "Sarcasm" in train.column_names and "Sentiment" in train.column_names
    assert set(train["source"]) == {"Reddit", "Google"}
    assert set(train["variety"]) == set(VARIETIES)

def test_reddit_filter_is_not_empty_and_is_the_majority_of_sarcasm():
    # The case bug this guards against reported a clean zero instead of failing.
    train = load_official()["train"]
    reddit = reddit_only(train)
    google = google_only(train)
    assert len(reddit) > 0 and len(google) > 0
    assert len(reddit) + len(google) == len(train)
    # sarcasm lives almost entirely on Reddit - that is the paper's reason for its protocol
    assert sum(reddit["Sarcasm"]) > 10 * sum(google["Sarcasm"])

def test_official_has_more_sarcasm_than_coursework_subset():
    # 2.4x more minority data is the reason for switching releases at all.
    assert sum(load_official()["train"]["Sarcasm"]) > 1000

def test_describe_covers_every_variety_and_source():
    table = describe(load_official())
    assert set(table["variety"]) == set(VARIETIES)
    assert set(table["source"]) == {"Reddit", "Google"}
    assert (table["n"] > 0).all()
