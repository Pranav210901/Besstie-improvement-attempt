# Loader for the official BESSTIE release (`unswnlporg/BESSTIE`).

from __future__ import annotations

from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict

VARIETIES = ("en-AU", "en-UK", "en-IN")
SPLITS = ("train", "validation")
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "official" / "data"

_COLUMN_RENAMES = {"sentiment": "Sentiment", "sarcasm": "Sarcasm"}
_SOURCE_RENAMES = {"reddit": "Reddit", "google": "Google"}

def _normalise(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.rename(columns=_COLUMN_RENAMES)
    frame["source"] = frame["source"].str.strip().str.lower().map(_SOURCE_RENAMES)
    if frame["source"].isna().any():
        unknown = frame.loc[frame["source"].isna()]
        raise ValueError(f"unrecognised source values in {len(unknown)} rows")
    for column in ("Sentiment", "Sarcasm"):
        frame[column] = frame[column].astype(int)
    return frame

def download_official(data_dir: str | Path | None = None) -> Path:
    # Fetch the official CSVs from the Hub if they are not already present.
    from huggingface_hub import hf_hub_download

    data_dir = Path(data_dir or DEFAULT_DATA_DIR)
    data_dir.mkdir(parents=True, exist_ok=True)
    for variety in VARIETIES:
        for split in SPLITS:
            stem = variety.replace("-", "_")
            destination = data_dir / f"{stem}_{split}.csv"
            if destination.is_file():
                continue
            source = hf_hub_download("unswnlporg/BESSTIE", f"data/{stem}/{split}.csv",
                                     repo_type="dataset")
            destination.write_bytes(Path(source).read_bytes())
            print(f"downloaded {destination.name}")
    return data_dir

def load_official(data_dir: str | Path | None = None) -> DatasetDict:
    # Load train and validation, all varieties combined, with names normalised.
    data_dir = Path(data_dir or DEFAULT_DATA_DIR)
    if not (data_dir / "en_AU_train.csv").is_file():
        download_official(data_dir)
    out: dict[str, Dataset] = {}
    for split in SPLITS:
        frames = []
        for variety in VARIETIES:
            path = data_dir / f"{variety.replace('-', '_')}_{split}.csv"
            if not path.is_file():
                raise FileNotFoundError(f"{path} missing - download the official data first")
            frames.append(_normalise(pd.read_csv(path)))
        out[split] = Dataset.from_pandas(pd.concat(frames, ignore_index=True))
    return DatasetDict(out)

def reddit_only(dataset: Dataset) -> Dataset:
    # Restrict to the Reddit subset - the paper's sarcasm evaluation protocol.
    return dataset.filter(lambda row: row["source"] == "Reddit")

def google_only(dataset: Dataset) -> Dataset:
    return dataset.filter(lambda row: row["source"] == "Google")

def describe(splits: DatasetDict) -> pd.DataFrame:
    # Counts per split/variety/source, for sanity-checking a run before it starts.
    rows = []
    for split, dataset in splits.items():
        frame = dataset.to_pandas()
        for (variety, source), group in frame.groupby(["variety", "source"]):
            rows.append({
                "split": split, "variety": variety, "source": source,
                "n": len(group),
                "sarcastic": int(group["Sarcasm"].sum()),
                "sarcasm_rate": round(float(group["Sarcasm"].mean()), 4),
                "positive_sentiment": int(group["Sentiment"].sum()),
            })
    return pd.DataFrame(rows).sort_values(["split", "variety", "source"]).reset_index(drop=True)
