import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)

def sample_dataframe_stratified(dataframe, fraction, seed):
    if dataframe is None or fraction is None:
        return dataframe

    fraction = float(fraction)

    if fraction >= 1.0:
        return dataframe.reset_index(drop=True)

    if fraction <= 0.0:
        return dataframe.iloc[0:0].copy().reset_index(drop=True)

    if (
        "label" in dataframe.columns
        and dataframe["label"].notna().all()
        and dataframe["label"].nunique() > 1
    ):
        try:
            sampled_dataframe, _ = train_test_split(
                dataframe,
                train_size=fraction,
                random_state=seed,
                stratify=dataframe["label"],
            )
            return sampled_dataframe.reset_index(drop=True)
        except ValueError:
            return dataframe.sample(frac=fraction, random_state=seed).reset_index(drop=True)

    return dataframe.sample(frac=fraction, random_state=seed).reset_index(drop=True)

def load_local_splits(raw_dir, seed, dev_fallback_fraction=0.2):
    raw_dir = Path(raw_dir)

    split_map = {
        "train": [raw_dir / "train.jsonl"],
        "dev": [raw_dir / "dev_seen.jsonl", raw_dir / "dev_unseen.jsonl", raw_dir / "dev.jsonl"],
        "test": [raw_dir / "test_seen.jsonl", raw_dir / "test_unseen.jsonl", raw_dir / "test.jsonl"],
    }

    loaded_splits = {}

    for split_name, candidate_paths in split_map.items():
        for candidate_path in candidate_paths:
            if candidate_path.exists():
                loaded_splits[split_name] = read_jsonl(candidate_path)
                break

    if "train" not in loaded_splits:
        return None, None, None

    train_dataframe = loaded_splits["train"]
    dev_dataframe = loaded_splits.get("dev")
    test_dataframe = loaded_splits.get("test")

    if dev_dataframe is None:
        dev_dataframe = train_dataframe.sample(
            frac=dev_fallback_fraction,
            random_state=seed,
        ).copy()

    return train_dataframe, dev_dataframe, test_dataframe

def add_image_path_column(dataframe, image_root):
    if dataframe is None:
        return None

    dataframe = dataframe.copy()
    image_root = Path(image_root)

    if "img" in dataframe.columns:
        source_column = "img"
    elif "image" in dataframe.columns:
        source_column = "image"
    else:
        dataframe["image"] = None
        return dataframe

    dataframe["image"] = dataframe[source_column].apply(
        lambda value: str((image_root / value).resolve()) if pd.notna(value) else None
    )

    return dataframe

def normalize_split_dataframe(split_dataframe, image_root):
    if split_dataframe is None:
        return None

    split_dataframe = add_image_path_column(split_dataframe, image_root)

    normalized_rows = []

    for _, row in split_dataframe.iterrows():
        normalized_rows.append({
            "id": row["id"] if "id" in row else len(normalized_rows),
            "text": row["text"] if "text" in row else row["caption"] if "caption" in row else "",
            "label": row["label"] if "label" in row else -1,
            "image": row["image"] if "image" in row else None,
        })

    return pd.DataFrame(normalized_rows)


def prepare_splits(
    raw_dir,
    image_root,
    total_fraction,
    seed,
    dev_fallback_fraction=0.2,
):
    train_dataframe, dev_dataframe, test_dataframe = load_local_splits(
        raw_dir=raw_dir,
        seed=seed,
        dev_fallback_fraction=dev_fallback_fraction,
    )

    if train_dataframe is None:
        raise FileNotFoundError(f"Kein train.jsonl unter {raw_dir} gefunden.")

    train_dataframe = normalize_split_dataframe(train_dataframe, image_root)
    dev_dataframe = normalize_split_dataframe(dev_dataframe, image_root)
    test_dataframe = normalize_split_dataframe(test_dataframe, image_root) if test_dataframe is not None else None

    train_dataframe = sample_dataframe_stratified(train_dataframe, total_fraction, seed)
    dev_dataframe = sample_dataframe_stratified(dev_dataframe, total_fraction, seed)
    test_dataframe = sample_dataframe_stratified(test_dataframe, total_fraction, seed)

    return train_dataframe, dev_dataframe, test_dataframe