"""Dataset loading, label mapping and train/validation splitting."""
import csv
import json
import os
from typing import Dict, List, Tuple

import numpy as np

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for i, l in enumerate(LABELS)}


def read_train(data_dir: str, train_file: str) -> List[Dict]:
    """Return list of {'guid', 'text', 'label'} for the labeled training set."""
    rows = []
    with open(os.path.join(data_dir, train_file), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            guid = r["guid"].strip()
            txt_path = os.path.join(data_dir, "data", f"{guid}.txt")
            with open(txt_path, encoding="utf-8", errors="replace") as tf:
                text = tf.read()
            rows.append({
                "guid": guid,
                "text": text,
                "tag": r["tag"].strip(),
                "label": LABEL2ID[r["tag"].strip()],
            })
    return rows


def read_test(data_dir: str, test_file: str) -> List[Dict]:
    rows = []
    with open(os.path.join(data_dir, test_file), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            guid = r["guid"].strip()
            txt_path = os.path.join(data_dir, "data", f"{guid}.txt")
            with open(txt_path, encoding="utf-8", errors="replace") as tf:
                text = tf.read()
            rows.append({"guid": guid, "text": text})
    return rows


def stratified_split(rows: List[Dict], val_ratio: float = 0.2, seed: int = 42):
    """Stratified train/val split; deterministic for a given seed."""
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    labels = np.array([r["label"] for r in rows])
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio)))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    train_idx = np.array(sorted(train_idx))
    val_idx = np.array(sorted(val_idx))
    return train_idx, val_idx


def save_json(obj, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
