"""Label-noise governance: duplicate-text detection and train-fold cleaning.

The training split contains groups of samples whose text is exactly identical
(122 groups / 269 rows for raw text; 147 / 385 after cleaning) and a subset of
these groups carries *contradictory* labels (34 / 42 groups).  Such samples are
almost certainly annotation noise.  All cleaning here is label-only and must be
applied strictly on the training fold before evaluation on the held-out fold.
"""
from collections import Counter, defaultdict

import numpy as np

from src.preprocess import clean_tweet


def text_key(text: str, mode: str = "clean") -> str:
    if mode == "raw":
        return text.strip()
    return " ".join(clean_tweet(text).split())


def duplicate_groups(rows, indices=None, mode: str = "clean"):
    """Group row indices by normalized text.

    Returns list of groups (each a list of global row indices) with >= 2 rows.
    """
    if indices is None:
        indices = range(len(rows))
    by_key = defaultdict(list)
    for i in indices:
        by_key[text_key(rows[i]["text"], mode)].append(int(i))
    return [g for g in by_key.values() if len(g) > 1]


def duplicate_stats(rows, indices=None, mode: str = "clean") -> dict:
    groups = duplicate_groups(rows, indices, mode)
    labels = np.array([rows[i]["label"] for i in range(len(rows))]) if indices is None else None
    if indices is not None:
        idxs = list(indices)
        lab_map = {i: rows[i]["label"] for i in idxs}
    else:
        lab_map = {i: rows[i]["label"] for i in range(len(rows))}
    conflict_groups = [g for g in groups if len({lab_map[i] for i in g}) > 1]
    return {
        "key_mode": mode,
        "n_groups": len(groups),
        "n_rows_in_groups": int(sum(len(g) for g in groups)),
        "n_conflict_groups": len(conflict_groups),
        "n_rows_in_conflict_groups": int(sum(len(g) for g in conflict_groups)),
        "group_size_hist": dict(Counter(len(g) for g in groups)),
    }


def clean_train_fold(rows, train_idx, strategy: str = "none", mode: str = "clean",
                     prob=None, low_conf_threshold: float = 0.5):
    """Return (kept_indices, new_labels) for a training fold.

    Strategies:
      - ``none``: unchanged.
      - ``drop_conflict``: drop every sample in a duplicate group whose labels
        disagree (conservative: the true label of all copies is ambiguous).
      - ``relabel_majority``: relabel conflicting groups to their majority
        label (ties are dropped).
      - ``confident_clean`` / ``confident_relabel``: if a label-probability
        matrix ``prob`` (indexed by global row id) is supplied, only clean
        samples whose supplied-label probability is below
        ``low_conf_threshold``; others are kept unchanged.  Without ``prob``
        this falls back to relabel_majority / drop_conflict.
    """
    train_idx = np.asarray(train_idx)
    labels = np.array([rows[int(i)]["label"] for i in train_idx], dtype=np.int64)
    if strategy in ("none", None, ""):
        return train_idx.copy(), labels
    groups = duplicate_groups(rows, train_idx, mode)
    drop = set()
    relabel = {}
    for g in groups:
        g_labels = [rows[i]["label"] for i in g]
        if len(set(g_labels)) <= 1:
            continue
        counts = Counter(g_labels)
        top_count = counts.most_common(1)[0][1]
        top_labels = [c for c, n in counts.items() if n == top_count]
        majority = top_labels[0] if len(top_labels) == 1 else None
        for i in g:
            cur = rows[i]["label"]
            if strategy == "drop_conflict":
                drop.add(i)
            elif strategy == "relabel_majority":
                if majority is None or cur == majority:
                    if majority is None:
                        drop.add(i)
                else:
                    relabel[i] = majority
            elif strategy == "drop_minority":
                if majority is not None and cur != majority:
                    drop.add(i)
            elif strategy in ("confident_clean", "confident_relabel"):
                if prob is None:
                    if strategy == "confident_clean":
                        drop.add(i)
                    else:
                        if majority is None:
                            drop.add(i)
                        elif cur != majority:
                            relabel[i] = majority
                else:
                    p = prob[i]
                    keep_conf = float(p[cur])
                    if np.argmax(p) == majority and keep_conf < low_conf_threshold:
                        if strategy == "confident_clean":
                            drop.add(i)
                        else:
                            relabel[i] = majority
            else:
                raise ValueError(f"unknown cleaning strategy: {strategy}")
    keep_mask = np.array([int(i) not in drop for i in train_idx])
    out_idx = train_idx[keep_mask]
    out_labels = labels.copy()
    for pos, i in enumerate(train_idx):
        if int(i) in relabel:
            out_labels[pos] = relabel[i]
    return out_idx, out_labels[keep_mask]


def confident_learning_filter(prob: np.ndarray, labels: np.ndarray, threshold: float = 0.5):
    """Return boolean mask of samples whose label probability is >= threshold.

    ``prob`` is (N, C) posterior probabilities and ``labels`` (N,) integer
    labels.  Intended for low-confidence sample screening with OOF
    probabilities (never in-sample probabilities).
    """
    p_true = prob[np.arange(len(labels)), labels]
    return p_true >= threshold
