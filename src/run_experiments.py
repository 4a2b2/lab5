"""Run controlled experiments: main comparison, ablations and hyper-parameter tuning.

All models share the same frozen features, split, optimizer, training budget and
early-stopping rule, so comparisons differ only in the factor under study.

Usage:
    python -m src.run_experiments --suite main
    python -m src.run_experiments --suite ablation
    python -m src.run_experiments --suite tuning
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, load_json, save_json, stratified_split  # noqa: E402
from src.train import (  # noqa: E402
    FeatureStore,
    compute_metrics,
    evaluate,
    set_seed,
    to_tensors,
    train_model,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")
SPLITS = os.path.join(ROOT, "outputs", "splits")

BASE = dict(
    model="cma",
    text="tweet_roberta_clean",
    image="clip_image",
    hidden_dim=128,
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-4,
    epochs=30,
    batch_size=256,
    scheduler="cosine",
    min_lr=1e-5,
    patience=6,
    loss="ce",
    label_smoothing=0.0,
    select_metric="macro_f1",
    aux_weight=0.0,
    modality_dropout=0.1,
    num_heads=4,
    num_queries=4,
    threads=4,
    focal_gamma=2.0,
    grad_clip=1.0,
    augment="none",
    mixup_alpha=0.0,
)

MAIN_RUNS = [
    ("text_only", dict(model="text_only")),
    ("image_only", dict(model="image_only")),
    ("early_fusion", dict(model="early")),
    ("late_fusion", dict(model="late", aux_weight=0.3)),
    ("gmu", dict(model="gmu", modality_dropout=0.0)),
    ("gmu_md", dict(model="gmu", modality_dropout=0.1)),
    ("cma_nomd", dict(model="cma", modality_dropout=0.0)),
    ("cma", dict(model="cma", modality_dropout=0.1)),
]

TUNING_RUNS = [
    ("base_h128", dict()),
    ("h256", dict(hidden_dim=256)),
    ("lr5e-4", dict(lr=5e-4)),
    ("lr2e-3", dict(lr=2e-3)),
    ("do0.1", dict(dropout=0.1)),
    ("do0.2", dict(dropout=0.2)),
    ("do0.5", dict(dropout=0.5)),
    ("md0.0", dict(modality_dropout=0.0)),
    ("md0.05", dict(modality_dropout=0.05)),
    ("md0.2", dict(modality_dropout=0.2)),
    ("md0.3", dict(modality_dropout=0.3)),
    ("q2", dict(num_queries=2)),
    ("q8", dict(num_queries=8)),
    ("wd0", dict(weight_decay=0.0)),
    ("mixup0.2", dict(mixup_alpha=0.2)),
    ("mixup0.4", dict(mixup_alpha=0.4)),
    ("ls0.1", dict(label_smoothing=0.1)),
]

ABLATION_RUNS = [
    ("text_raw", dict(text="tweet_roberta_raw")),
    ("encoder_roberta_base", dict(text="roberta_base")),
    ("loss_weighted_ce", dict(loss="weighted_ce")),
    ("loss_focal", dict(loss="focal")),
]


def load_split(corpus, seed=42, val_ratio=0.2):
    train_rows = corpus["train"]
    labels = np.array([r["label"] for r in train_rows])
    tr_idx, va_idx = stratified_split(train_rows, val_ratio=val_ratio, seed=seed)
    os.makedirs(SPLITS, exist_ok=True)
    save_json(
        {
            "seed": seed,
            "val_ratio": val_ratio,
            "train_guids": [train_rows[i]["guid"] for i in tr_idx],
            "val_guids": [train_rows[i]["guid"] for i in va_idx],
        },
        os.path.join(SPLITS, f"split_seed{seed}.json"),
    )
    return tr_idx, va_idx, labels


def build_tensors(store, guids, text_key, image_key, labels):
    xt = store.load(text_key, guids)
    xi = store.load(image_key, guids)
    return to_tensors(xt, xi, labels)


def prepare_run_data(store, corpus, tr_idx, va_idx, labels, cfg):
    """Returns (tr, va) tensors; applies image-feature augmentation if enabled."""
    train_rows = corpus["train"]
    all_guids = [r["guid"] for r in train_rows]
    Xt = store.load(cfg["text"], all_guids)
    Xi = store.load(cfg["image"], all_guids)
    tr_guid = [all_guids[i] for i in tr_idx]
    va_guid = [all_guids[i] for i in va_idx]
    xt_tr, xi_tr, y_tr = Xt[tr_idx], Xi[tr_idx], labels[tr_idx]
    xt_va, xi_va, y_va = Xt[va_idx], Xi[va_idx], labels[va_idx]

    aug = cfg.get("augment", "none")
    if aug and aug != "none":
        aug_path = os.path.join(CACHE, f"clip_image_{aug}0.npz")
        if os.path.exists(aug_path):
            arr = np.load(aug_path, allow_pickle=False)
            aug_feats, aug_idx = arr["features"].astype(np.float32), {str(g): i for i, g in enumerate(arr["guids"])}
            pos = {g: j for j, g in enumerate(all_guids)}
            add_t, add_i, add_y = [], [], []
            for k, g in enumerate(tr_guid):
                if g in aug_idx:
                    add_t.append(Xt[pos[g]])
                    add_i.append(aug_feats[aug_idx[g]])
                    add_y.append(y_tr[k])
            if add_t:
                xt_tr = np.concatenate([xt_tr, np.stack(add_t)], axis=0)
                xi_tr = np.concatenate([xi_tr, np.stack(add_i)], axis=0)
                y_tr = np.concatenate([y_tr, np.array(add_y)], axis=0)
        else:
            print(f"[warn] augmentation features {aug_path} not found -> disabled")

    tr = to_tensors(xt_tr, xi_tr, y_tr)
    va = to_tensors(xt_va, xi_va, y_va)
    return tr, va


def summarize(per_seed):
    keys = ["accuracy", "macro_f1", "weighted_f1"]
    summary = {}
    for k in keys:
        vals = np.array([m[k] for m in per_seed])
        summary[k] = {"mean": float(vals.mean()), "std": float(vals.std())}
    for c in LABELS:
        vals = np.array([m["per_class"][c]["f1"] for m in per_seed])
        summary[f"f1_{c}"] = {"mean": float(vals.mean()), "std": float(vals.std())}
    # averaged confusion matrix
    cm = np.mean([np.array(m["confusion_matrix"]) for m in per_seed], axis=0)
    summary["confusion_matrix_mean"] = np.round(cm, 1).tolist()
    return summary


def run_one(store, corpus, tr_idx, va_idx, labels, name, overrides, seeds, save=True):
    cfg = {**BASE, **overrides}
    tr, va = prepare_run_data(store, corpus, tr_idx, va_idx, labels, cfg)
    per_seed, best_epochs, histories = [], [], []
    t0 = time.time()
    for seed in seeds:
        res = train_model(cfg["model"], cfg, tr, va, seed=seed)
        met = evaluate(res["model"], cfg["model"], va["xt"], va["xi"], va["y"])
        per_seed.append(met)
        best_epochs.append(res["best_epoch"])
        histories.append(res["history"])
    summary = summarize(per_seed)
    summary["best_epoch_mean"] = float(np.mean(best_epochs))
    out = {
        "name": name,
        "config": cfg,
        "seeds": seeds,
        "per_seed": per_seed,
        "summary": summary,
        "time": round(time.time() - t0, 1),
    }
    if save:
        save_json(out, os.path.join(RESULTS, f"{name}.json"))
    print(
        f"{name:22s} acc={summary['accuracy']['mean']:.4f}±{summary['accuracy']['std']:.4f} "
        f"macroF1={summary['macro_f1']['mean']:.4f}±{summary['macro_f1']['std']:.4f} "
        f"wF1={summary['weighted_f1']['mean']:.4f} ep={summary['best_epoch_mean']:.1f} "
        f"({out['time']}s)",
        flush=True,
    )
    return out


def zero_shot_baseline(corpus, tr_idx, va_idx, labels):
    path = os.path.join(CACHE, "tweet_roberta_clean_logits.npz")
    if not os.path.exists(path):
        return None
    arr = np.load(path, allow_pickle=False)
    guids = [r["guid"] for r in corpus["train"]]
    idx = {str(g): i for i, g in enumerate(arr["guids"])}
    logits = arr["logits"].astype(np.float32)[[idx[g] for g in guids]]
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds_all = logits.argmax(-1)
    for split_name, idxs in [("train", tr_idx), ("val", va_idx)]:
        met = compute_metrics(labels[idxs], preds_all[idxs], probs[idxs])
        print(f"zero-shot tweet-roberta [{split_name}] acc={met['accuracy']:.4f} macroF1={met['macro_f1']:.4f}")
    met = compute_metrics(labels[va_idx], preds_all[va_idx], probs[va_idx])
    save_json(
        {"name": "zero_shot_tweet_roberta", "val": met, "train_idx": tr_idx.tolist(), "val_idx": va_idx.tolist()},
        os.path.join(RESULTS, "zero_shot_tweet_roberta.json"),
    )
    return met


def suite_main(store, corpus, tr_idx, va_idx, labels, seeds):
    zero_shot_baseline(corpus, tr_idx, va_idx, labels)
    out = {}
    for name, ov in MAIN_RUNS:
        out[name] = run_one(store, corpus, tr_idx, va_idx, labels, name, ov, seeds)
    return out


def suite_tuning(store, corpus, tr_idx, va_idx, labels, seeds):
    out = {}
    for name, ov in TUNING_RUNS:
        out[name] = run_one(store, corpus, tr_idx, va_idx, labels, f"tune_{name}", ov, seeds)
    return out


def suite_ablation(store, corpus, tr_idx, va_idx, labels, seeds):
    out = {}
    for name, ov in ABLATION_RUNS:
        key_text = ov.get("text")
        if key_text and not os.path.exists(os.path.join(CACHE, f"{key_text}.npz")):
            print(f"[skip] {name}: missing feature cache {key_text}")
            continue
        aug = ov.get("augment")
        if aug and not os.path.exists(os.path.join(CACHE, f"clip_image_{aug}0.npz")):
            print(f"[skip] {name}: missing augmentation cache {aug}")
            continue
        out[name] = run_one(store, corpus, tr_idx, va_idx, labels, f"abl_{name}", ov, seeds)
    return out


def suite_final(store, corpus, tr_idx, va_idx, labels, seeds):
    """Evaluate the tuned best configuration on the held-out validation split."""
    import json

    with open(os.path.join(ROOT, "outputs", "best_config.json"), encoding="utf-8") as f:
        best = json.load(f)["config"]
    ov = {k: v for k, v in best.items() if k not in ("model", "text", "image")}
    ov["model"] = best["model"]
    ov["text"] = best["text"]
    ov["image"] = best["image"]
    out = run_one(store, corpus, tr_idx, va_idx, labels, "final_cma_val", ov, seeds)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=["main", "tuning", "ablation", "final", "all"])
    p.add_argument("--seeds", default="42,43,44,45,46")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    torch.set_num_threads(args.threads)
    BASE["threads"] = args.threads

    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    tr_idx, va_idx, labels = load_split(corpus, seed=42, val_ratio=0.2)
    print(f"train={len(tr_idx)} val={len(va_idx)} class_dist_train={np.bincount(labels[tr_idx]).tolist()} class_dist_val={np.bincount(labels[va_idx]).tolist()}")
    store = FeatureStore(CACHE)

    if args.suite in ("main", "all"):
        suite_main(store, corpus, tr_idx, va_idx, labels, seeds)
    if args.suite in ("tuning", "all"):
        suite_tuning(store, corpus, tr_idx, va_idx, labels, seeds)
    if args.suite in ("ablation", "all"):
        suite_ablation(store, corpus, tr_idx, va_idx, labels, seeds)
    if args.suite in ("final", "all"):
        suite_final(store, corpus, tr_idx, va_idx, labels, seeds)


if __name__ == "__main__":
    main()
