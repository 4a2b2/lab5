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
from src.noise import clean_train_fold  # noqa: E402
from src.retrieval import blend_probs, knn_cfg, knn_probabilities, knn_probs_from_store  # noqa: E402
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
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
    text_input="vector",
    token_pool_queries=4,
    token_pool_residual=True,
    ema_decay=0.0,
    clean_dup="none",
    dup_key="clean",
    tta_flip=False,
    bootstrap_beta=0.8,
    swa_last=0,
    use_knn=True,
    knn_k=40,
    knn_temperature=0.07,
    knn_text_weight=0.5,
    knn_weight=0.45,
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


def load_text_inputs(store, cfg, guids, indices):
    """Load text inputs aligned to ``[guids[i] for i in indices]``.

    Returns (xt, xt_mask, xt_mean) where ``xt`` is either float32 (N, D) or
    float16 (N, L, D) for token input, ``xt_mask`` is (N, L) bool or None, and
    ``xt_mean`` is the mean-pooled (N, D) vector (used by the kNN branch).
    """
    sub_guids = [guids[i] for i in indices]
    xt_mean = store.load(cfg["text"], sub_guids)
    if cfg.get("text_input", "vector") == "tokens":
        tokens, mask = store.load_tokens(cfg["text"], sub_guids)
        return tokens, mask.astype(bool), xt_mean
    return xt_mean, None, xt_mean


def prepare_run_data(store, corpus, tr_idx, va_idx, labels, cfg):
    """Returns (tr, va) tensors; applies label cleaning and image augmentation if enabled."""
    train_rows = corpus["train"]
    all_guids = [r["guid"] for r in train_rows]
    Xi = store.load(cfg["image"], all_guids)

    va_guid = [all_guids[i] for i in va_idx]
    if cfg.get("text_input", "vector") == "tokens":
        tok_va, mask_va = store.load_tokens(cfg["text"], va_guid)
        xt_va = torch.from_numpy(tok_va)
        mt_va = mask_va.astype(bool)
    else:
        xt_va = store.load(cfg["text"], va_guid)
        mt_va = None
    xi_va, y_va = Xi[va_idx], labels[va_idx]

    # Optional label-noise governance applied strictly on the training fold.
    clean_strategy = cfg.get("clean_dup", "none")
    if clean_strategy and clean_strategy != "none":
        tr_idx_use, y_tr = clean_train_fold(
            train_rows, tr_idx, clean_strategy, cfg.get("dup_key", "clean")
        )
    else:
        tr_idx_use, y_tr = np.asarray(tr_idx), labels[tr_idx]
    tr_guid = [all_guids[i] for i in tr_idx_use]
    if cfg.get("text_input", "vector") == "tokens":
        tok_tr, mask_tr = store.load_tokens(cfg["text"], tr_guid)
        xt_tr = torch.from_numpy(tok_tr)
        mt_tr = mask_tr.astype(bool)
    else:
        xt_tr = store.load(cfg["text"], tr_guid)
        mt_tr = None
    xi_tr = Xi[tr_idx_use]

    aug = cfg.get("augment", "none")
    if aug and aug != "none":
        aug_path = os.path.join(CACHE, f"clip_image_{aug}0.npz")
        if os.path.exists(aug_path):
            arr = np.load(aug_path, allow_pickle=False)
            aug_feats, aug_idx = arr["features"].astype(np.float32), {str(g): i for i, g in enumerate(arr["guids"])}
            pos = {g: j for j, g in enumerate(all_guids)}
            add_pos, add_i = [], []
            # train samples that have an augmented image feature
            for k, i in enumerate(tr_idx_use):
                g = all_guids[i]
                if g in aug_idx:
                    add_pos.append(k)
                    add_i.append(aug_feats[aug_idx[g]])
            if add_pos:
                if torch.is_tensor(xt_tr):
                    xt_tr = torch.cat([xt_tr, xt_tr[add_pos]], dim=0)
                else:
                    xt_tr = np.concatenate([xt_tr, xt_tr[add_pos]], axis=0)
                if mt_tr is not None:
                    mt_tr = np.concatenate([mt_tr, mt_tr[add_pos]], axis=0)
                xi_tr = np.concatenate([xi_tr, np.stack(add_i)], axis=0)
                y_tr = np.concatenate([y_tr, y_tr[add_pos]], axis=0)
        else:
            print(f"[warn] augmentation features {aug_path} not found -> disabled")

    tr = to_tensors(xt_tr, xi_tr, y_tr, xt_mask=mt_tr, xt_dtype=torch.float16 if mt_tr is not None else None)
    va = to_tensors(xt_va, xi_va, y_va, xt_mask=mt_va, xt_dtype=torch.float16 if mt_va is not None else None)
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
        met = evaluate(res["model"], cfg["model"], va["xt"], va["xi"], va["y"], xt_mask=va.get("mt"))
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


def predict_probs(model, model_name, xt, xi, xt_mask=None, batch_size=512, return_features=False):
    """Return class probabilities (and optionally pre-head features) for a dataset."""
    model.eval()
    prob_rows, feat_rows = [], []
    with torch.no_grad():
        for i in range(0, len(xt), batch_size):
            bt = xt[i : i + batch_size]
            bv = xi[i : i + batch_size]
            bm = xt_mask[i : i + batch_size] if xt_mask is not None else None
            if return_features:
                logits, feat = model(text_x=bt, image_x=bv, text_mask=bm, return_features=True)
                feat_rows.append(feat)
            else:
                out = model(text_x=bt, image_x=bv, text_mask=bm)
                logits = out[0] if isinstance(out, tuple) else out
            prob_rows.append(torch.softmax(logits, dim=-1))
    probs = torch.cat(prob_rows, dim=0).float().numpy()
    if return_features:
        return probs, torch.cat(feat_rows, dim=0).float().numpy()
    return probs


def collect_attention(model, va, batch_size=256):
    rows = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(va["y"]), batch_size):
            bt, bv = va["xt"][i : i + batch_size], va["xi"][i : i + batch_size]
            bm = va["mt"][i : i + batch_size] if va.get("mt") is not None else None
            _, attn = model(text_x=bt, image_x=bv, text_mask=bm, return_attn=True)
            rows.append(attn.float().numpy())
    return np.concatenate(rows, axis=0)


def knn_probs_for_cfg(store, cfg, train_guids, query_guids, train_labels, flip_feats=None):
    """Weighted kNN posterior, optionally averaged over original + flipped query images."""
    p = knn_probs_from_store(store, cfg, train_guids, query_guids, train_labels)
    if flip_feats is not None:
        train_text = store.load(cfg["text"], train_guids)
        train_image = store.load(cfg["image"], train_guids)
        query_text = store.load(cfg["text"], query_guids)
        p_flip = knn_probabilities(
            train_text, train_image, train_labels, query_text, flip_feats,
            k=cfg.get("knn_k", 40), temperature=cfg.get("knn_temperature", 0.07),
            text_weight=cfg.get("knn_text_weight", 0.5),
        )
        return 0.5 * (p + p_flip)
    return p


def build_member_specs(cfg, data, default_n_models=5, default_seed=42):
    """Expand an optional ``ensemble_members`` list from best_config.json.

    Each member inherits the base config and may override ``model``, ``text``
    or any other config field via ``overrides``.  When no ensemble list is
    present a single CMA-Fusion member is returned (backwards compatible).
    """
    members = data.get("ensemble_members") if isinstance(data, dict) else None
    if not members:
        members = [{"name": "cma_clean", "model": cfg.get("model", "cma"), "weight": 1.0,
                    "n_models": default_n_models, "seed": default_seed, "overrides": {}}]
    specs = []
    for m in members:
        ov = dict(m.get("overrides", {}))
        if "model" in m:
            ov["model"] = m["model"]
        if "text" in m:
            ov["text"] = m["text"]
        mcfg = {**cfg, **ov}
        mcfg["model"] = m.get("model", mcfg.get("model", "cma"))
        specs.append({
            "name": m.get("name", mcfg["model"]),
            "model": mcfg["model"],
            "weight": float(m.get("weight", 1.0)),
            "n_models": int(m.get("n_models", default_n_models)),
            "seed": int(m.get("seed", default_seed)),
            "cfg": mcfg,
        })
    total_w = sum(max(s["weight"], 0.0) for s in specs) or 1.0
    for s in specs:
        s["weight"] = s["weight"] / total_w
    return specs


def suite_final(store, corpus, tr_idx, va_idx, labels, seeds):
    """Evaluate the tuned config (neural ensemble + kNN retrieval blend) on the held-out split.

    The ensemble is defined by ``ensemble_members`` in best_config.json (a
    single clean CMA-Fusion member when absent).  When ``final_epochs`` is
    set, each member is trained for that fixed number of epochs without early
    stopping on the evaluated validation split, matching deployment.
    """
    import json

    with open(os.path.join(ROOT, "outputs", "best_config.json"), encoding="utf-8") as f:
        best_data = json.load(f)
    best = best_data["config"]
    cfg = {**BASE, **best}
    cfg["threads"] = BASE["threads"]
    specs = build_member_specs(cfg, best_data, default_n_models=len(seeds), default_seed=min(seeds))
    fixed_epochs = best_data.get("final_epochs")
    use_knn = bool(cfg.get("use_knn", True))
    w_knn = float(cfg.get("knn_weight", 0.45))
    rows = corpus["train"]
    tr_guids = [rows[i]["guid"] for i in tr_idx]
    va_guids = [rows[i]["guid"] for i in va_idx]
    p_knn = (
        knn_probs_from_store(store, cfg, tr_guids, va_guids, labels[tr_idx])
        if use_knn
        else np.zeros((len(va_idx), len(LABELS)), dtype=np.float32)
    )
    per_neural, per_blend, seed_probs_nn, seed_probs_b, best_epochs = [], [], [], [], []
    attn_rows = []
    member_probs = {}
    t0 = time.time()
    for spec in specs:
        mcfg = {**spec["cfg"], "threads": BASE["threads"]}
        tr, va = prepare_run_data(store, corpus, tr_idx, va_idx, labels, mcfg)
        member_list = []
        for k in range(spec["n_models"]):
            seed = spec["seed"] + k
            run_cfg = dict(mcfg)
            if fixed_epochs:
                run_cfg["epochs"] = int(fixed_epochs)
                run_cfg["patience"] = 999
                res = train_model(run_cfg["model"], run_cfg, tr, va=None, seed=seed)
                best_epochs.append(int(fixed_epochs))
            else:
                res = train_model(run_cfg["model"], run_cfg, tr, va, seed=seed)
                best_epochs.append(res["best_epoch"])
            probs_n = predict_probs(res["model"], run_cfg["model"], va["xt"], va["xi"],
                                    xt_mask=va.get("mt"))
            if run_cfg["model"] == "cma" and run_cfg.get("text") == cfg.get("text"):
                attn_rows.append(collect_attention(res["model"], va))
            member_list.append(probs_n)
            met_n = compute_metrics(labels[va_idx], probs_n.argmax(1), probs_n)
            probs_b = blend_probs(probs_n, p_knn, w_knn) if use_knn else probs_n
            met_b = compute_metrics(labels[va_idx], probs_b.argmax(1), probs_b)
            per_neural.append(met_n)
            per_blend.append(met_b)
            seed_probs_nn.append(probs_n)
            seed_probs_b.append(probs_b)
        m_avg = np.mean(member_list, axis=0)
        member_probs[spec["name"]] = m_avg

    # Weighted member ensemble (matches deployment weights).
    ens_nn = sum(spec["weight"] * member_probs[spec["name"]] for spec in specs).astype(np.float32)
    ens_b = ens_nn if not use_knn else blend_probs(ens_nn, p_knn, w_knn)
    met_ens_n = compute_metrics(labels[va_idx], ens_nn.argmax(1), ens_nn)
    met_ens_b = compute_metrics(labels[va_idx], ens_b.argmax(1), ens_b)
    summary_seed_n = summarize(per_neural)
    summary_seed_b = summarize(per_blend)

    def ensemble_summary(met, per_seed):
        s = summarize(per_seed)
        s["accuracy"]["mean"] = met["accuracy"]
        s["macro_f1"]["mean"] = met["macro_f1"]
        s["weighted_f1"]["mean"] = met["weighted_f1"]
        for c in LABELS:
            s[f"f1_{c}"]["mean"] = met["per_class"][c]["f1"]
        s["confusion_matrix_ensemble"] = met["confusion_matrix"]
        s["best_epoch_mean"] = float(np.mean(best_epochs))
        return s

    summary_n = ensemble_summary(met_ens_n, per_neural)
    summary_b = ensemble_summary(met_ens_b, per_blend)
    out = {
        "name": "final_cma_knn_val",
        "description": "CMA-Fusion (Mixup a=0.4) ensemble + weighted kNN retrieval posterior blend",
        "config": cfg,
        "members": [{"name": s["name"], "model": s["model"], "weight": s["weight"],
                     "n_models": s["n_models"], "seed": s["seed"]} for s in specs],
        "final_epochs": fixed_epochs,
        "seeds": seeds,
        "knn": {**knn_cfg(cfg), "enabled": use_knn},
        "per_seed_neural": per_neural,
        "per_seed": per_blend,
        "summary_seed_neural": summary_seed_n,
        "summary_seed_blend": summary_seed_b,
        "summary_neural": summary_n,
        "summary": summary_b,
        "ensemble_neural": met_ens_n,
        "ensemble": met_ens_b,
        "member_val": {k: compute_metrics(labels[va_idx], v.argmax(1), v) for k, v in member_probs.items()},
        "time": round(time.time() - t0, 1),
    }
    save_json(out, os.path.join(RESULTS, "final_cma_knn_val.json"))
    if attn_rows:
        # average attention over ensemble members (ensemble-consistent analysis)
        attn_ens = np.mean(attn_rows, axis=0)
        np.savez(
            os.path.join(RESULTS, "final_cma_knn_val_probs.npz"),
            probs=ens_b.astype(np.float32),
            probs_neural=ens_nn.astype(np.float32),
            probs_knn=p_knn.astype(np.float32),
            idx=va_idx,
            labels=labels[va_idx],
            attn=attn_ens.astype(np.float32),
        )
    else:
        np.savez(
            os.path.join(RESULTS, "final_cma_knn_val_probs.npz"),
            probs=ens_b.astype(np.float32),
            probs_neural=ens_nn.astype(np.float32),
            probs_knn=p_knn.astype(np.float32),
            idx=va_idx,
            labels=labels[va_idx],
        )
    print(
        f"per-seed mean: neural acc={summary_seed_n['accuracy']['mean']:.4f}±{summary_seed_n['accuracy']['std']:.4f} "
        f"f1={summary_seed_n['macro_f1']['mean']:.4f} | +kNN acc={summary_seed_b['accuracy']['mean']:.4f}±{summary_seed_b['accuracy']['std']:.4f} "
        f"f1={summary_seed_b['macro_f1']['mean']:.4f}",
        flush=True,
    )
    print(
        f"ENSEMBLE     : neural acc={met_ens_n['accuracy']:.4f} f1={met_ens_n['macro_f1']:.4f} | "
        f"+kNN acc={met_ens_b['accuracy']:.4f} f1={met_ens_b['macro_f1']:.4f} "
        f"wF1={met_ens_b['weighted_f1']:.4f} ({out['time']}s)",
        flush=True,
    )
    return out


def run_oof_config(store, corpus, cfg, seeds, n_splits=5, split_seed=42,
                   fixed_epochs=None, cache_aug=None, name="cfg", save=True):
    """5-fold out-of-fold evaluation for an arbitrary config.

    For every fold the neural model and the kNN index are built using only the
    training part.  By default the held-out part is used for early stopping
    (epoch choice, shared by both branches) and evaluation.  With
    ``fixed_epochs`` no early stopping is performed: every model is trained for
    exactly that many epochs, so the evaluated fold is never touched during
    training (fully leakage-free estimate).  The kNN index never contains the
    evaluated samples.
    """
    labels = np.array([r["label"] for r in corpus["train"]])
    use_knn = bool(cfg.get("use_knn", True))
    w_knn = float(cfg.get("knn_weight", 0.45))
    rows = corpus["train"]
    use_tta = bool(cfg.get("tta_flip", False)) and os.path.exists(
        os.path.join(CACHE, "clip_image_flip0.npz")
    )
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=split_seed)
    oof_prob = np.zeros((len(labels), len(LABELS)), dtype=np.float32)
    oof_models = np.zeros((len(labels), len(LABELS)), dtype=np.float32)
    oof_knn = np.zeros((len(labels), len(LABELS)), dtype=np.float32)
    folds = np.full(len(labels), -1, dtype=np.int32)
    per_fold = []
    t0 = time.time()
    for fi, (f_tr, f_va) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        tr, va = prepare_run_data(store, corpus, f_tr, f_va, labels, cfg)
        clean_strategy = cfg.get("clean_dup", "none")
        if clean_strategy and clean_strategy != "none":
            tr_idx_knn, y_knn = clean_train_fold(
                rows, f_tr, clean_strategy, cfg.get("dup_key", "clean")
            )
        else:
            tr_idx_knn, y_knn = f_tr, labels[f_tr]
        tr_guids = [rows[i]["guid"] for i in tr_idx_knn]
        va_guids = [rows[i]["guid"] for i in f_va]
        xi_va_flip = torch.tensor(store.load("clip_image_flip0", va_guids), dtype=torch.float32) if use_tta else None
        p_knn = (
            knn_probs_for_cfg(store, cfg, tr_guids, va_guids, y_knn,
                              flip_feats=xi_va_flip.numpy() if use_tta else None)
            if use_knn
            else np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
        )
        cfg_run = dict(cfg)
        train_va = va
        if fixed_epochs is not None:
            cfg_run["epochs"] = int(fixed_epochs)
            train_va = None
        probs_n = np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
        for seed in seeds:
            res = train_model(cfg["model"], cfg_run, tr, train_va, seed=seed)
            pn = predict_probs(res["model"], cfg["model"], va["xt"], va["xi"],
                               xt_mask=va.get("mt"))
            if use_tta:
                pn = 0.5 * (pn + predict_probs(res["model"], cfg["model"], va["xt"], xi_va_flip,
                                               xt_mask=va.get("mt")))
            probs_n += pn
        probs_n /= len(seeds)
        probs_b = blend_probs(probs_n, p_knn, w_knn) if use_knn else probs_n
        oof_models[f_va] = probs_n
        oof_prob[f_va] = probs_b
        oof_knn[f_va] = p_knn
        folds[f_va] = fi
        met_n = compute_metrics(labels[f_va], probs_n.argmax(1), probs_n)
        met_b = compute_metrics(labels[f_va], probs_b.argmax(1), probs_b)
        met_k = compute_metrics(labels[f_va], p_knn.argmax(1), p_knn)
        per_fold.append(
            {
                "fold": fi,
                "accuracy_neural": met_n["accuracy"],
                "macro_f1_neural": met_n["macro_f1"],
                "accuracy_blend": met_b["accuracy"],
                "macro_f1_blend": met_b["macro_f1"],
                "accuracy_knn": met_k["accuracy"],
                "macro_f1_knn": met_k["macro_f1"],
            }
        )
    overall_n = compute_metrics(labels, oof_models.argmax(1), oof_models)
    overall_b = compute_metrics(labels, oof_prob.argmax(1), oof_prob)
    mean_n = {k: float(np.mean([f[f"{k}_neural"] for f in per_fold])) for k in ("accuracy", "macro_f1")}
    mean_b = {k: float(np.mean([f[f"{k}_blend"] for f in per_fold])) for k in ("accuracy", "macro_f1")}
    out = {
        "name": name,
        "description": f"{n_splits}-fold out-of-fold evaluation (seed={split_seed}) of {name}",
        "config": cfg,
        "seeds": list(seeds),
        "fixed_epochs": fixed_epochs,
        "n_splits": n_splits,
        "split_seed": split_seed,
        "knn": {**knn_cfg(cfg), "enabled": use_knn},
        "overall_neural": overall_n,
        "overall": overall_b,
        "fold_mean_neural": mean_n,
        "fold_mean_blend": mean_b,
        "per_fold": per_fold,
        "bootstrap_neural": bootstrap_ci(labels, oof_models.argmax(1), "accuracy"),
        "bootstrap_blend": bootstrap_ci(labels, oof_prob.argmax(1), "accuracy"),
        "mcnemar_neural_vs_blend": mcnemar_test(labels, oof_models.argmax(1), oof_prob.argmax(1)),
        "time": round(time.time() - t0, 1),
    }
    if save:
        save_json(out, os.path.join(RESULTS, f"oof_{name}.json"))
        np.savez(
            os.path.join(RESULTS, f"oof_{name}_probs.npz"),
            probs=oof_prob,
            probs_neural=oof_models,
            probs_knn=oof_knn,
            folds=folds,
            labels=labels,
        )
    print(
        f"[{name}] OOF neural: acc={overall_n['accuracy']:.4f} f1={overall_n['macro_f1']:.4f} | "
        f"blend: acc={overall_b['accuracy']:.4f} f1={overall_b['macro_f1']:.4f} ({out['time']}s)",
        flush=True,
    )
    return out


def suite_oof(store, corpus, tr_idx, va_idx, labels, seeds, n_splits=5, split_seed=42):
    """5-fold OOF evaluation of the tuned CMA-Fusion config + kNN blend."""
    import json

    with open(os.path.join(ROOT, "outputs", "best_config.json"), encoding="utf-8") as f:
        best = json.load(f)["config"]
    cfg = {**BASE, **best}
    cfg["threads"] = BASE["threads"]
    out = run_oof_config(store, corpus, cfg, seeds, n_splits=n_splits, split_seed=split_seed,
                         name="cma_knn")
    out["description"] = (
        f"{n_splits}-fold out-of-fold evaluation (seed={split_seed}) of CMA-Fusion ensemble and kNN blend"
    )
    save_json(out, os.path.join(RESULTS, "oof_cma_knn.json"))
    # legacy combined artifact used by tests / report
    shutil_copy_probs("oof_cma_knn_probs.npz")
    return out


def shutil_copy_probs(name):
    import shutil

    src = os.path.join(RESULTS, name)
    if os.path.exists(src):
        return src
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True, choices=["main", "tuning", "ablation", "final", "oof", "all"])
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
    if args.suite in ("oof", "all"):
        suite_oof(store, corpus, tr_idx, va_idx, labels, seeds)


if __name__ == "__main__":
    main()
