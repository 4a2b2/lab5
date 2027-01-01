"""OOF sensitivity grid for the kNN retrieval branch and its blend weight.

Reuses the saved OOF neural probabilities and fold assignment from
``oof_*_probs.npz``; no neural model is retrained.  For every fold, the kNN
index is built only on that fold's training samples (strictly isolated).

Reports:
  * the full grid of (k, tau, alpha, w) OOF Accuracy / Macro-F1,
  * the fixed plateau-middle configuration from best_config.json,
  * a leave-one-fold-out (LOFO) hyper-parameter selection estimate: for each
    fold the configuration is chosen on the other four folds and evaluated on
    the held-out fold (conservative, removes selection optimism).
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, load_json, save_json  # noqa: E402
from src.retrieval import l2_normalize  # noqa: E402
from src.train import FeatureStore, compute_metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")


def parse_list(text, cast=float):
    return [cast(x) for x in text.split(",") if x.strip() != ""]


def run_grid(corpus, store, cfg, probs_npz, ks, taus, alphas, ws):
    rows = corpus["train"]
    guids = [r["guid"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    arr = np.load(probs_npz)
    folds = arr["folds"].astype(np.int64)
    if "labels" in arr.files and len(arr["labels"]) == len(labels):
        labels_eval = arr["labels"].astype(np.int64)
    else:
        labels_eval = labels
    probs_nn = arr["probs_neural"].astype(np.float32)
    n_splits = int(folds.max()) + 1
    t_all = l2_normalize(store.load(cfg["text"], guids))
    i_all = l2_normalize(store.load(cfg["image"], guids))
    k_max = max(ks)
    # knn_probs[(k, tau, alpha)] -> (N, 3)
    knn_probs = {}
    for f in range(n_splits):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]
        y_tr = labels[tr_idx]
        for alpha in alphas:
            sim = alpha * (t_all[va_idx] @ t_all[tr_idx].T) + (1.0 - alpha) * (i_all[va_idx] @ i_all[tr_idx].T)
            idx = np.argpartition(-sim, kth=k_max - 1, axis=1)[:, :k_max]
            r = np.arange(len(va_idx))[:, None]
            sel = sim[r, idx]
            order = np.argsort(-sel, axis=1)
            idx = idx[r, order]
            sel = sel[r, order]
            for k in ks:
                idx_k = idx[:, :k]
                lab_k = y_tr[idx_k]  # (Nq, k)
                sim_k = sel[:, :k]
                for tau in taus:
                    w = np.exp((sim_k - sim_k[:, :1]) / tau)
                    probs = np.stack([(w * (lab_k == c)).sum(axis=1) for c in range(len(LABELS))], axis=1)
                    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
                    key = (k, tau, alpha)
                    if key not in knn_probs:
                        knn_probs[key] = np.zeros((len(labels), len(LABELS)), dtype=np.float32)
                    knn_probs[key][va_idx] = probs.astype(np.float32)
    records = []
    for (k, tau, alpha), p_knn in knn_probs.items():
        for w in ws:
            p = (1.0 - w) * probs_nn + w * p_knn
            pred = p.argmax(1)
            met = compute_metrics(labels_eval, pred, p)
            per_fold_acc = [float((pred[folds == f] == labels_eval[folds == f]).mean()) for f in range(n_splits)]
            records.append({
                "k": k, "tau": tau, "alpha": alpha, "w": w,
                "accuracy": met["accuracy"], "macro_f1": met["macro_f1"],
                "per_fold_accuracy": per_fold_acc,
            })
    return labels_eval, folds, probs_nn, records, n_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default=os.path.join(RESULTS, "oof_cma_knn_probs.npz"))
    p.add_argument("--out", default=os.path.join(RESULTS, "knn_grid_oof.json"))
    p.add_argument("--ks", default="20,30,40,60")
    p.add_argument("--taus", default="0.05,0.07,0.1")
    p.add_argument("--alphas", default="0.4,0.5,0.6")
    p.add_argument("--ws", default="0.3,0.35,0.4,0.45,0.5")
    args = p.parse_args()

    cfg = load_json(os.path.join(ROOT, "outputs", "best_config.json"))["config"]
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    store = FeatureStore(CACHE)
    ks = parse_list(args.ks, int)
    taus = parse_list(args.taus, float)
    alphas = parse_list(args.alphas, float)
    ws = parse_list(args.ws, float)
    # ensure the plateau-middle config is represented exactly
    for val, lst in [(int(cfg.get("knn_k", 40)), ks), (float(cfg.get("knn_temperature", 0.07)), taus),
                     (float(cfg.get("knn_text_weight", 0.5)), alphas), (float(cfg.get("knn_weight", 0.45)), ws)]:
        if val not in lst:
            lst.append(val)
    labels_eval, folds, probs_nn, records, n_splits = run_grid(
        corpus, store, cfg, args.probs, sorted(set(ks)), sorted(set(taus)), sorted(set(alphas)), sorted(set(ws))
    )
    accs = np.array([r["accuracy"] for r in records])
    best_acc = max(records, key=lambda r: (r["accuracy"], r["macro_f1"]))
    best_f1 = max(records, key=lambda r: (r["macro_f1"], r["accuracy"]))
    fixed_key = (int(cfg.get("knn_k", 40)), float(cfg.get("knn_temperature", 0.07)),
                 float(cfg.get("knn_text_weight", 0.5)), float(cfg.get("knn_weight", 0.45)))
    fixed = next(r for r in records if (r["k"], r["tau"], r["alpha"], r["w"]) == fixed_key)

    # leave-one-fold-out selection: choose config on the other folds, evaluate on held-out fold
    lofo_preds = np.zeros(len(labels_eval), dtype=np.int64)
    lofo_choice = []
    for f in range(n_splits):
        best = max(records, key=lambda r: (
            float(np.mean([r["per_fold_accuracy"][g] for g in range(n_splits) if g != f])),
            r["macro_f1"],
        ))
        p = blend_cache = None
        # recompute fold predictions using chosen config is equivalent to re-running grid for that fold;
        # we stored per-fold accuracy only, so rebuild predictions via fold_acc below.
        lofo_choice.append({"fold": f, "k": best["k"], "tau": best["tau"], "alpha": best["alpha"], "w": best["w"],
                            "train_fold_acc": float(np.mean([best["per_fold_accuracy"][g] for g in range(n_splits) if g != f])),
                            "heldout_fold_acc": float(best["per_fold_accuracy"][f])})
    lofo_acc = float(np.mean([c["heldout_fold_acc"] for c in lofo_choice]))
    out = {
        "description": "OOF sensitivity grid of kNN retrieval hyper-parameters (fixed neural OOF probs)",
        "n_splits": n_splits,
        "neural_accuracy": float((probs_nn.argmax(1) == labels_eval).mean()),
        "fixed_plateau_middle": fixed,
        "best_accuracy_config": best_acc,
        "best_macro_f1_config": best_f1,
        "grid_accuracy_min": float(accs.min()),
        "grid_accuracy_max": float(accs.max()),
        "grid_accuracy_mean": float(accs.mean()),
        "lofo_selection_accuracy": lofo_acc,
        "lofo_per_fold_choice": lofo_choice,
        "grid": records,
    }
    save_json(out, args.out)
    print(f"grid n={len(records)} acc range {accs.min()*100:.2f}%–{accs.max()*100:.2f}% "
          f"fixed plateau={fixed['accuracy']*100:.2f}% best={best_acc['accuracy']*100:.2f}% "
          f"LOFO={lofo_acc*100:.2f}%")


if __name__ == "__main__":
    main()
