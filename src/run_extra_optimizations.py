"""Extra optimisation experiments closing the remaining items of the
analysis document:

  * validation-split screening (2 seeds, early stopping) for the
    bootstrapping loss and crop / jitter image augmentations
  * 5-fold fixed-epoch OOF evaluation of retrieval on CMA hidden features
    and on a supervised (Fisher LDA) metric projection
  * model-level temperature calibration fitted on an inner validation split
    (never touching the outer evaluated fold)

The OOF outputs follow the same JSON/NPZ schema as ``run_oof_config`` so they
can be consumed by the report and by ``knn_grid`` / ``ensemble_oof``.

Examples:
    python -m src.run_extra_optimizations screen --name loss_bootstrap \
        --overrides '{"loss": "bootstrap", "bootstrap_beta": 0.8}'
    python -m src.run_extra_optimizations knn_temp --fixed_epochs 6
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, load_json, save_json  # noqa: E402
from src.retrieval import (  # noqa: E402
    apply_temperature,
    blend_probs,
    fit_temperature,
    knn_cfg,
    knn_from_embeddings,
    knn_probs_from_store,
    lda_metric_knn_probs,
)
from src.run_experiments import (  # noqa: E402
    BASE,
    CACHE,
    RESULTS,
    load_split,
    predict_probs,
    prepare_run_data,
)
from src.noise import clean_train_fold, confident_learning_filter  # noqa: E402
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from src.train import FeatureStore, compute_metrics, evaluate, to_tensors, train_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_base_cfg():
    path = os.path.join(ROOT, "outputs", "best_config.json")
    cfg = dict(BASE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f).get("config", {}))
    return cfg


def cmd_screen(args):
    """Validation-split candidate screening (same protocol as screen_opt.json)."""
    overrides = json.loads(args.overrides) if args.overrides else {}
    cfg = {**BASE, "mixup_alpha": 0.4, **overrides}
    cfg["threads"] = args.threads
    torch.set_num_threads(args.threads)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    tr_idx, va_idx, labels = load_split(corpus, seed=42, val_ratio=0.2)
    store = FeatureStore(CACHE)
    t0 = time.time()
    tr, va = prepare_run_data(store, corpus, tr_idx, va_idx, labels, cfg)
    per_seed, best_epochs = [], []
    for seed in [42, 43]:
        res = train_model(cfg["model"], cfg, tr, va, seed=seed)
        met = evaluate(res["model"], cfg["model"], va["xt"], va["xi"], va["y"],
                       xt_mask=va.get("mt"))
        per_seed.append(met)
        best_epochs.append(res["best_epoch"])
    acc = np.array([m["accuracy"] for m in per_seed])
    f1 = np.array([m["macro_f1"] for m in per_seed])
    entry = {
        "acc_mean": float(acc.mean()), "acc_std": float(acc.std()),
        "f1_mean": float(f1.mean()), "f1_std": float(f1.std()),
        "epochs": best_epochs, "time": round(time.time() - t0, 1),
        "config": {k: cfg[k] for k in overrides},
    }
    path = os.path.join(RESULTS, "screen_opt.json")
    screen = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            screen = json.load(f)
    screen[args.name] = entry
    save_json(screen, path)
    print(f"[screen] {args.name}: acc={acc.mean():.4f}±{acc.std():.4f} "
          f"f1={f1.mean():.4f}±{f1.std():.4f} epochs={best_epochs} "
          f"({entry['time']}s)", flush=True)


def _nll(probs, labels):
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def _ece(probs, labels, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            err += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(err)


def _oof_payload(name, description, cfg, seeds, fixed_epochs, n_splits, split_seed,
                 labels, folds, probs_nn, probs_blend, probs_knn, w_knn, extra=None):
    oof_nn = probs_nn.astype(np.float32)
    oof_b = probs_blend.astype(np.float32)
    oof_k = probs_knn.astype(np.float32)
    per_fold = []
    for fi in range(n_splits):
        m = folds == fi
        met_n = compute_metrics(labels[m], oof_nn[m].argmax(1), oof_nn[m])
        met_b = compute_metrics(labels[m], oof_b[m].argmax(1), oof_b[m])
        met_k = compute_metrics(labels[m], oof_k[m].argmax(1), oof_k[m])
        per_fold.append({
            "fold": fi,
            "accuracy_neural": met_n["accuracy"], "macro_f1_neural": met_n["macro_f1"],
            "accuracy_blend": met_b["accuracy"], "macro_f1_blend": met_b["macro_f1"],
            "accuracy_knn": met_k["accuracy"], "macro_f1_knn": met_k["macro_f1"],
        })
    overall_n = compute_metrics(labels, oof_nn.argmax(1), oof_nn)
    overall_b = compute_metrics(labels, oof_b.argmax(1), oof_b)
    mean_n = {k: float(np.mean([f[f"{k}_neural"] for f in per_fold])) for k in ("accuracy", "macro_f1")}
    mean_b = {k: float(np.mean([f[f"{k}_blend"] for f in per_fold])) for k in ("accuracy", "macro_f1")}
    out = {
        "name": name,
        "description": description,
        "config": cfg,
        "seeds": list(seeds),
        "fixed_epochs": fixed_epochs,
        "n_splits": n_splits,
        "split_seed": split_seed,
        "knn": {**knn_cfg(cfg), "enabled": True, "knn_weight": float(w_knn)},
        "overall_neural": overall_n,
        "overall": overall_b,
        "fold_mean_neural": mean_n,
        "fold_mean_blend": mean_b,
        "per_fold": per_fold,
        "bootstrap_neural": bootstrap_ci(labels, oof_nn.argmax(1), "accuracy"),
        "bootstrap_blend": bootstrap_ci(labels, oof_b.argmax(1), "accuracy"),
        "mcnemar_neural_vs_blend": mcnemar_test(labels, oof_nn.argmax(1), oof_b.argmax(1)),
    }
    if extra:
        out.update(extra)
    save_json(out, os.path.join(RESULTS, f"oof_{name}.json"))
    np.savez(
        os.path.join(RESULTS, f"oof_{name}_probs.npz"),
        probs=oof_b, probs_neural=oof_nn, probs_knn=oof_k,
        folds=folds, labels=labels,
    )
    print(f"[{name}] OOF neural: acc={overall_n['accuracy']:.4f} f1={overall_n['macro_f1']:.4f} | "
          f"blend: acc={overall_b['accuracy']:.4f} f1={overall_b['macro_f1']:.4f}", flush=True)
    return out


def cmd_knn_temp(args):
    """OOF comparison of retrieval space (raw vs hidden vs LDA) and temperature calibration."""
    seeds = [int(s) for s in args.seeds.split(",")]
    overrides = json.loads(args.overrides) if args.overrides else {}
    cfg = {**load_base_cfg(), **overrides}
    cfg["threads"] = args.threads
    cfg["use_knn"] = True
    torch.set_num_threads(args.threads)
    fixed_epochs = args.fixed_epochs
    results_dir = RESULTS
    os.makedirs(results_dir, exist_ok=True)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    labels = np.array([r["label"] for r in rows])
    store = FeatureStore(CACHE)
    w_knn = float(cfg.get("knn_weight", 0.45))
    k_nn = int(cfg.get("knn_k", 40))
    tau = float(cfg.get("knn_temperature", 0.07))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n = len(labels)
    oof_nn = np.zeros((n, len(LABELS)), dtype=np.float32)
    oof_knn_raw = np.zeros_like(oof_nn)
    oof_knn_h = np.zeros_like(oof_nn)
    oof_knn_l = np.zeros_like(oof_nn)
    oof_knn_h_l = np.zeros_like(oof_nn)
    oof_nn_t = np.zeros_like(oof_nn)
    folds = np.full(n, -1, dtype=np.int32)
    temp_info = []
    t0 = time.time()
    for fi, (f_tr, f_va) in enumerate(skf.split(np.zeros(n), labels)):
        tr, va = prepare_run_data(store, corpus, f_tr, f_va, labels, cfg)
        tr_guids = [rows[i]["guid"] for i in f_tr]
        va_guids = [rows[i]["guid"] for i in f_va]
        p_knn_raw = knn_probs_from_store(store, cfg, tr_guids, va_guids, labels[f_tr])
        p_nn_s = np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
        p_h_s = np.zeros_like(p_nn_s)
        p_l_s = np.zeros_like(p_nn_s)
        for seed in seeds:
            res = train_model(cfg["model"], {**cfg, "epochs": int(fixed_epochs)}, tr, None, seed=seed)
            p_val, f_val_h = predict_probs(res["model"], cfg["model"], va["xt"], va["xi"],
                                           xt_mask=va.get("mt"), return_features=True)
            _, f_tr_h = predict_probs(res["model"], cfg["model"], tr["xt"], tr["xi"],
                                      xt_mask=tr.get("mt"), return_features=True)
            p_nn_s += p_val
            p_h_s += knn_from_embeddings(f_tr_h, labels[f_tr], f_val_h, k=k_nn, temperature=tau)
            p_l_s += lda_metric_knn_probs(f_tr_h, labels[f_tr], f_val_h, k=k_nn, temperature=tau)
        p_nn = p_nn_s / len(seeds)
        p_h = p_h_s / len(seeds)
        p_l = p_l_s / len(seeds)
        p_hl = 0.5 * (p_h + p_l)
        # model-level temperature calibration on an inner validation split of the training fold
        inner = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=1000 + fi)
        itr_rel, iva_rel = next(inner.split(np.zeros(len(f_tr)), labels[f_tr]))
        itr, iva = f_tr[itr_rel], f_tr[iva_rel]
        tr_in, va_in = prepare_run_data(store, corpus, itr, iva, labels, cfg)
        res_in = train_model(cfg["model"], {**cfg, "epochs": int(fixed_epochs)}, tr_in, None, seed=seeds[0])
        p_in = predict_probs(res_in["model"], cfg["model"], va_in["xt"], va_in["xi"], xt_mask=va_in.get("mt"))
        T = fit_temperature(p_in, labels[iva])
        p_nn_T = apply_temperature(p_nn, T)
        temp_info.append({"fold": fi, "temperature": T,
                          "inner_nll_raw": _nll(p_in, labels[iva]),
                          "inner_nll_cal": _nll(apply_temperature(p_in, T), labels[iva])})
        oof_nn[f_va] = p_nn
        oof_knn_raw[f_va] = p_knn_raw
        oof_knn_h[f_va] = p_h
        oof_knn_l[f_va] = p_l
        oof_knn_h_l[f_va] = p_hl
        oof_nn_t[f_va] = p_nn_T
        folds[f_va] = fi
        print(f"[knn_temp] fold {fi}: T={T:.3f} hidden knn acc={compute_metrics(labels[f_va], p_h.argmax(1), p_h)['accuracy']:.4f} "
              f"lda knn acc={compute_metrics(labels[f_va], p_l.argmax(1), p_l)['accuracy']:.4f}", flush=True)

    t_extra = round(time.time() - t0, 1)
    def sweep(p, pk):
        out = {}
        for w in (0.3, 0.35, 0.4, 0.45, 0.5):
            b = blend_probs(p, pk, w)
            met = compute_metrics(labels, b.argmax(1), b)
            out[str(w)] = {"accuracy": met["accuracy"], "macro_f1": met["macro_f1"]}
        return out

    _oof_payload("opt_knn_raw_w04", "Baseline: raw-embedding kNN blend (fixed epochs)",
                 cfg, seeds, fixed_epochs, 5, 42, labels, folds,
                 oof_nn, blend_probs(oof_nn, oof_knn_raw, w_knn), oof_knn_raw, w_knn,
                 extra={"time": t_extra})
    _oof_payload("opt_knn_hidden", "kNN retrieval on CMA hidden features (pre-head 640-d) blend",
                 {**cfg, "knn_feature_space": "cma_hidden"}, seeds, fixed_epochs, 5, 42, labels, folds,
                 oof_nn, blend_probs(oof_nn, oof_knn_h, w_knn), oof_knn_h, w_knn,
                 extra={"weight_sweep": sweep(oof_nn, oof_knn_h), "time": t_extra})
    _oof_payload("opt_knn_lda", "kNN retrieval on Fisher-LDA supervised metric projection of CMA hidden features",
                 {**cfg, "knn_feature_space": "cma_hidden_lda"}, seeds, fixed_epochs, 5, 42, labels, folds,
                 oof_nn, blend_probs(oof_nn, oof_knn_l, w_knn), oof_knn_l, w_knn,
                 extra={"weight_sweep": sweep(oof_nn, oof_knn_l), "time": t_extra})
    _oof_payload("opt_knn_hidden_lda_avg", "Average of CMA-hidden and LDA-metric kNN posteriors",
                 {**cfg, "knn_feature_space": "cma_hidden+lda"}, seeds, fixed_epochs, 5, 42, labels, folds,
                 oof_nn, blend_probs(oof_nn, oof_knn_h_l, w_knn), oof_knn_h_l, w_knn,
                 extra={"time": t_extra})
    _oof_payload("opt_temp_cal", "Inner-val fitted temperature calibration of neural probs before kNN blend",
                 cfg, seeds, fixed_epochs, 5, 42, labels, folds,
                 oof_nn, blend_probs(oof_nn_t, oof_knn_raw, w_knn), oof_knn_raw, w_knn,
                 extra={
                     "temperatures": temp_info,
                     "nll_raw": _nll(oof_nn, labels),
                     "nll_cal": _nll(oof_nn_t, labels),
                     "ece_raw": _ece(oof_nn, labels),
                     "ece_cal": _ece(oof_nn_t, labels),
                     "time": t_extra,
                 })


def _prepare_custom(store, corpus, tr_idx, y_tr, va_idx, labels, cfg):
    """Prepare tensors with custom (already cleaned) training indices / labels."""
    rows = corpus["train"]
    all_guids = [r["guid"] for r in rows]
    tr_guids = [all_guids[int(i)] for i in tr_idx]
    va_guids = [all_guids[int(i)] for i in va_idx]
    xt_tr = store.load(cfg["text"], tr_guids)
    xi_tr = store.load(cfg["image"], tr_guids)
    xt_va = store.load(cfg["text"], va_guids)
    xi_va = store.load(cfg["image"], va_guids)
    tr = to_tensors(xt_tr, xi_tr, np.asarray(y_tr))
    va = to_tensors(xt_va, xi_va, labels[va_idx])
    return tr, va, tr_guids, va_guids


def cmd_confident(args):
    """5-fold OOF validation of confident-learning / low-confidence cleaning.

    Inside every outer fold, inner 4-fold OOF probabilities are computed on the
    outer training fold only; the cleaning decision is based on these inner OOF
    probabilities and applied to the training fold (and to the kNN index);
    the outer validation fold is never touched until evaluation.
    """
    seeds = [int(s) for s in args.seeds.split(",")]
    overrides = json.loads(args.overrides) if args.overrides else {}
    cfg = {**load_base_cfg(), **overrides}
    cfg["threads"] = args.threads
    cfg["use_knn"] = True
    torch.set_num_threads(args.threads)
    fixed_epochs = int(args.fixed_epochs)
    thr = float(args.threshold)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    labels = np.array([r["label"] for r in rows])
    store = FeatureStore(CACHE)
    w_knn = float(cfg.get("knn_weight", 0.45))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n = len(labels)
    names = ["cl_conf_clean", "cl_conf_relabel", "cl_lowconf_drop"]
    acc_nn = {k: np.zeros((n, len(LABELS)), dtype=np.float32) for k in names}
    acc_knn = {k: np.zeros((n, len(LABELS)), dtype=np.float32) for k in names}
    folds = np.full(n, -1, dtype=np.int32)
    counts = {k: [] for k in names}
    t0 = time.time()
    for fi, (f_tr, f_va) in enumerate(skf.split(np.zeros(n), labels)):
        # inner 4-fold OOF probabilities on the outer training fold only
        p_oof = np.zeros((n, len(LABELS)), dtype=np.float32)
        inner_skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=4200 + fi)
        for itr, iva in inner_skf.split(np.zeros(len(f_tr)), labels[f_tr]):
            in_tr, in_va = f_tr[itr], f_tr[iva]
            tr_in, va_in = prepare_run_data(store, corpus, in_tr, in_va, labels, cfg)
            res = train_model(cfg["model"], {**cfg, "epochs": fixed_epochs}, tr_in, None,
                              seed=seeds[0])
            p_oof[in_va] = predict_probs(res["model"], cfg["model"], va_in["xt"], va_in["xi"],
                                         xt_mask=va_in.get("mt"))
        va_idx = f_va
        for name, strat in [("cl_conf_clean", "confident_clean"),
                            ("cl_conf_relabel", "confident_relabel")]:
            kept, y_new = clean_train_fold(rows, f_tr, strat, mode=cfg.get("dup_key", "clean"),
                                           prob=p_oof, low_conf_threshold=thr)
            dropped = int(len(f_tr) - len(kept))
            relabeled = int(np.sum(y_new != labels[kept])) if len(kept) else 0
            counts[name].append({"fold": fi, "dropped": dropped, "relabeled": relabeled})
            tr_c, va_c, tr_guids, va_guids = _prepare_custom(store, corpus, kept, y_new, f_va, labels, cfg)
            p_knn = knn_probs_from_store(store, cfg, tr_guids, va_guids, y_new)
            p_nn = np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
            for seed in seeds:
                res = train_model(cfg["model"], {**cfg, "epochs": fixed_epochs}, tr_c, None, seed=seed)
                p_nn += predict_probs(res["model"], cfg["model"], va_c["xt"], va_c["xi"])
            p_nn /= len(seeds)
            acc_nn[name][f_va] = p_nn
            acc_knn[name][f_va] = p_knn
        # global low-confidence screening (all samples, not only duplicates)
        keep_mask = confident_learning_filter(p_oof[f_tr], labels[f_tr], threshold=thr)
        kept = f_tr[keep_mask]
        y_new = labels[kept]
        counts["cl_lowconf_drop"].append({"fold": fi, "dropped": int(len(f_tr) - len(kept))})
        tr_c, va_c, tr_guids, va_guids = _prepare_custom(store, corpus, kept, y_new, f_va, labels, cfg)
        p_knn = knn_probs_from_store(store, cfg, tr_guids, va_guids, y_new)
        p_nn = np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
        for seed in seeds:
            res = train_model(cfg["model"], {**cfg, "epochs": fixed_epochs}, tr_c, None, seed=seed)
            p_nn += predict_probs(res["model"], cfg["model"], va_c["xt"], va_c["xi"])
        p_nn /= len(seeds)
        acc_nn["cl_lowconf_drop"][f_va] = p_nn
        acc_knn["cl_lowconf_drop"][f_va] = p_knn
        folds[f_va] = fi
        print(f"[confident] fold {fi} counts={ {k: counts[k][-1] for k in names} }", flush=True)
    t_extra = round(time.time() - t0, 1)
    desc = {
        "cl_conf_clean": "Confident learning (inner-fold OOF probs): drop low-confidence conflicting duplicates",
        "cl_conf_relabel": "Confident learning (inner-fold OOF probs): relabel low-confidence conflicting duplicates to majority",
        "cl_lowconf_drop": f"Low-confidence screening: drop all samples with OOF p_true < {thr}",
    }
    for name in names:
        _oof_payload(f"opt_{name}", desc[name], {**cfg, "clean_dup": name, "clean_threshold": thr},
                     seeds, fixed_epochs, 5, 42, labels, folds,
                     acc_nn[name], blend_probs(acc_nn[name], acc_knn[name], w_knn), acc_knn[name], w_knn,
                     extra={"clean_counts": counts[name], "time": t_extra})


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threads", type=int, default=8)
    ps = sub.add_parser("screen", parents=[common])
    ps.add_argument("--name", required=True)
    ps.add_argument("--overrides", default="{}")
    ps.set_defaults(func=cmd_screen)
    pk = sub.add_parser("knn_temp", parents=[common])
    pk.add_argument("--seeds", default="42,43")
    pk.add_argument("--fixed_epochs", type=int, default=6)
    pk.add_argument("--overrides", default="{}")
    pk.set_defaults(func=cmd_knn_temp)
    pc = sub.add_parser("confident", parents=[common])
    pc.add_argument("--seeds", default="42,43")
    pc.add_argument("--fixed_epochs", type=int, default=6)
    pc.add_argument("--threshold", type=float, default=0.5)
    pc.add_argument("--overrides", default="{}")
    pc.set_defaults(func=cmd_confident)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
