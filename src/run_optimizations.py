"""Optimisation experiments driven by the analysis report:

  * token-level attention pooling on the cached tweet-RoBERTa token sequence
  * label-noise governance (duplicate-conflict cleaning) and robust losses
  * EMA weight averaging, fixed-epoch and select-metric sweeps
  * nested early stopping (inner validation fold, outer held-out fold)
  * complementary ensemble members and TTA with flipped images

All decisions are validated with 5-fold out-of-fold (OOF) estimates so that
single-split noise does not drive configuration choices.

Examples:
    python -m src.run_optimizations oof --name opt_tokens --fixed_epochs 10 \
        --overrides '{"text_input": "tokens", "token_pool_residual": true}'
    python -m src.run_optimizations epochs --epochs 6,8,10,12 --seeds 42,43
    python -m src.run_optimizations nested --seeds 42,43
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, load_json, save_json  # noqa: E402
from src.retrieval import blend_probs, knn_probs_from_store  # noqa: E402
from src.run_experiments import (  # noqa: E402
    BASE,
    CACHE,
    RESULTS,
    load_split,
    predict_probs,
    prepare_run_data,
    run_oof_config,
)
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from src.train import FeatureStore, compute_metrics, train_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_base_cfg():
    path = os.path.join(ROOT, "outputs", "best_config.json")
    cfg = dict(BASE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            cfg.update(json.load(f).get("config", {}))
    else:
        cfg.update({"mixup_alpha": 0.4})
    return cfg


def parse_overrides(text):
    return json.loads(text) if text else {}


def cmd_oof(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = {**load_base_cfg(), **parse_overrides(args.overrides)}
    cfg["threads"] = args.threads
    torch.set_num_threads(args.threads)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    store = FeatureStore(CACHE)
    fixed = args.fixed_epochs if args.fixed_epochs > 0 else None
    name = args.name
    out = run_oof_config(store, corpus, cfg, seeds, n_splits=args.n_splits,
                         fixed_epochs=fixed, name=name, save=True)
    save_json(out, os.path.join(RESULTS, f"oof_{name}.json"))


def cmd_epochs(args):
    epochs = [int(e) for e in args.epochs.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    base = load_base_cfg()
    base["threads"] = args.threads
    torch.set_num_threads(args.threads)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    store = FeatureStore(CACHE)
    path = os.path.join(RESULTS, "opt_epoch_sweep.json")
    prev = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prev = json.load(f).get("summary", {})
    summary = {**prev}
    for ep in epochs:
        name = f"opt_fixed_ep{ep}"
        out = run_oof_config(store, corpus, base, seeds, n_splits=5,
                             fixed_epochs=ep, name=name, save=True)
        summary[str(ep)] = {
            "neural_acc": out["overall_neural"]["accuracy"],
            "neural_f1": out["overall_neural"]["macro_f1"],
            "blend_acc": out["overall"]["accuracy"],
            "blend_f1": out["overall"]["macro_f1"],
        }
    summary = {str(k): v for k, v in sorted(summary.items(), key=lambda kv: int(kv[0]))}
    save_json({"epochs": sorted(int(k) for k in summary), "seeds": seeds, "summary": summary}, path)
    print("epoch sweep:", json.dumps(summary, indent=2), flush=True)


def cmd_nested(args):
    """Nested early stopping: inner split chooses epoch; outer fold evaluates.

    For each outer fold the model is first trained on an inner-train split with
    early stopping on an inner-validation split; the selected epoch is then
    used to retrain on the full outer-train fold and evaluate on the outer
    validation fold (which was never used for epoch selection).
    """
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = {**load_base_cfg(), **parse_overrides(args.overrides)}
    cfg["threads"] = args.threads
    torch.set_num_threads(args.threads)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    labels = np.array([r["label"] for r in rows])
    store = FeatureStore(CACHE)
    from sklearn.model_selection import StratifiedKFold

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_nn = np.zeros((len(rows), len(LABELS)), dtype=np.float32)
    oof_blend = np.zeros_like(oof_nn)
    per_fold = []
    use_knn = bool(cfg.get("use_knn", True))
    w_knn = float(cfg.get("knn_weight", 0.45))
    for fi, (f_tr, f_va) in enumerate(skf.split(np.zeros(len(rows)), labels)):
        epochs_chosen = []
        probs_n = np.zeros((len(f_va), len(LABELS)), dtype=np.float32)
        inner = StratifiedShuffleSplit(n_splits=1, test_size=args.inner_val_ratio, random_state=fi)
        inner_tr_rel, inner_va_rel = next(inner.split(np.zeros(len(f_tr)), labels[f_tr]))
        for seed in seeds:
            # stage 1: choose epoch on inner validation split
            itr, iva = f_tr[inner_tr_rel], f_tr[inner_va_rel]
            tr_i, va_i = prepare_run_data(store, corpus, itr, iva, labels, cfg)
            res = train_model(cfg["model"], cfg, tr_i, va_i, seed=seed)
            best_ep = int(res["best_epoch"])
            epochs_chosen.append(best_ep)
            # stage 2: retrain on full outer-train fold for the chosen epochs, then evaluate outer fold
            cfg_fixed = {**cfg, "epochs": best_ep}
            tr_f, va_f = prepare_run_data(store, corpus, f_tr, f_va, labels, cfg)
            res2 = train_model(cfg["model"], cfg_fixed, tr_f, va=None, seed=seed)
            probs_n += predict_probs(res2["model"], cfg["model"], va_f["xt"], va_f["xi"],
                                     xt_mask=va_f.get("mt"))
        probs_n /= len(seeds)
        tr_guids = [rows[i]["guid"] for i in f_tr]
        va_guids = [rows[i]["guid"] for i in f_va]
        p_knn = (knn_probs_from_store(store, cfg, tr_guids, va_guids, labels[f_tr])
                 if use_knn else np.zeros_like(probs_n))
        probs_b = blend_probs(probs_n, p_knn, w_knn) if use_knn else probs_n
        oof_nn[f_va] = probs_n
        oof_blend[f_va] = probs_b
        met_n = compute_metrics(labels[f_va], probs_n.argmax(1), probs_n)
        met_b = compute_metrics(labels[f_va], probs_b.argmax(1), probs_b)
        per_fold.append({
            "fold": fi, "chosen_epochs": epochs_chosen,
            "accuracy_neural": met_n["accuracy"], "macro_f1_neural": met_n["macro_f1"],
            "accuracy_blend": met_b["accuracy"], "macro_f1_blend": met_b["macro_f1"],
        })
        print(f"nested fold {fi}: epochs={epochs_chosen} neural acc={met_n['accuracy']:.4f} "
              f"blend acc={met_b['accuracy']:.4f}", flush=True)
    overall_n = compute_metrics(labels, oof_nn.argmax(1), oof_nn)
    overall_b = compute_metrics(labels, oof_blend.argmax(1), oof_blend)
    out = {
        "name": "opt_nested_stopping",
        "description": "Nested early stopping: inner-val selects epoch, retrain on outer-train, evaluate outer-val",
        "config": cfg,
        "seeds": seeds,
        "inner_val_ratio": args.inner_val_ratio,
        "overall_neural": overall_n,
        "overall": overall_b,
        "per_fold": per_fold,
        "bootstrap_neural": bootstrap_ci(labels, oof_nn.argmax(1), "accuracy"),
        "bootstrap_blend": bootstrap_ci(labels, oof_blend.argmax(1), "accuracy"),
        "mcnemar_neural_vs_blend": mcnemar_test(labels, oof_nn.argmax(1), oof_blend.argmax(1)),
    }
    save_json(out, os.path.join(RESULTS, "opt_nested.json"))
    print(f"[nested] neural acc={overall_n['accuracy']:.4f} f1={overall_n['macro_f1']:.4f} | "
          f"blend acc={overall_b['accuracy']:.4f} f1={overall_b['macro_f1']:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--threads", type=int, default=8)

    po = sub.add_parser("oof", parents=[common])
    po.add_argument("--name", required=True)
    po.add_argument("--overrides", default="{}")
    po.add_argument("--seeds", default="42,43")
    po.add_argument("--fixed_epochs", type=int, default=0,
                    help=">0: train exactly this many epochs without early stopping")
    po.add_argument("--n_splits", type=int, default=5)
    po.set_defaults(func=cmd_oof)

    pe = sub.add_parser("epochs", parents=[common])
    pe.add_argument("--epochs", default="6,8,10,12")
    pe.add_argument("--seeds", default="42,43")
    pe.set_defaults(func=cmd_epochs)

    pn = sub.add_parser("nested", parents=[common])
    pn.add_argument("--seeds", default="42,43")
    pn.add_argument("--overrides", default="{}")
    pn.add_argument("--inner_val_ratio", type=float, default=0.2)
    pn.set_defaults(func=cmd_nested)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
