"""Specialised modelling for the neutral class and positive/negative flips.

Implements and evaluates two optional (default-off) modelling ideas:
  * two-stage / hierarchical classification (``two_stage`` / model ``cma_hier``):
    a neutral-vs-non-neutral head and a positive-vs-negative polarity head whose
    posteriors are composed into the final 3-class probability.
  * multi-task auxiliary polarity supervision (``aux_polarity=True`` with
    ``aux_polarity_weight`` = lambda): an extra positive-vs-negative binary head
    trained on non-neutral samples with loss CE + lambda * aux_CE.

Both reuse the cached frozen features and the existing adversarial-free OOF
protocol (fixed 6 epochs, seeds 42/43, 5-fold StratifiedKFold seed=42, kNN index
built only on the training fold, default w=0.40).  The produced JSON keeps the
standard ``run_oof_config`` schema and adds paired comparisons against the
fixed baseline ``oof_opt_knn_raw_w04`` (per-class / neutral metrics, error
profiles, bootstrap CIs and McNemar tests).

Examples:
    python -m src.run_polarity_optimizations oof --name opt_polar_two_stage \
        --overrides '{"model": "cma_hier"}' --fixed_epochs 6 --seeds 42,43
    python -m src.run_polarity_optimizations oof --name opt_polar_aux03 \
        --overrides '{"aux_polarity": true, "aux_polarity_weight": 0.3}' \
        --fixed_epochs 6 --seeds 42,43
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, load_json, save_json  # noqa: E402
from src.run_experiments import CACHE, RESULTS, run_oof_config  # noqa: E402
from src.run_optimizations import load_base_cfg, parse_overrides  # noqa: E402
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from src.train import FeatureStore, compute_metrics  # noqa: E402


def error_profile(labels, preds):
    pairs = {}
    for t, p in zip(labels, preds):
        if int(t) != int(p):
            key = f"{LABELS[int(t)]}->{LABELS[int(p)]}"
            pairs[key] = pairs.get(key, 0) + 1
    return {
        "error_pairs": pairs,
        "total_errors": int(sum(pairs.values())),
        "polarity_flips": int(pairs.get("negative->positive", 0) + pairs.get("positive->negative", 0)),
        "neutral_missed": int(pairs.get("neutral->negative", 0) + pairs.get("neutral->positive", 0)),
        "non_neutral_to_neutral": int(pairs.get("negative->neutral", 0) + pairs.get("positive->neutral", 0)),
    }


def compact_metrics(met):
    return {
        "accuracy": met["accuracy"],
        "macro_f1": met["macro_f1"],
        "weighted_f1": met["weighted_f1"],
        "per_class": met["per_class"],
        "confusion_matrix": met["confusion_matrix"],
    }


def compact_side(labels, probs):
    preds = probs.argmax(1)
    met = compute_metrics(labels, preds, probs)
    prof = error_profile(labels, preds)
    return met, preds, prof


def delta_block(cand_met, base_met):
    out = {
        "accuracy": cand_met["accuracy"] - base_met["accuracy"],
        "macro_f1": cand_met["macro_f1"] - base_met["macro_f1"],
        "weighted_f1": cand_met["weighted_f1"] - base_met["weighted_f1"],
    }
    for c in LABELS:
        out[f"{c}_precision"] = cand_met["per_class"][c]["precision"] - base_met["per_class"][c]["precision"]
        out[f"{c}_recall"] = cand_met["per_class"][c]["recall"] - base_met["per_class"][c]["recall"]
        out[f"{c}_f1"] = cand_met["per_class"][c]["f1"] - base_met["per_class"][c]["f1"]
    return out


def compare_side(cand_probs, base_probs, labels, n_boot=2000):
    cand_met, cand_pred, cand_prof = compact_side(labels, cand_probs)
    base_met, base_pred, base_prof = compact_side(labels, base_probs)
    return {
        "candidate": compact_metrics(cand_met),
        "baseline": compact_metrics(base_met),
        "delta": delta_block(cand_met, base_met),
        "error_profile_candidate": cand_prof,
        "error_profile_baseline": base_prof,
        "bootstrap_candidate_accuracy": bootstrap_ci(labels, cand_pred, "accuracy", n_boot=n_boot),
        "bootstrap_candidate_macro_f1": bootstrap_ci(labels, cand_pred, "macro_f1", n_boot=n_boot),
        "mcnemar_vs_baseline": mcnemar_test(labels, cand_pred, base_pred),
        "n_prediction_changes": int(np.sum(cand_pred != base_pred)),
    }


def add_baseline_comparison(name, baseline_name="opt_knn_raw_w04", n_boot=2000):
    """Enrich outputs/results/oof_<name>.json with paired baseline stats."""
    cand_json_path = os.path.join(RESULTS, f"oof_{name}.json")
    cand_npz_path = os.path.join(RESULTS, f"oof_{name}_probs.npz")
    base_json_path = os.path.join(RESULTS, f"oof_{baseline_name}.json")
    base_npz_path = os.path.join(RESULTS, f"oof_{baseline_name}_probs.npz")
    if not (os.path.exists(cand_json_path) and os.path.exists(cand_npz_path)
            and os.path.exists(base_npz_path)):
        return None
    out = load_json(cand_json_path)
    cand = np.load(cand_npz_path)
    base = np.load(base_npz_path)
    labels = cand["labels"].astype(np.int64)
    if not np.array_equal(labels, base["labels"].astype(np.int64)):
        raise ValueError("candidate and baseline OOF labels differ")
    cand_nn = cand["probs_neural"].astype(np.float32)
    cand_b = cand["probs"].astype(np.float32)
    base_nn = base["probs_neural"].astype(np.float32)
    base_b = base["probs"].astype(np.float32)
    out["vs_baseline"] = {
        "baseline_name": baseline_name,
        "baseline_description": load_json(base_json_path).get("description", "")
        if os.path.exists(base_json_path) else "",
        "neural": compare_side(cand_nn, base_nn, labels, n_boot=n_boot),
        "blend": compare_side(cand_b, base_b, labels, n_boot=n_boot),
    }
    save_json(out, cand_json_path)
    return out


def cmd_oof(args):
    seeds = [int(s) for s in args.seeds.split(",")]
    cfg = {**load_base_cfg(), **parse_overrides(args.overrides)}
    cfg["threads"] = args.threads
    torch.set_num_threads(args.threads)
    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    store = FeatureStore(CACHE)
    fixed = args.fixed_epochs if args.fixed_epochs > 0 else None
    out = run_oof_config(store, corpus, cfg, seeds, n_splits=args.n_splits,
                         fixed_epochs=fixed, name=args.name, save=True)
    enriched = add_baseline_comparison(args.name, args.baseline, n_boot=args.n_boot)
    if enriched and "vs_baseline" in enriched:
        for side in ("neural", "blend"):
            s = enriched["vs_baseline"][side]
            d = s["delta"]
            mc = s["mcnemar_vs_baseline"]
            print(
                f"[{args.name}] {side}: acc={s['candidate']['accuracy']*100:.2f}% "
                f"({d['accuracy']*100:+.2f}pp) macroF1={s['candidate']['macro_f1']*100:.2f}% "
                f"({d['macro_f1']*100:+.2f}pp) neutral_recall="
                f"{s['candidate']['per_class']['neutral']['recall']*100:.1f}% "
                f"({d['neutral_recall']*100:+.1f}pp) McNemar b/c={mc['b']}/{mc['c']} "
                f"p={mc['pvalue']:.4f}",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    po = sub.add_parser("oof")
    po.add_argument("--name", required=True)
    po.add_argument("--overrides", default="{}")
    po.add_argument("--seeds", default="42,43")
    po.add_argument("--fixed_epochs", type=int, default=6)
    po.add_argument("--n_splits", type=int, default=5)
    po.add_argument("--threads", type=int, default=8)
    po.add_argument("--baseline", default="opt_knn_raw_w04")
    po.add_argument("--n_boot", type=int, default=2000)
    po.set_defaults(func=cmd_oof)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
