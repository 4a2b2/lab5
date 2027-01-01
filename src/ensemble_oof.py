"""Search convex ensemble weights for OOF member probabilities.

Reuses saved ``oof_*_probs.npz`` files (no training).  Reports:
  * per-member OOF metrics,
  * all convex weight combinations on a grid (step 0.1),
  * leave-one-fold-out (LOFO) weight selection (weights chosen on the other
    four folds, evaluated on the held-out fold) as a conservative estimate,
  * blending with the kNN posterior of the base embedding (w grid).
"""
import argparse
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import LABELS, save_json  # noqa: E402
from src.retrieval import blend_probs  # noqa: E402
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from src.train import compute_metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "outputs", "results")


def parse_members(spec):
    out = []
    for item in spec.split(","):
        name, path = item.split("=", 1)
        out.append((name.strip(), path.strip()))
    return out


def simplex_grid(n, step=0.1):
    k = int(round(1.0 / step))
    for comb in itertools.product(range(k + 1), repeat=n):
        if sum(comb) == k:
            yield tuple(c / k for c in comb)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--members", required=True,
                   help="comma list name=path/to/oof_probs.npz")
    p.add_argument("--knn_from", default=None,
                   help="member name whose probs_knn is used for the retrieval branch")
    p.add_argument("--out", default=os.path.join(RESULTS, "oof_ensemble.json"))
    p.add_argument("--step", type=float, default=0.1)
    p.add_argument("--weights", default=None,
                   help="optional fixed weights, e.g. clean=0.4,raw=0.3,early=0.3")
    p.add_argument("--w_knn", type=float, default=0.45)
    p.add_argument("--save_final", default=None,
                   help="prefix for final OOF artifacts (e.g. oof_final -> oof_final.json/.npz)")
    args = p.parse_args()

    members = parse_members(args.members)
    member_probs = {}
    labels = folds = probs_knn = None
    for name, path in members:
        arr = np.load(path)
        member_probs[name] = arr["probs_neural"].astype(np.float32)
        if labels is None:
            labels = arr["labels"].astype(np.int64)
            folds = arr["folds"].astype(np.int64)
        if args.knn_from == name and "probs_knn" in arr.files:
            probs_knn = arr["probs_knn"].astype(np.float32)
    names = [n for n, _ in members]
    n_splits = int(folds.max()) + 1

    individual = {}
    for n in names:
        met = compute_metrics(labels, member_probs[n].argmax(1), member_probs[n])
        individual[n] = {"accuracy": met["accuracy"], "macro_f1": met["macro_f1"]}

    if probs_knn is None:
        first = np.load(members[0][1])
        probs_knn = first["probs_knn"].astype(np.float32) if "probs_knn" in first.files else None

    weights_list = list(simplex_grid(len(names), args.step))

    def eval_blend(weights, mask=None, w_knn=None):
        total = sum(weights)
        p = sum(w * member_probs[n] for w, n in zip(weights, names) if w > 0) / max(total, 1e-12)
        if w_knn is not None and probs_knn is not None:
            p = (1.0 - w_knn) * p + w_knn * probs_knn
        if mask is not None:
            p, y = p[mask], labels[mask]
        else:
            y = labels
        pred = p.argmax(1)
        return float((pred == y).mean()), compute_metrics(y, pred, p), pred

    records = []
    for wts in weights_list:
        acc, met, _ = eval_blend(wts, w_knn=None)
        per_fold = []
        p = sum(w * member_probs[n] for w, n in zip(wts, names) if w > 0)
        pred = p.argmax(1)
        for f in range(n_splits):
            m = folds == f
            per_fold.append(float((pred[m] == labels[m]).mean()))
        records.append({"weights": dict(zip(names, [float(x) for x in wts])),
                        "accuracy": acc, "macro_f1": met["macro_f1"],
                        "per_fold_accuracy": per_fold})
    best = max(records, key=lambda r: (r["accuracy"], r["macro_f1"]))
    best_f1 = max(records, key=lambda r: (r["macro_f1"], r["accuracy"]))

    # LOFO selection of ensemble weights (neural blend and neural+kNN blend)
    lofo_acc_folds = []
    lofo_choice = []
    for f in range(n_splits):
        b = max(records, key=lambda r: (float(np.mean([r["per_fold_accuracy"][g] for g in range(n_splits) if g != f])),
                                        r["macro_f1"]))
        lofo_choice.append(b["weights"])
        lofo_acc_folds.append(b["per_fold_accuracy"][f])
    lofo_acc = float(np.mean(lofo_acc_folds))

    # equal-weight blend and kNN blend weight sweep
    equal_w = tuple(1.0 / len(names) for _ in names)
    eq_acc, eq_met, _ = eval_blend(equal_w)
    knn_sweep = []
    if probs_knn is not None:
        for wk in [0.0, 0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
            acc, met, _ = eval_blend(equal_w, w_knn=wk)
            knn_sweep.append({"w_knn": wk, "accuracy": acc, "macro_f1": met["macro_f1"]})
    # evaluate best and equal blend at w_knn=0.45
    acc_b45, met_b45, pred_b45 = eval_blend(tuple(best["weights"][n] for n in names), w_knn=0.45)
    acc_e45, met_e45, pred_e45 = eval_blend(equal_w, w_knn=0.45)

    chosen_w = None
    chosen_res = None
    if args.weights:
        parsed = {kv.split("=")[0].strip(): float(kv.split("=")[1]) for kv in args.weights.split(",")}
        chosen_w = tuple(parsed.get(n, 0.0) for n in names)
        acc_c, met_c, pred_c = eval_blend(chosen_w, w_knn=args.w_knn)
        acc_c0, met_c0, pred_c0 = eval_blend(chosen_w, w_knn=0.0)
        per_fold = []
        for f in range(n_splits):
            m = folds == f
            per_fold.append({
                "fold": f,
                "accuracy_neural": float((pred_c0[m] == labels[m]).mean()),
                "macro_f1_neural": compute_metrics(labels[m], pred_c0[m])["macro_f1"],
                "accuracy_blend": float((pred_c[m] == labels[m]).mean()),
                "macro_f1_blend": compute_metrics(labels[m], pred_c[m])["macro_f1"],
            })
        enclosed = {
            "weights": dict(zip(names, [float(x) for x in chosen_w])),
            "w_knn": args.w_knn,
            "neural": {"accuracy": acc_c0, "macro_f1": met_c0["macro_f1"]},
            "blend": {"accuracy": acc_c, "macro_f1": met_c["macro_f1"]},
            "bootstrap_neural": bootstrap_ci(labels, pred_c0, "accuracy"),
            "bootstrap_blend": bootstrap_ci(labels, pred_c, "accuracy"),
            "mcnemar_clean_vs_ensemble": mcnemar_test(labels, member_probs[names[0]].argmax(1), pred_c0),
            "per_fold": per_fold,
        }
        if probs_knn is not None:
            _, _, single_blend_pred = eval_blend((1.0, 0.0) + (0.0,) * (len(names) - 1), w_knn=args.w_knn)
            enclosed["single_clean_plus_knn_accuracy"] = float((single_blend_pred == labels).mean())
            enclosed["mcnemar_single_knn_vs_ensemble_knn"] = mcnemar_test(
                labels, single_blend_pred, pred_c)
        chosen_res = enclosed

    out = {
        "members": names,
        "individual": individual,
        "equal_weights": dict(zip(names, [float(x) for x in equal_w])),
        "equal_blend": {"accuracy": eq_acc, "macro_f1": eq_met["macro_f1"]},
        "best_grid": best,
        "best_macro_f1": best_f1,
        "lofo_selection_accuracy": lofo_acc,
        "lofo_per_fold_choice": lofo_choice,
        "knn_weight_sweep_equal": knn_sweep,
        "equal_plus_knn_0.45": {"accuracy": acc_e45, "macro_f1": met_e45["macro_f1"]},
        "best_plus_knn_0.45": {"accuracy": acc_b45, "macro_f1": met_b45["macro_f1"]},
        "best_plus_knn_0.45_bootstrap": bootstrap_ci(labels, pred_b45, "accuracy"),
        "mcnemar_single_vs_ensemble": mcnemar_test(labels, member_probs[names[0]].argmax(1), pred_b45),
        "chosen": chosen_res,
        "grid": records,
    }
    save_json(out, args.out)
    if args.save_final:
        if chosen_w is None:
            chosen_w = equal_w
        total_w = sum(chosen_w)
        p_nn_final = sum(w * member_probs[n] for w, n in zip(chosen_w, names)) / max(total_w, 1e-12)
        p_blend_final = (1 - args.w_knn) * p_nn_final + args.w_knn * probs_knn if probs_knn is not None else p_nn_final
        pred_nn = p_nn_final.argmax(1)
        pred_b = p_blend_final.argmax(1)
        pred_k = probs_knn.argmax(1) if probs_knn is not None else pred_nn
        met_nn = compute_metrics(labels, pred_nn, p_nn_final)
        met_b = compute_metrics(labels, pred_b, p_blend_final)
        met_k = compute_metrics(labels, pred_k)
        per_fold_full = []
        for f in range(n_splits):
            m = folds == f
            per_fold_full.append({
                "fold": f,
                "accuracy_neural": float((pred_nn[m] == labels[m]).mean()),
                "macro_f1_neural": compute_metrics(labels[m], pred_nn[m])["macro_f1"],
                "accuracy_blend": float((pred_b[m] == labels[m]).mean()),
                "macro_f1_blend": compute_metrics(labels[m], pred_b[m])["macro_f1"],
                "accuracy_knn": float((pred_k[m] == labels[m]).mean()),
                "macro_f1_knn": compute_metrics(labels[m], pred_k[m])["macro_f1"],
            })
        final_json = {
            **out,
            "name": "oof_final",
            "description": "5-fold OOF of the final equal-weight diverse ensemble (clean CMA / raw-text CMA / early fusion, EMA) + kNN",
            "n_splits": n_splits,
            "seeds": [42, 43],
            "overall_neural": met_nn,
            "overall": met_b,
            "overall_knn": met_k,
            "per_fold": per_fold_full,
            "fold_mean_neural": {k: float(np.mean([f[f"{k}_neural"] for f in per_fold_full])) for k in ("accuracy", "macro_f1")},
            "fold_mean_blend": {k: float(np.mean([f[f"{k}_blend"] for f in per_fold_full])) for k in ("accuracy", "macro_f1")},
            "bootstrap_neural": bootstrap_ci(labels, pred_nn, "accuracy"),
            "bootstrap_blend": bootstrap_ci(labels, pred_b, "accuracy"),
            "mcnemar_neural_vs_blend": mcnemar_test(labels, pred_nn, pred_b),
        }
        save_json(final_json, os.path.join(RESULTS, f"{args.save_final}.json"))
        np.savez(os.path.join(RESULTS, f"{args.save_final}_probs.npz"),
                 probs=p_blend_final.astype(np.float32),
                 probs_neural=p_nn_final.astype(np.float32),
                 probs_knn=probs_knn.astype(np.float32) if probs_knn is not None else np.zeros_like(p_nn_final),
                 folds=folds.astype(np.int32), labels=labels)
    print(f"individual: {individual}")
    print(f"equal blend acc={eq_acc:.4f} f1={eq_met['macro_f1']:.4f}; best grid {best['weights']} "
          f"acc={best['accuracy']:.4f} f1={best['macro_f1']:.4f}; LOFO={lofo_acc:.4f}")
    print(f"equal+kNN(0.45) acc={acc_e45:.4f} f1={met_e45['macro_f1']:.4f}; "
          f"best+kNN(0.45) acc={acc_b45:.4f} f1={met_b45['macro_f1']:.4f}")
    if chosen_res:
        print(f"chosen {chosen_res['weights']} w_knn={args.w_knn}: neural acc={chosen_res['neural']['accuracy']:.4f} "
              f"f1={chosen_res['neural']['macro_f1']:.4f} | blend acc={chosen_res['blend']['accuracy']:.4f} "
              f"f1={chosen_res['blend']['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
