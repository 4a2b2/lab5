"""Post-hoc analysis on the held-out validation split (seed=42 split):
error analysis, bad cases and cross-modal attention statistics.

The artifacts produced by ``python -m src.run_experiments --suite final`` are
reused (5-seed ensemble + kNN on the held-out split), so the confusion matrix,
bad cases and report numbers correspond exactly to the final validation model
and no model is re-trained here.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, LABELS, load_json, save_json  # noqa: E402
from src.retrieval import knn_cfg  # noqa: E402
from src.train import compute_metrics  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default=os.path.join(RESULTS, "final_cma_knn_val_probs.npz"))
    p.add_argument("--topk", type=int, default=12)
    args = p.parse_args()

    if not os.path.exists(args.probs):
        raise SystemExit(
            f"missing {args.probs}; run `python -m src.run_experiments --suite final` first"
        )
    arr = np.load(args.probs, allow_pickle=True)
    probs = arr["probs"].astype(np.float32)
    probs_nn = arr["probs_neural"].astype(np.float32)
    idx = arr["idx"].astype(np.int64)
    y_true = arr["labels"].astype(np.int64)
    if len(y_true) != len(probs):
        # labels stored as validation-fold labels; fall back to corpus labels
        pass
    attn = arr["attn"].astype(np.float32) if "attn" in arr.files else None

    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    with open(os.path.join(ROOT, "outputs", "best_config.json"), encoding="utf-8") as f:
        cfg = {**json.load(f)["config"]}
        cfg.setdefault("knn_weight", 0.45)
        cfg.setdefault("knn_k", 40)
        cfg.setdefault("knn_temperature", 0.07)
        cfg.setdefault("knn_text_weight", 0.5)
        cfg.setdefault("use_knn", True)

    preds = probs.argmax(axis=1)
    preds_nn = probs_nn.argmax(axis=1)
    met = compute_metrics(y_true, preds, probs)
    met_nn = compute_metrics(y_true, preds_nn, probs_nn)

    knn_info = {**knn_cfg(cfg), "enabled": bool(cfg.get("use_knn", True))}
    attn_summary = {
        "val_metrics": met,
        "val_metrics_neural": met_nn,
        "knn": knn_info,
        "source": "final_cma_knn_val_probs.npz (held-out split, final ensemble + kNN)",
    }
    if attn is not None:
        # attn: (N_val, Q, 2), [:, :, 0]=text, [:, :, 1]=image
        text_attn = attn[:, :, 0]
        dominant_text = text_attn.mean(axis=1) > 0.5
        attn_summary.update(
            {
                "mean_text_attn_per_query": [round(float(x), 4) for x in text_attn.mean(axis=0)],
                "mean_text_attn_overall": float(text_attn.mean()),
                "frac_samples_text_dominant": float(dominant_text.mean()),
                "accuracy_text_dominant": float((preds[dominant_text] == y_true[dominant_text]).mean())
                if dominant_text.any() else None,
                "accuracy_image_dominant": float((preds[~dominant_text] == y_true[~dominant_text]).mean())
                if (~dominant_text).any() else None,
                "n_text_dominant": int(dominant_text.sum()),
                "n_image_dominant": int((~dominant_text).sum()),
            }
        )
        print("attention:", {k: (round(v, 4) if isinstance(v, float) else v)
                             for k, v in attn_summary.items()
                             if k not in ("val_metrics", "val_metrics_neural", "knn")})
    else:
        print("attention: not present in artifact (non-CMA model or old run)")
    print(
        f"val (ensemble+kNN) acc={met['accuracy']:.4f} f1={met['macro_f1']:.4f} | "
        f"neural acc={met_nn['accuracy']:.4f} f1={met_nn['macro_f1']:.4f}"
    )

    # ---------- bad cases ----------
    bad = []
    for j, i in enumerate(idx):
        if preds[j] != y_true[j]:
            r = rows[i]
            bad.append(
                {
                    "guid": r["guid"],
                    "text": r["text"].strip().replace("\n", " ")[:220],
                    "image": os.path.join("data", f"{r['guid']}.jpg"),
                    "true": ID2LABEL[int(y_true[j])],
                    "pred": ID2LABEL[int(preds[j])],
                    "p_true": float(probs[j, y_true[j]]),
                    "p_pred": float(probs[j, preds[j]]),
                    "probs": {LABELS[c]: round(float(probs[j, c]), 4) for c in range(3)},
                }
            )
    bad_sorted = sorted(bad, key=lambda x: x["p_true"])
    errors_by_pair = {}
    for b in bad:
        key = f"{b['true']}->{b['pred']}"
        errors_by_pair[key] = errors_by_pair.get(key, 0) + 1

    diverse = []
    by_pair = {}
    for b in bad_sorted:
        k = f"{b['true']}->{b['pred']}"
        by_pair.setdefault(k, []).append(b)
    for k in sorted(by_pair, key=lambda x: -len(by_pair[x])):
        diverse.extend(by_pair[k][:2])
    diverse = diverse[: args.topk]

    val_idx_list = [int(i) for i in idx]
    summary = {
        "n_val": int(len(idx)),
        "n_errors": len(bad),
        "error_rate": float(len(bad) / len(idx)),
        "errors_by_pair": errors_by_pair,
        "val_metrics": met,
        "val_metrics_neural": met_nn,
        "bad_cases_top": bad_sorted[: args.topk],
        "bad_cases_diverse": diverse[:8],
        "attention": attn_summary,
        "source": "final_cma_knn_val_probs.npz",
    }
    save_json(summary, os.path.join(RESULTS, "analysis.json"))
    npz_out = {
        "val_idx": idx,
        "val_guids": np.array([rows[i]["guid"] for i in idx]),
        "y_true": y_true,
        "y_pred": preds,
        "probs": probs.astype(np.float32),
        "probs_neural": probs_nn.astype(np.float32),
    }
    if attn is not None:
        npz_out["attn"] = attn.astype(np.float32)
    np.savez(os.path.join(RESULTS, "val_attention.npz"), **npz_out)

    md = ["# 验证集错误样本（按真实标签置信度从低到高排序）\n",
          "| guid | 真实 | 预测 | P(真实) | 文本 | 图片 |", "|---|---|---|---|---|---|"]
    for b in bad_sorted[: args.topk]:
        txt = b["text"].replace("|", "\\|")
        md.append(
            f"| {b['guid']} | {b['true']} | {b['pred']} | {b['p_true']:.3f} | {txt} | ![](../{b['image']}) |"
        )
    with open(os.path.join(RESULTS, "bad_cases.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"errors={len(bad)}/{len(idx)} pairs={errors_by_pair}")


if __name__ == "__main__":
    main()
