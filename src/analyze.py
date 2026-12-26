"""Post-hoc analysis on the held-out validation split (seed=42 split):
error analysis, bad cases and cross-modal attention statistics.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, LABELS, load_json, save_json  # noqa: E402
from src.run_experiments import BASE, load_split  # noqa: E402
from src.train import FeatureStore, compute_metrics, evaluate, to_tensors, train_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(ROOT, "outputs", "best_config.json"))
    p.add_argument("--topk", type=int, default=12)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    guids = [r["guid"] for r in rows]
    labels = np.array([r["label"] for r in rows])

    cfg = {**BASE, "model": "cma", "mixup_alpha": 0.4}
    if os.path.exists(args.config):
        with open(args.config, encoding="utf-8") as f:
            data = json.load(f)
        cfg = {**BASE, **data.get("config", data)}
    cfg["threads"] = args.threads

    tr_idx, va_idx, _ = load_split(corpus, seed=42, val_ratio=0.2)
    store = FeatureStore(CACHE)
    Xt = store.load(cfg["text"], guids)
    Xi = store.load(cfg["image"], guids)
    tr = to_tensors(Xt[tr_idx], Xi[tr_idx], labels[tr_idx])
    va = to_tensors(Xt[va_idx], Xi[va_idx], labels[va_idx])

    res = train_model("cma", cfg, tr, va, seed=42)
    model = res["model"]
    model.eval()
    met, preds, probs, _ = evaluate(model, "cma", va["xt"], va["xi"], va["y"], return_preds=True)
    y_val = labels[va_idx]

    # ---------- attention weights on validation split ----------
    attn_rows = []
    with torch.no_grad():
        for i in range(0, len(va_idx), 256):
            _, attn = model(
                text_x=va["xt"][i : i + 256], image_x=va["xi"][i : i + 256], return_attn=True
            )
            attn_rows.append(attn.numpy())
    attn = np.concatenate(attn_rows, axis=0)  # (N_val, Q, 2): [:, :, 0]=text, [:, :, 1]=image
    text_attn = attn[:, :, 0]
    dominant_text = text_attn.mean(axis=1) > 0.5
    attn_summary = {
        "mean_text_attn_per_query": [round(float(x), 4) for x in text_attn.mean(axis=0)],
        "mean_text_attn_overall": float(text_attn.mean()),
        "frac_samples_text_dominant": float(dominant_text.mean()),
        "accuracy_text_dominant": float((preds[dominant_text] == y_val[dominant_text]).mean()) if dominant_text.any() else None,
        "accuracy_image_dominant": float((preds[~dominant_text] == y_val[~dominant_text]).mean()) if (~dominant_text).any() else None,
        "n_text_dominant": int(dominant_text.sum()),
        "n_image_dominant": int((~dominant_text).sum()),
        "val_metrics_seed42": met,
    }
    print("attention:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in attn_summary.items() if k != "val_metrics_seed42"})
    print(f"val acc={met['accuracy']:.4f} macroF1={met['macro_f1']:.4f}")

    # ---------- bad cases ----------
    bad = []
    for j, i in enumerate(va_idx):
        if preds[j] != y_val[j]:
            r = rows[i]
            bad.append(
                {
                    "guid": r["guid"],
                    "text": r["text"].strip().replace("\n", " ")[:220],
                    "image": os.path.join("data", f"{r['guid']}.jpg"),
                    "true": ID2LABEL[int(y_val[j])],
                    "pred": ID2LABEL[int(preds[j])],
                    "p_true": float(probs[j, y_val[j]]),
                    "p_pred": float(probs[j, preds[j]]),
                    "probs": {LABELS[c]: round(float(probs[j, c]), 4) for c in range(3)},
                }
            )
    bad_sorted = sorted(bad, key=lambda x: x["p_true"])
    errors_by_pair = {}
    for b in bad:
        key = f"{b['true']}->{b['pred']}"
        errors_by_pair[key] = errors_by_pair.get(key, 0) + 1

    # Diverse bad cases: take up to 2 lowest-confidence errors from each confusion pair
    diverse = []
    by_pair = {}
    for b in bad_sorted:
        k = f"{b['true']}->{b['pred']}"
        by_pair.setdefault(k, []).append(b)
    for k in sorted(by_pair, key=lambda x: -len(by_pair[x])):
        diverse.extend(by_pair[k][:2])
    diverse = diverse[: args.topk]

    summary = {
        "n_val": int(len(va_idx)),
        "n_errors": len(bad),
        "error_rate": float(len(bad) / len(va_idx)),
        "errors_by_pair": errors_by_pair,
        "val_metrics": met,
        "bad_cases_top": bad_sorted[: args.topk],
        "bad_cases_diverse": diverse[:8],
        "attention": attn_summary,
    }
    save_json(summary, os.path.join(RESULTS, "analysis.json"))
    np.savez(
        os.path.join(RESULTS, "val_attention.npz"),
        val_guids=np.array([guids[i] for i in va_idx]),
        attn=attn.astype(np.float32),
        y_true=y_val,
        y_pred=preds,
        probs=probs.astype(np.float32),
    )

    md = ["# 验证集错误样本（按真实标签置信度从低到高排序）\n",
          "| guid | 真实 | 预测 | P(真实) | 文本 | 图片 |", "|---|---|---|---|---|---|"]
    for b in bad_sorted[: args.topk]:
        txt = b["text"].replace("|", "\\|")
        md.append(
            f"| {b['guid']} | {b['true']} | {b['pred']} | {b['p_true']:.3f} | {txt} | ![](../{b['image']}) |"
        )
    with open(os.path.join(RESULTS, "bad_cases.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print(f"errors={len(bad)}/{len(va_idx)} pairs={errors_by_pair}")


if __name__ == "__main__":
    main()
