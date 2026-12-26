"""Train the final CMA-Fusion ensemble on the full labeled training set (4000
samples) with the tuned configuration and save model checkpoints.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import load_json, save_json  # noqa: E402
from src.run_experiments import BASE  # noqa: E402
from src.train import FeatureStore, compute_metrics, evaluate, to_tensors, train_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")
CKPT = os.path.join(ROOT, "outputs", "checkpoints")


def load_best_config(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {**BASE, **data.get("config", data)}
    return {**BASE, "model": "cma", "mixup_alpha": 0.4}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(ROOT, "outputs", "best_config.json"))
    p.add_argument("--n_models", type=int, default=3, help="number of seeds in the ensemble")
    p.add_argument("--epochs", type=int, default=8, help="fixed number of epochs per model")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    cfg = load_best_config(args.config)
    cfg["epochs"] = args.epochs
    cfg["batch_size"] = args.batch_size
    cfg["patience"] = 999
    cfg["threads"] = args.threads
    torch.set_num_threads(args.threads)
    os.makedirs(CKPT, exist_ok=True)
    # remove stale checkpoints from previous runs
    for f in os.listdir(CKPT):
        if f.endswith(".pt"):
            os.remove(os.path.join(CKPT, f))

    corpus = load_json(os.path.join(CACHE, "corpus.json"))
    rows = corpus["train"]
    guids = [r["guid"] for r in rows]
    labels = np.array([r["label"] for r in rows])
    store = FeatureStore(CACHE)
    Xt = store.load(cfg["text"], guids)
    Xi = store.load(cfg["image"], guids)
    tr = to_tensors(Xt, Xi, labels)

    t0 = time.time()
    for k in range(args.n_models):
        t1 = time.time()
        res = train_model(cfg["model"], cfg, tr, va=None, seed=args.seed + k)
        met = evaluate(res["model"], cfg["model"], tr["xt"], tr["xi"], tr["y"])
        ckpt = os.path.join(CKPT, f"model{k}.pt")
        torch.save({"state_dict": res["model"].state_dict(), "cfg": cfg, "seed": args.seed + k}, ckpt)
        print(
            f"model {k} (seed={args.seed + k}): train_acc={met['accuracy']:.4f} "
            f"train_macroF1={met['macro_f1']:.4f} ({time.time() - t1:.1f}s) -> {ckpt}",
            flush=True,
        )

    save_json(
        {
            "model": cfg["model"],
            "config": cfg,
            "text_dim": int(Xt.shape[1]),
            "image_dim": int(Xi.shape[1]),
            "n_models": args.n_models,
            "epochs": args.epochs,
            "seed": args.seed,
            "n_train": int(len(rows)),
        },
        os.path.join(CKPT, "final_config.json"),
    )
    print(f"Done {args.n_models} models in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
