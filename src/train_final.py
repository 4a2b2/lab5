"""Train the final ensemble on the full labeled training set (4000 samples)
with the tuned configuration and save model checkpoints.

The ensemble is described by ``ensemble_members`` in outputs/best_config.json
(default: a single CMA-Fusion member).  Each member trains its own seeds; the
saved checkpoints carry per-model weights so that predict.py reproduces the
validated ensemble.  The retrieval (kNN) branch needs no training: it reuses
the cached frozen features at prediction time.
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
from src.run_experiments import BASE, build_member_specs  # noqa: E402
from src.train import FeatureStore, evaluate, to_tensors, train_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
RESULTS = os.path.join(ROOT, "outputs", "results")
CKPT = os.path.join(ROOT, "outputs", "checkpoints")


def load_config_file(path):
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return {**BASE, **data.get("config", data)}, data
    return {**BASE, "model": "cma", "mixup_alpha": 0.4}, {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=os.path.join(ROOT, "outputs", "best_config.json"))
    p.add_argument("--n_models", type=int, default=0,
                   help="override number of seeds per member (0 = use ensemble_members config)")
    p.add_argument("--epochs", type=int, default=0,
                   help="override fixed epochs per model (0 = use final_epochs/config)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--ema_decay", type=float, default=None,
                   help="override EMA decay (0 disables; default uses config)")
    args = p.parse_args()

    cfg, data = load_config_file(args.config)
    cfg["batch_size"] = args.batch_size
    cfg["patience"] = 999
    cfg["threads"] = args.threads
    if args.ema_decay is not None:
        cfg["ema_decay"] = args.ema_decay
    epochs = args.epochs or int(data.get("final_epochs", cfg.get("epochs", 8)))
    if epochs == cfg.get("epochs") and args.epochs == 0 and "final_epochs" not in data:
        epochs = 8
    specs = build_member_specs(cfg, data, default_n_models=args.n_models or 5,
                               default_seed=args.seed)
    if args.n_models:
        for s in specs:
            s["n_models"] = args.n_models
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

    t0 = time.time()
    saved_members = []
    text_dim = image_dim = None
    for spec in specs:
        mcfg = {**spec["cfg"], "epochs": epochs, "batch_size": args.batch_size,
                "patience": 999, "threads": args.threads}
        if args.ema_decay is not None:
            mcfg["ema_decay"] = args.ema_decay
        Xi = store.load(mcfg["image"], guids)
        image_dim = int(Xi.shape[1])
        if mcfg.get("text_input", "vector") == "tokens":
            tokens, mask = store.load_tokens(mcfg["text"], guids)
            tr = to_tensors(torch.from_numpy(tokens), Xi, labels,
                            xt_mask=mask.astype(bool), xt_dtype=torch.float16)
            text_dim = int(tokens.shape[-1])
        else:
            Xt = store.load(mcfg["text"], guids)
            tr = to_tensors(Xt, Xi, labels)
            text_dim = int(Xt.shape[1])
        w_per_model = spec["weight"] / max(spec["n_models"], 1)
        for k in range(spec["n_models"]):
            t1 = time.time()
            seed = spec["seed"] + k
            res = train_model(mcfg["model"], mcfg, tr, va=None, seed=seed)
            met = evaluate(res["model"], mcfg["model"], tr["xt"], tr["xi"], tr["y"], xt_mask=tr.get("mt"))
            ckpt = os.path.join(CKPT, f"model_{spec['name']}_{k}.pt")
            torch.save({
                "state_dict": res["model"].state_dict(),
                "cfg": mcfg,
                "model": mcfg["model"],
                "name": spec["name"],
                "seed": seed,
                "weight": w_per_model,
            }, ckpt)
            print(
                f"[{spec['name']}] model {k} (seed={seed}): train_acc={met['accuracy']:.4f} "
                f"train_macroF1={met['macro_f1']:.4f} ({time.time() - t1:.1f}s) -> {ckpt}",
                flush=True,
            )
        saved_members.append({
            "name": spec["name"],
            "model": mcfg["model"],
            "weight": spec["weight"],
            "n_models": spec["n_models"],
            "seed": spec["seed"],
            "n_features": {"text": text_dim, "image": image_dim},
            "overrides": {k: mcfg[k] for k in ("text", "text_input", "mixup_alpha", "ema_decay")
                          if k in mcfg},
        })

    save_json(
        {
            "model": cfg["model"],
            "config": cfg,
            "members": saved_members,
            "text_dim": text_dim,
            "image_dim": image_dim,
            "n_models": int(sum(m["n_models"] for m in saved_members)),
            "epochs": epochs,
            "seed": args.seed,
            "n_train": int(len(rows)),
        },
        os.path.join(CKPT, "final_config.json"),
    )
    print(f"Done {sum(m['n_models'] for m in saved_members)} models in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
