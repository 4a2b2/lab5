"""Predict sentiment labels for test_without_label.txt using the trained
5-fold CMA-Fusion ensemble, and write the submission-style result file.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import ID2LABEL, LABELS  # noqa: E402
from src.models import build_model  # noqa: E402
from src.train import FeatureStore  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
CKPT = os.path.join(ROOT, "outputs", "checkpoints")
RESULTS = os.path.join(ROOT, "outputs", "results")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "outputs", "test_with_label.txt"))
    p.add_argument("--prob_out", default=os.path.join(RESULTS, "test_probs.npz"))
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)

    with open(os.path.join(CKPT, "final_config.json"), encoding="utf-8") as f:
        fc = json.load(f)
    cfg = fc["config"]
    model_name = fc["model"]

    corpus = json.load(open(os.path.join(CACHE, "corpus.json"), encoding="utf-8"))
    test_rows = corpus["test"]
    # Verify the test order equals test_without_label.txt
    with open(os.path.join(ROOT, "test_without_label.txt"), encoding="utf-8") as f:
        file_guids = [r["guid"].strip() for r in csv.DictReader(f)]
    guids = [r["guid"] for r in test_rows]
    assert guids == file_guids, "corpus test order differs from test_without_label.txt"

    store = FeatureStore(CACHE)
    xt = torch.tensor(store.load(cfg["text"], guids), dtype=torch.float32)
    xi = torch.tensor(store.load(cfg["image"], guids), dtype=torch.float32)

    ckpt_files = sorted(f for f in os.listdir(CKPT) if f.startswith("model") and f.endswith(".pt"))
    assert ckpt_files, "no checkpoints found; run src.train_final first"
    probs_sum = np.zeros((len(guids), 3), dtype=np.float64)
    for cf in ckpt_files:
        blob = torch.load(os.path.join(CKPT, cf), map_location="cpu", weights_only=False)
        model = build_model(model_name, fc["text_dim"], fc["image_dim"], blob["cfg"])
        model.load_state_dict(blob["state_dict"])
        model.eval()
        with torch.no_grad():
            logits = model(text_x=xt, image_x=xi)
            probs_sum += torch.softmax(logits, dim=-1).numpy()
    probs = probs_sum / len(ckpt_files)
    preds = probs.argmax(axis=-1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["guid", "tag"])
        for g, p in zip(guids, preds):
            writer.writerow([g, ID2LABEL[int(p)]])
    print(f"Wrote {len(guids)} predictions to {args.out}")
    dist = {LABELS[i]: int((preds == i).sum()) for i in range(3)}
    print("predicted distribution:", dist)
    if args.prob_out:
        os.makedirs(os.path.dirname(args.prob_out), exist_ok=True)
        np.savez(args.prob_out, guids=np.array(guids), probs=probs.astype(np.float32), preds=preds)


if __name__ == "__main__":
    main()
