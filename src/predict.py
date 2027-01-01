"""Predict sentiment labels for test_without_label.txt using the trained
CMA-Fusion ensemble blended with a retrieval (weighted kNN) posterior, and
write the submission-style result file.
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
from src.retrieval import blend_probs, knn_cfg, knn_probs_from_store  # noqa: E402
from src.train import FeatureStore  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")
CKPT = os.path.join(ROOT, "outputs", "checkpoints")
RESULTS = os.path.join(ROOT, "outputs", "results")


def write_predictions(path, guids, preds):
    """Write submission CSV (header ``guid,tag``) in the given guid order."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["guid", "tag"])
        for g, p in zip(guids, preds):
            writer.writerow([g, ID2LABEL[int(p)]])


def _predict_probs(model, xt, xi, xt_mask=None, batch_size=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(xi), batch_size):
            bt = xt[i : i + batch_size]
            bv = xi[i : i + batch_size]
            bm = xt_mask[i : i + batch_size] if xt_mask is not None else None
            logits = model(text_x=bt, image_x=bv, text_mask=bm)
            if isinstance(logits, tuple):
                logits = logits[0]
            out.append(torch.softmax(logits, dim=-1))
    return torch.cat(out, dim=0).numpy()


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
    train_rows = corpus["train"]
    # Verify the test order equals test_without_label.txt
    with open(os.path.join(ROOT, "test_without_label.txt"), encoding="utf-8") as f:
        file_guids = [r["guid"].strip() for r in csv.DictReader(f)]
    guids = [r["guid"] for r in test_rows]
    assert guids == file_guids, "corpus test order differs from test_without_label.txt"

    store = FeatureStore(CACHE)
    base_cfg = fc["config"]
    tta_flip = bool(base_cfg.get("tta_flip", False)) and os.path.exists(
        os.path.join(CACHE, "clip_image_flip0.npz")
    )
    xi_cache = {}

    def get_inputs(mcfg, flip=False):
        text_key, text_input = mcfg.get("text", base_cfg["text"]), mcfg.get("text_input", "vector")
        img_key = "clip_image_flip0" if flip else mcfg["image"]
        ikey = (img_key, text_key, text_input)
        if ikey not in xi_cache:
            xi_t = torch.tensor(store.load(img_key, guids), dtype=torch.float32)
            if text_input == "tokens":
                tok, msk = store.load_tokens(text_key, guids)
                xi_cache[ikey] = (torch.from_numpy(tok), xi_t, torch.from_numpy(msk.astype(bool)))
            else:
                xi_cache[ikey] = (torch.tensor(store.load(text_key, guids), dtype=torch.float32), xi_t, None)
        return xi_cache[ikey]

    ckpt_files = sorted(f for f in os.listdir(CKPT) if f.startswith("model") and f.endswith(".pt"))
    assert ckpt_files, "no checkpoints found; run src.train_final first"
    probs_nn = np.zeros((len(guids), 3), dtype=np.float64)
    weight_sum = 0.0
    member_meta = []
    for cf in ckpt_files:
        blob = torch.load(os.path.join(CKPT, cf), map_location="cpu", weights_only=False)
        mcfg = blob.get("cfg", base_cfg)
        mname = blob.get("model", fc.get("model", "cma"))
        w = float(blob.get("weight", 1.0 / len(ckpt_files)))
        model = build_model(mname, fc["text_dim"], fc["image_dim"], mcfg)
        model.load_state_dict(blob["state_dict"])
        xt_m, xi_m, mt_m = get_inputs(mcfg, flip=False)
        p = _predict_probs(model, xt_m, xi_m, mt_m)
        if tta_flip:
            # flip features use the model's declared image cache; always clip_image_flip0
            xt_f, xi_f, mt_f = get_inputs(mcfg, flip=True)
            p = 0.5 * (p + _predict_probs(model, xt_f, xi_f, mt_f))
        probs_nn += w * p
        weight_sum += w
        member_meta.append({"file": cf, "name": blob.get("name", mname), "model": mname,
                            "weight": w, "seed": blob.get("seed")})
    if weight_sum > 0:
        probs_nn /= weight_sum

    # Retrieval branch: weighted kNN over the full labeled training set in the
    # normalised text/image embedding space.
    train_guids = [r["guid"] for r in train_rows]
    train_labels = np.array([r["label"] for r in train_rows])
    use_knn = bool(base_cfg.get("use_knn", True))
    if use_knn:
        if tta_flip:
            from src.run_experiments import knn_probs_for_cfg

            xi_flip_np = store.load("clip_image_flip0", guids)
            probs_knn = knn_probs_for_cfg(store, base_cfg, train_guids, guids, train_labels,
                                          flip_feats=xi_flip_np)
        else:
            probs_knn = knn_probs_from_store(store, base_cfg, train_guids, guids, train_labels)
        probs = blend_probs(probs_nn, probs_knn, base_cfg.get("knn_weight", 0.45))
    else:
        probs_knn = np.zeros_like(probs_nn)
        probs = probs_nn
    preds = probs.argmax(axis=-1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    write_predictions(args.out, guids, preds)
    print(f"Wrote {len(guids)} predictions to {args.out}")
    print(f"ensemble: {len(ckpt_files)} models in {len(set(m['name'] for m in member_meta))} member groups "
          f"+ kNN branch: {use_knn} {knn_cfg(base_cfg)} tta_flip={tta_flip}")
    print(f"  members: {sorted(set(m['name'] + ':' + m['model'] for m in member_meta))}")
    for name, pp in [("neural", probs_nn), ("knn", probs_knn), ("blend", probs)]:
        pr = pp.argmax(axis=-1)
        dist = {LABELS[i]: int((pr == i).sum()) for i in range(3)}
        print(f"  {name:6s} predicted distribution: {dist}")
    # agreement between branches (useful sanity check)
    agree = float((probs_nn.argmax(1) == probs_knn.argmax(1)).mean()) if use_knn else 1.0
    flipped = int((probs_nn.argmax(1) != preds).sum()) if use_knn else 0
    print(f"  neural/knn agreement={agree:.3f}, predictions changed by kNN blend={flipped}/{len(guids)}")
    if args.prob_out:
        os.makedirs(os.path.dirname(args.prob_out), exist_ok=True)
        np.savez(
            args.prob_out,
            guids=np.array(guids),
            probs=probs.astype(np.float32),
            preds=preds,
            probs_neural=probs_nn.astype(np.float32),
            probs_knn=probs_knn.astype(np.float32),
        )


if __name__ == "__main__":
    main()
