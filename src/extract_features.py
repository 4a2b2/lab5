"""Extract and cache frozen encoder features for all train/test samples.

Image encoder : CLIP ViT-B/32 (LAION-2B), global 512-d embedding.
Text encoder  : RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest or
                roberta-base), mean-pooled 768-d last-layer embedding.

Features are cached as float16 .npz files so that downstream fusion models can
be trained quickly on CPU and experiments are exactly reproducible.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.cache_manifest import register_cache, sha256_file  # noqa: E402
from src.data import read_test, read_train  # noqa: E402
from src.preprocess import clean_tweet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "outputs", "cache")


def prepare(dataset_dir: str):
    """Collect guids, raw texts, labels into one JSON cache."""
    path = os.path.join(CACHE, "corpus.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    train = read_train(dataset_dir, "train.txt")
    test = read_test(dataset_dir, "test_without_label.txt")
    corpus = {
        "train": [{"guid": r["guid"], "text": r["text"], "label": r["label"]} for r in train],
        "test": [{"guid": r["guid"], "text": r["text"]} for r in test],
    }
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(corpus, f, ensure_ascii=False)
    return corpus


class ImageDataset(Dataset):
    def __init__(self, guids, data_dir, transform, augment=None, seed=0):
        self.guids = guids
        self.data_dir = data_dir
        self.transform = transform
        self.augment = augment
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.guids)

    def _augment(self, img):
        if self.augment == "flip":
            if self.rng.rand() < 0.5:
                img = ImageOps.mirror(img)
        elif self.augment == "crop":
            w, h = img.size
            scale = 0.75 + 0.25 * self.rng.rand()
            nw, nh = int(w * scale), int(h * scale)
            x = self.rng.randint(0, w - nw + 1)
            y = self.rng.randint(0, h - nh + 1)
            img = img.crop((x, y, x + nw, y + nh))
        elif self.augment == "jitter":
            img = ImageEnhance.Brightness(img).enhance(0.8 + 0.4 * self.rng.rand())
            img = ImageEnhance.Color(img).enhance(0.8 + 0.4 * self.rng.rand())
        return img

    def __getitem__(self, idx):
        guid = self.guids[idx]
        img = Image.open(os.path.join(self.data_dir, "data", f"{guid}.jpg")).convert("RGB")
        if self.augment:
            img = self._augment(img)
        return self.transform(img)


def extract_image(args):
    os.environ.setdefault("HF_HUB_OFFLINE", "1") if args.offline else None
    import open_clip

    corpus = prepare(args.dataset_dir)
    all_items = [(r["guid"]) for r in corpus["train"]] + [(r["guid"]) for r in corpus["test"]]
    if args.guids_from:
        with open(args.guids_from, encoding="utf-8") as f:
            guids = [g.strip() for g in f if g.strip()]
    else:
        guids = all_items

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model.eval()
    torch.set_num_threads(args.threads)

    ds = ImageDataset(guids, args.dataset_dir, preprocess, augment=args.augment, seed=args.seed)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    feats = []
    t0 = time.time()
    with torch.inference_mode():
        for bi, batch in enumerate(loader):
            f = model.encode_image(batch)
            feats.append(f.float().numpy().astype(np.float16))
            if (bi + 1) % args.log_every == 0:
                done = min((bi + 1) * args.batch_size, len(guids))
                el = time.time() - t0
                print(f"[image {args.augment}] {done}/{len(guids)} ({el:.0f}s, {el/done:.3f}s/img)", flush=True)
    feats = np.concatenate(feats, axis=0)
    suffix = "" if args.augment == "none" else f"_{args.augment}{args.seed}"
    out = os.path.join(CACHE, f"clip_image{suffix}.npz")
    np.savez(out, guids=np.array(guids), features=feats)
    register_cache(
        CACHE, f"clip_image{suffix}", out, shape=feats.shape, dtype=feats.dtype,
        meta={"encoder": "ViT-B-32", "pretrained": "laion2b_s34b_b79k",
              "augment": args.augment, "seed": args.seed, "n": len(guids)},
    )
    print(f"Saved {out}: {feats.shape} in {time.time() - t0:.1f}s")


def extract_text(args):
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    corpus = prepare(args.dataset_dir)
    items = corpus["train"] + corpus["test"]
    guids = [r["guid"] for r in items]
    texts = [r["text"] for r in items]
    if args.clean:
        texts = [clean_tweet(t) for t in texts]

    torch.set_num_threads(args.threads)
    tokenizer = AutoTokenizer.from_pretrained(args.text_model, local_files_only=args.offline)
    use_head = args.text_model.startswith("cardiffnlp/") and args.keep_logits
    if use_head:
        model = AutoModelForSequenceClassification.from_pretrained(
            args.text_model, local_files_only=args.offline
        )
    else:
        model = AutoModel.from_pretrained(args.text_model, local_files_only=args.offline)
    model.eval()

    feats, logits_all = [], []
    tokens_all, masks_all = [], []
    save_tokens = getattr(args, "save_tokens", False)
    bs = args.batch_size
    t0 = time.time()
    total_batches = (len(texts) + bs - 1) // bs
    for i in range(0, len(texts), bs):
        batch = texts[i : i + bs]
        enc = tokenizer(
            batch, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt"
        )
        with torch.inference_mode():
            if use_head:
                out = model(**enc, output_hidden_states=True)
                h = out.hidden_states[-1]
                logits_all.append(out.logits.float().numpy().astype(np.float16))
            else:
                h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
            feats.append(mean.float().numpy().astype(np.float16))
            if save_tokens:
                # last-layer token states, right-padded to max_length; mask 0 = pad
                L = args.max_length
                bsz, cur = h.shape[0], h.shape[1]
                tok = np.zeros((bsz, L, h.shape[2]), dtype=np.float16)
                msk = np.zeros((bsz, L), dtype=np.uint8)
                n = min(cur, L)
                tok[:, :n, :] = h[:, :n, :].float().numpy().astype(np.float16)
                msk[:, :n] = enc["attention_mask"][:, :n].to(torch.uint8).numpy()
                tokens_all.append(tok)
                masks_all.append(msk)
        if (i // bs + 1) % args.log_every == 0:
            done = min(i + bs, len(texts))
            print(f"[text {args.tag}] {done}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)

    feats = np.concatenate(feats, axis=0)
    tag = args.tag
    os.makedirs(CACHE, exist_ok=True)
    out = os.path.join(CACHE, f"{tag}.npz")
    np.savez(out, guids=np.array(guids), features=feats)
    register_cache(
        CACHE, tag, out, shape=feats.shape, dtype=feats.dtype,
        meta={"encoder": args.text_model, "clean": bool(args.clean),
              "max_length": args.max_length, "pooling": "mean", "n": len(guids)},
    )
    print(f"Saved {out}: {feats.shape} in {time.time() - t0:.1f}s")
    if logits_all:
        logits = np.concatenate(logits_all, axis=0)
        lout = os.path.join(CACHE, f"{tag}_logits.npz")
        np.savez(lout, guids=np.array(guids), logits=logits)
        register_cache(CACHE, f"{tag}_logits", lout, shape=logits.shape, dtype=logits.dtype,
                       meta={"encoder": args.text_model, "clean": bool(args.clean), "n": len(guids)})
        print(f"Saved logits: {logits.shape}")
    if tokens_all:
        tokens = np.concatenate(tokens_all, axis=0)
        masks = np.concatenate(masks_all, axis=0)
        tout = os.path.join(CACHE, f"{tag}_tokens.npz")
        np.savez(tout, guids=np.array(guids), tokens=tokens, mask=masks)
        register_cache(
            CACHE, f"{tag}_tokens", tout, shape=tokens.shape, dtype=tokens.dtype,
            meta={"encoder": args.text_model, "clean": bool(args.clean),
                  "max_length": args.max_length, "pooling": "token_sequence",
                  "n": len(guids), "mean_pooling_file": f"{tag}.npz",
                  "mean_pooling_sha256": sha256_file(out)},
        )
        print(f"Saved tokens: {tokens.shape} mask {masks.shape}")


def main():
    p = argparse.ArgumentParser()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset_dir", default=os.path.join(ROOT, "data_root"))
    common.add_argument("--threads", type=int, default=12)
    common.add_argument("--batch_size", type=int, default=32)
    common.add_argument("--workers", type=int, default=0)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--offline", action="store_true")
    common.add_argument("--log_every", type=int, default=10)
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("image", parents=[common])
    pi.add_argument("--augment", default="none", choices=["none", "flip", "crop", "jitter"])
    pi.add_argument("--guids_from", default=None)

    pt = sub.add_parser("text", parents=[common])
    pt.add_argument("--text_model", default="cardiffnlp/twitter-roberta-base-sentiment-latest")
    pt.add_argument("--tag", default="tweet_roberta")
    pt.add_argument("--clean", action="store_true")
    pt.add_argument("--max_length", type=int, default=64)
    pt.add_argument("--keep_logits", action="store_true")
    pt.add_argument("--save_tokens", action="store_true", help="also cache last-layer token sequences for learned pooling")

    args = p.parse_args()
    # Default dataset dir is project root (contains data/, train.txt, ...)
    if args.dataset_dir == os.path.join(ROOT, "data_root"):
        args.dataset_dir = ROOT
    if args.cmd == "image":
        extract_image(args)
    else:
        extract_text(args)


if __name__ == "__main__":
    main()
