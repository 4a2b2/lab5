"""Feature-cache manifest: checksums, shapes and provenance records.

Every cached feature file created by ``src.extract_features`` is registered in
``outputs/cache/manifest.json`` with its sha256 checksum, shape, dtype and the
extraction settings that produced it.  ``FeatureStore`` verifies checksums on
load so that a corrupted / stale cache from another machine is detected
instead of silently producing wrong experiments.
"""
import hashlib
import json
import os
import time

CACHE_VERSION = "2"


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def manifest_path(cache_dir: str) -> str:
    return os.path.join(cache_dir, "manifest.json")


def load_manifest(cache_dir: str) -> dict:
    path = manifest_path(cache_dir)
    if not os.path.exists(path):
        return {"version": CACHE_VERSION, "files": {}}
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    m.setdefault("files", {})
    return m


def save_manifest(cache_dir: str, manifest: dict) -> None:
    path = manifest_path(cache_dir)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)


def register_cache(cache_dir: str, name: str, path: str, meta: dict = None,
                   shape=None, dtype=None) -> dict:
    """Record checksum and provenance for a cached feature file."""
    os.makedirs(cache_dir, exist_ok=True)
    m = load_manifest(cache_dir)
    entry = {
        "file": os.path.basename(path),
        "sha256": sha256_file(path),
        "bytes": os.path.getsize(path),
        "version": CACHE_VERSION,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if shape is not None:
        entry["shape"] = [int(s) for s in shape]
    if dtype is not None:
        entry["dtype"] = str(dtype)
    if meta:
        entry["meta"] = meta
    m["files"][name] = entry
    save_manifest(cache_dir, m)
    return entry


def verify_cache(cache_dir: str, name: str, path: str = None,
                 check_hash: bool = True) -> dict:
    """Verify a cached file against the manifest; raises on mismatch/missing."""
    m = load_manifest(cache_dir)
    entry = m.get("files", {}).get(name)
    if entry is None:
        return {"name": name, "registered": False}
    if path is None:
        path = os.path.join(cache_dir, entry["file"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"cache '{name}' listed in manifest but missing: {path}")
    if entry.get("bytes") is not None and os.path.getsize(path) != entry["bytes"]:
        raise ValueError(f"cache '{name}' size mismatch: manifest={entry['bytes']} actual={os.path.getsize(path)}")
    if check_hash:
        digest = sha256_file(path)
        if digest != entry.get("sha256"):
            raise ValueError(f"cache '{name}' checksum mismatch: manifest={entry['sha256'][:12]} actual={digest[:12]}")
    return {"name": name, "registered": True, "verified": check_hash}


def rebuild_manifest(cache_dir: str) -> dict:
    """Register all .npz feature caches currently present without metadata."""
    m = load_manifest(cache_dir)
    for fname in sorted(os.listdir(cache_dir)):
        if not fname.endswith(".npz"):
            continue
        name = fname[:-4]
        if name in m["files"]:
            continue
        import numpy as np

        path = os.path.join(cache_dir, fname)
        with np.load(path, allow_pickle=False) as arr:
            shape = None
            dtype = None
            for k in ("features", "logits", "tokens"):
                if k in arr.files:
                    shape = list(arr[k].shape)
                    dtype = str(arr[k].dtype)
                    break
        entry = {
            "file": fname,
            "sha256": sha256_file(path),
            "bytes": os.path.getsize(path),
            "version": CACHE_VERSION,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "meta": {"backfilled": True},
        }
        if shape is not None:
            entry["shape"] = shape
        if dtype is not None:
            entry["dtype"] = dtype
        m["files"][name] = entry
    save_manifest(cache_dir, m)
    return m


def infer_meta(name: str, shape=None):
    """Infer provenance metadata for legacy caches from naming conventions."""
    import re

    n = int(shape[0]) if shape else None
    if name == "clip_image" or name.startswith("clip_image_"):
        if name == "clip_image":
            aug, seed = "none", 0
        else:
            mt = re.match(r"clip_image_([a-z]+)(\d+)$", name)
            aug, seed = (mt.group(1), int(mt.group(2))) if mt else ("unknown", None)
        meta = {"encoder": "ViT-B-32", "pretrained": "laion2b_s34b_b79k",
                "augment": aug, "seed": seed}
        if n:
            meta["n"] = n
        return meta
    if name == "roberta_base":
        meta = {"encoder": "roberta-base", "clean": False, "max_length": 64, "pooling": "mean"}
        if n:
            meta["n"] = n
        return meta
    if name.startswith("tweet_roberta"):
        enc = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        clean = name in ("tweet_roberta_clean", "tweet_roberta_clean_tokens", "tweet_roberta_clean_logits")
        meta = {"encoder": enc, "clean": clean}
        if name.endswith("_tokens"):
            meta.update({"max_length": 64, "pooling": "token_sequence"})
        elif name.endswith("_logits"):
            pass
        else:
            meta.update({"max_length": 64, "pooling": "mean"})
        if n:
            meta["n"] = n
        return meta
    return None


def backfill_metadata(cache_dir: str, script_path: str = None) -> dict:
    """Fill missing provenance metadata for backfilled legacy caches and
    record the extraction script checksum in the manifest provenance block."""
    m = load_manifest(cache_dir)
    changed = 0
    for name, entry in m["files"].items():
        meta = entry.get("meta") or {}
        if meta and not meta.get("backfilled") and not meta.get("inferred_from_name"):
            continue
        inferred = infer_meta(name, entry.get("shape"))
        if inferred is not None:
            inferred["inferred_from_name"] = True
            entry["meta"] = inferred
            entry.setdefault("version", CACHE_VERSION)
            changed += 1
    prov = m.setdefault("provenance", {})
    if script_path and os.path.exists(script_path):
        prov["extract_script"] = os.path.basename(script_path)
        prov["extract_script_sha256"] = sha256_file(script_path)
    prov["cache_version"] = CACHE_VERSION
    m["version"] = CACHE_VERSION
    save_manifest(cache_dir, m)
    return {"updated_entries": changed, "manifest": m}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cache_dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "cache"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--backfill_meta", action="store_true",
                   help="fill provenance metadata for backfilled caches and record script checksum")
    args = p.parse_args()
    if args.verify:
        m = load_manifest(args.cache_dir)
        for name, entry in m["files"].items():
            path = os.path.join(args.cache_dir, entry["file"])
            ok = os.path.exists(path) and sha256_file(path) == entry["sha256"]
            print(f"{name:32s} {'OK' if ok else 'MISMATCH'} {entry.get('shape')}")
    elif args.backfill_meta:
        script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "extract_features.py")
        res = backfill_metadata(args.cache_dir, script_path=script)
        print(f"manifest metadata updated: {res['updated_entries']} entries")
    else:
        m = rebuild_manifest(args.cache_dir)
        print(f"manifest updated: {len(m['files'])} entries")
