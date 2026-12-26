"""Training / evaluation utilities for fusion models on cached features."""
import copy
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data import ID2LABEL, LABELS
from src.models import EarlyFusion, LateFusion, UniModalClassifier, build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class FeatureStore:
    """Loads cached .npz features and aligns them to a list of guids."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._cache = {}

    def load(self, name: str, guids) -> np.ndarray:
        if name not in self._cache:
            path = os.path.join(self.cache_dir, f"{name}.npz")
            arr = np.load(path, allow_pickle=False)
            idx = {str(g): i for i, g in enumerate(arr["guids"])}
            self._cache[name] = (arr["features"].astype(np.float32), idx)
        feats, idx = self._cache[name]
        missing = [g for g in guids if str(g) not in idx]
        if missing:
            raise KeyError(f"{name}: missing {len(missing)} guids, e.g. {missing[:3]}")
        return feats[[idx[str(g)] for g in guids]]


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, weight=None, label_smoothing: float = 0.0):
        super().__init__()
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        n = logits.size(0)
        with torch.no_grad():
            if self.label_smoothing > 0:
                smooth = torch.full_like(logp, self.label_smoothing / logp.size(-1))
                smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.label_smoothing / logp.size(-1) * (logp.size(-1) - 1))
                pt = (smooth * logp.exp()).sum(dim=-1)
            else:
                pt = logp.gather(1, target.unsqueeze(1)).squeeze(1).exp()
            mod = (1 - pt).pow(self.gamma)
            if self.weight is not None:
                w = self.weight[target]
            else:
                w = torch.ones(n, device=logits.device)
            w = w * mod
            w = w / w.sum().clamp(min=1e-8)
        if self.label_smoothing > 0:
            loss = -(smooth * logp).sum(dim=-1)
        else:
            loss = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
        return (w * loss).sum()


def make_loss(cfg: dict, y_train: np.ndarray):
    name = cfg.get("loss", "ce")
    ls = cfg.get("label_smoothing", 0.0)
    if name == "weighted_ce" or name == "focal_weighted":
        counts = np.bincount(y_train, minlength=3).astype(np.float32)
        weights = counts.sum() / (3.0 * np.maximum(counts, 1))
        weight = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    else:
        weight = None
    if name in ("ce", "weighted_ce"):
        return nn.CrossEntropyLoss(weight=weight, label_smoothing=ls)
    if name in ("focal", "focal_weighted"):
        return FocalLoss(gamma=cfg.get("focal_gamma", 2.0), weight=weight, label_smoothing=ls)
    raise ValueError(name)


def _forward(model, name, bt, bv):
    if name == "text_only":
        return model(text_x=bt)
    if name == "image_only":
        return model(image_x=bv)
    return model(text_x=bt, image_x=bv)


def _compute_loss(model, name, cfg, criterion, out, y, aux_criterion=None):
    if isinstance(out, tuple):  # LateFusion returns (fused, text_logits, image_logits)
        logits, lt, li = out
        loss = criterion(logits, y)
        aux_w = cfg.get("aux_weight", 0.0)
        if aux_w > 0:
            ac = aux_criterion if aux_criterion is not None else criterion
            loss = loss + aux_w * 0.5 * (ac(lt, y) + ac(li, y))
        return loss, logits
    return criterion(out, y), out


def evaluate(model, name, xt, xi, y, batch_size=512, return_preds=False):
    model.eval()
    logits_all, probs_all = [], []
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            bt = xt[i : i + batch_size]
            bv = xi[i : i + batch_size]
            out = _forward(model, name, bt, bv)
            logits = out[0] if isinstance(out, tuple) else out
            logits_all.append(logits)
            probs_all.append(torch.softmax(logits, dim=-1))
    logits = torch.cat(logits_all, dim=0)
    probs = torch.cat(probs_all, dim=0)
    preds = logits.argmax(dim=-1).numpy()
    y_np = y.numpy() if torch.is_tensor(y) else np.asarray(y)
    metrics = compute_metrics(y_np, preds, probs.numpy())
    if return_preds:
        return metrics, preds, probs.numpy(), logits.numpy()
    return metrics


def compute_metrics(y_true, y_pred, probs=None):
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    out = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            LABELS[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i in range(3)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist(),
    }
    return out


def train_model(
    model_name: str,
    cfg: dict,
    tr,
    va=None,
    seed: int = 42,
    verbose: bool = False,
):
    """Train one model.  tr/va are dicts with 'xt','xi','y' tensors (or None)."""
    set_seed(seed)
    torch.set_num_threads(cfg.get("threads", 4))
    text_dim = tr["xt"].shape[1]
    image_dim = tr["xi"].shape[1]
    model = build_model(model_name, text_dim, image_dim, cfg)
    criterion = make_loss(cfg, tr["y"].numpy())
    aux_criterion = make_loss({**cfg, "loss": "ce"}, tr["y"].numpy())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 1e-4)
    )
    epochs = cfg.get("epochs", 40)
    bs = cfg.get("batch_size", 64)
    sched_name = cfg.get("scheduler", "cosine")
    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=cfg.get("min_lr", 1e-5))
    elif sched_name == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    else:
        scheduler = None

    n = tr["y"].shape[0]
    best_state = None
    best_metric = -1.0
    best_epoch = epochs
    history = []
    patience = cfg.get("patience", 12)
    bad = 0
    metric_key = cfg.get("select_metric", "macro_f1")

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        mixup_alpha = cfg.get("mixup_alpha", 0.0)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            bt = tr["xt"][idx] if tr.get("xt") is not None else None
            bv = tr["xi"][idx] if tr.get("xi") is not None else None
            by = tr["y"][idx]
            if mixup_alpha > 0 and len(idx) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                pidx = torch.randperm(len(idx))
                if bt is not None:
                    bt = lam * bt + (1 - lam) * bt[pidx]
                if bv is not None:
                    bv = lam * bv + (1 - lam) * bv[pidx]
                by2 = by[pidx]
                out = _forward(model, model_name, bt, bv)
                loss_a, _ = _compute_loss(model, model_name, cfg, criterion, out, by, aux_criterion)
                loss_b, _ = _compute_loss(model, model_name, cfg, criterion, out, by2, aux_criterion)
                loss = lam * loss_a + (1 - lam) * loss_b
            else:
                out = _forward(model, model_name, bt, bv)
                loss, _ = _compute_loss(model, model_name, cfg, criterion, out, by, aux_criterion)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            optimizer.step()
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n

        if va is not None:
            met = evaluate(model, model_name, va["xt"], va["xi"], va["y"])
            score = met[metric_key]
            if sched_name == "plateau" and scheduler is not None:
                scheduler.step(score)
            elif scheduler is not None:
                scheduler.step()
            history.append({"epoch": epoch + 1, "train_loss": float(train_loss), **{k: met[k] for k in ("accuracy", "macro_f1", "weighted_f1")}})
            if score > best_metric + 1e-6:
                best_metric = score
                best_epoch = epoch + 1
                best_state = copy.deepcopy(model.state_dict())
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        else:
            if scheduler is not None:
                if sched_name == "plateau":
                    scheduler.step(0.0)
                else:
                    scheduler.step()
            history.append({"epoch": epoch + 1, "train_loss": float(train_loss)})
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0):
            msg = f"epoch {epoch + 1}: loss={train_loss:.4f}"
            if history and "macro_f1" in history[-1]:
                msg += f" val_acc={history[-1]['accuracy']:.4f} val_f1={history[-1]['macro_f1']:.4f}"
            print(msg)

    if va is not None and best_state is not None:
        model.load_state_dict(best_state)
    return {"model": model, "best_epoch": best_epoch, "best_score": best_metric, "history": history}


def to_tensors(xt=None, xi=None, y=None):
    out = {}
    out["xt"] = torch.tensor(xt, dtype=torch.float32) if xt is not None else None
    out["xi"] = torch.tensor(xi, dtype=torch.float32) if xi is not None else None
    if y is not None:
        out["y"] = torch.tensor(np.asarray(y), dtype=torch.long)
    else:
        out["y"] = None
    return out


def save_result(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
