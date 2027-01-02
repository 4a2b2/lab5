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

    def __init__(self, cache_dir: str, verify: bool = True):
        self.cache_dir = cache_dir
        self._cache = {}
        self._tokens = {}
        self.verify = verify

    def _check(self, name: str, path: str):
        if not self.verify:
            return
        from src.cache_manifest import verify_cache

        verify_cache(self.cache_dir, name, path, check_hash=True)

    def load(self, name: str, guids) -> np.ndarray:
        if name not in self._cache:
            path = os.path.join(self.cache_dir, f"{name}.npz")
            self._check(name, path)
            arr = np.load(path, allow_pickle=False)
            idx = {str(g): i for i, g in enumerate(arr["guids"])}
            self._cache[name] = (arr["features"].astype(np.float32), idx)
        feats, idx = self._cache[name]
        missing = [g for g in guids if str(g) not in idx]
        if missing:
            raise KeyError(f"{name}: missing {len(missing)} guids, e.g. {missing[:3]}")
        return feats[[idx[str(g)] for g in guids]]

    def load_tokens(self, name: str, guids):
        """Load cached last-layer token sequences and attention mask (float16)."""
        if name not in self._tokens:
            path = os.path.join(self.cache_dir, f"{name}_tokens.npz")
            self._check(f"{name}_tokens", path)
            arr = np.load(path, allow_pickle=False)
            idx = {str(g): i for i, g in enumerate(arr["guids"])}
            self._tokens[name] = (arr["tokens"].astype(np.float16), arr["mask"].astype(np.uint8), idx)
        tokens, mask, idx = self._tokens[name]
        missing = [g for g in guids if str(g) not in idx]
        if missing:
            raise KeyError(f"{name}_tokens: missing {len(missing)} guids, e.g. {missing[:3]}")
        order = [idx[str(g)] for g in guids]
        return tokens[order], mask[order]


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


class GCELoss(nn.Module):
    """Generalized Cross Entropy (Zhang & Sabuncu, 2018) for noisy labels."""

    def __init__(self, q: float = 0.7, label_smoothing: float = 0.0):
        super().__init__()
        self.q = float(q)
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        if self.label_smoothing > 0:
            smooth = torch.full_like(p, self.label_smoothing / p.size(-1))
            smooth.scatter_(1, target.unsqueeze(1), 1.0 - self.label_smoothing + self.label_smoothing / p.size(-1))
            pt = (smooth * p).sum(dim=-1)
        else:
            pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
        return ((1.0 - pt.clamp(min=1e-8).pow(self.q)) / self.q).mean()


class SCELoss(nn.Module):
    """Symmetric Cross Entropy (Wang et al., 2019): CE + alpha * RCE."""

    def __init__(self, alpha: float = 0.1, eps: float = 1e-4, label_smoothing: float = 0.0):
        super().__init__()
        self.alpha = alpha
        self.eps = eps
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        n, c = logits.shape
        onehot = F.one_hot(target, num_classes=c).float()
        if self.label_smoothing > 0:
            onehot = onehot * (1 - self.label_smoothing) + self.label_smoothing / c
        ce = -(onehot * logp).sum(dim=-1).mean()
        rce = -(p * torch.log(onehot.clamp(min=self.eps))).sum(dim=-1).mean()
        return ce + self.alpha * rce


class BootstrappingLoss(nn.Module):
    """Bootstrapping loss (Reed et al., 2014) for noisy labels.

    L = (1 - beta) * CE(y, p) + beta * CE(detach(p), p), i.e. the hard-label
    cross entropy is combined with a self-distillation term whose soft target
    is the model's own (detached) prediction.
    """

    def __init__(self, beta: float = 0.8, label_smoothing: float = 0.0):
        super().__init__()
        self.beta = float(beta)
        self.label_smoothing = label_smoothing

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        n, c = logits.shape
        onehot = F.one_hot(target, num_classes=c).float()
        if self.label_smoothing > 0:
            onehot = onehot * (1 - self.label_smoothing) + self.label_smoothing / c
        hard = -(onehot * logp).sum(dim=-1)
        soft = -(p.detach() * logp).sum(dim=-1)
        return ((1.0 - self.beta) * hard + self.beta * soft).mean()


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
    if name == "sce":
        return SCELoss(alpha=cfg.get("sce_alpha", 0.1), label_smoothing=ls)
    if name == "gce":
        return GCELoss(q=cfg.get("gce_q", 0.7), label_smoothing=ls)
    if name == "bootstrap":
        return BootstrappingLoss(beta=cfg.get("bootstrap_beta", 0.8), label_smoothing=ls)
    raise ValueError(name)


def _forward(model, name, bt, bv, bm=None, return_aux=False, return_stages=False):
    if name == "text_only":
        return model(text_x=bt, text_mask=bm)
    if name == "image_only":
        return model(image_x=bv)
    if return_stages:
        return model(text_x=bt, image_x=bv, text_mask=bm, return_stages=True)
    if return_aux:
        return model(text_x=bt, image_x=bv, text_mask=bm, return_aux=True)
    return model(text_x=bt, image_x=bv, text_mask=bm)


def _compute_loss(model, name, cfg, criterion, out, y, aux_criterion=None):
    if getattr(model, "two_stage", False):
        logits, s1, s2 = out
        loss = criterion(logits, y)
        w = float(cfg.get("two_stage_weight", 0.0))
        if w > 0:
            ce = aux_criterion if aux_criterion is not None else criterion
            # stage1: [non-neutral, neutral], stage2: [negative, positive]
            target_neu = (y == 1).long()
            stage_loss = ce(s1, target_neu)
            mask = y != 1
            if mask.any():
                target_pol = (y[mask] == 2).long()
                stage_loss = stage_loss + ce(s2[mask], target_pol)
            loss = loss + w * stage_loss
        return loss, logits
    if getattr(model, "aux_polarity", False) and float(cfg.get("aux_polarity_weight", 0.0)) > 0:
        logits, aux_logits = out
        loss = criterion(logits, y)
        mask = y != 1
        if mask.any():
            target_pol = (y[mask] == 2).long()
            ce = aux_criterion if aux_criterion is not None else criterion
            loss = loss + float(cfg.get("aux_polarity_weight", 0.0)) * ce(aux_logits[mask], target_pol)
        return loss, logits
    if isinstance(out, tuple):  # LateFusion returns (fused, text_logits, image_logits)
        logits, lt, li = out
        loss = criterion(logits, y)
        aux_w = cfg.get("aux_weight", 0.0)
        if aux_w > 0:
            ac = aux_criterion if aux_criterion is not None else criterion
            loss = loss + aux_w * 0.5 * (ac(lt, y) + ac(li, y))
        return loss, logits
    return criterion(out, y), out


def evaluate(model, name, xt, xi, y, batch_size=512, return_preds=False,
             xt_mask=None, return_features=False):
    model.eval()
    logits_all, probs_all, feat_all = [], [], []
    with torch.no_grad():
        for i in range(0, len(y), batch_size):
            bt = xt[i : i + batch_size]
            bv = xi[i : i + batch_size]
            bm = xt_mask[i : i + batch_size] if xt_mask is not None else None
            if return_features:
                out, feat = model(text_x=bt, image_x=bv, text_mask=bm, return_features=True)
                feat_all.append(feat)
            else:
                out = _forward(model, name, bt, bv, bm)
            logits = out[0] if isinstance(out, tuple) else out
            logits_all.append(logits)
            probs_all.append(torch.softmax(logits, dim=-1))
    logits = torch.cat(logits_all, dim=0)
    probs = torch.cat(probs_all, dim=0)
    preds = logits.argmax(dim=-1).numpy()
    y_np = y.numpy() if torch.is_tensor(y) else np.asarray(y)
    metrics = compute_metrics(y_np, preds, probs.numpy())
    if return_features and return_preds:
        return metrics, preds, probs.numpy(), logits.numpy(), torch.cat(feat_all, dim=0).numpy()
    if return_features:
        return metrics, torch.cat(feat_all, dim=0).numpy()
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
    """Train one model.  tr/va are dicts with 'xt','xi','y' (and optional 'mt') tensors."""
    set_seed(seed)
    torch.set_num_threads(cfg.get("threads", 4))
    text_dim = tr["xt"].shape[-1]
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

    # Exponential moving average of weights (optional, low-variance ensemble member).
    ema_decay = float(cfg.get("ema_decay", 0.0))
    ema_model = None
    ema_step = 0
    if ema_decay > 0:
        ema_model = copy.deepcopy(model)

    n = tr["y"].shape[0]
    mt = tr.get("mt")
    swa_last = int(cfg.get("swa_last", 0))
    swa_state = None
    swa_count = 0
    best_state = None
    best_metric = -1.0
    best_epoch = epochs
    history = []
    patience = cfg.get("patience", 12)
    bad = 0
    metric_key = cfg.get("select_metric", "macro_f1")
    use_ema = ema_model is not None

    def eval_model():
        return ema_model if use_ema else model

    model_two_stage = getattr(model, "two_stage", False)
    model_aux = getattr(model, "aux_polarity", False) and float(cfg.get("aux_polarity_weight", 0.0)) > 0

    def forward_train(bt, bv, bm):
        if model_two_stage:
            return _forward(model, model_name, bt, bv, bm, return_stages=True)
        if model_aux:
            return _forward(model, model_name, bt, bv, bm, return_aux=True)
        return _forward(model, model_name, bt, bv, bm)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n)
        total_loss = 0.0
        mixup_alpha = cfg.get("mixup_alpha", 0.0)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            bt = tr["xt"][idx] if tr.get("xt") is not None else None
            bv = tr["xi"][idx] if tr.get("xi") is not None else None
            bm = mt[idx] if mt is not None else None
            by = tr["y"][idx]
            if mixup_alpha > 0 and len(idx) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                pidx = torch.randperm(len(idx))
                if bt is not None:
                    bt = lam * bt + (1 - lam) * bt[pidx]
                if bv is not None:
                    bv = lam * bv + (1 - lam) * bv[pidx]
                if bm is not None:
                    bm = torch.maximum(bm, bm[pidx])
                by2 = by[pidx]
                out = forward_train(bt, bv, bm)
                loss_a, _ = _compute_loss(model, model_name, cfg, criterion, out, by, aux_criterion)
                loss_b, _ = _compute_loss(model, model_name, cfg, criterion, out, by2, aux_criterion)
                loss = lam * loss_a + (1 - lam) * loss_b
            else:
                out = forward_train(bt, bv, bm)
                loss, _ = _compute_loss(model, model_name, cfg, criterion, out, by, aux_criterion)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            optimizer.step()
            if use_ema:
                ema_step += 1
                d = min(ema_decay, (1.0 + ema_step) / (10.0 + ema_step))
                with torch.no_grad():
                    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                        p_ema.mul_(d).add_(p.detach(), alpha=1.0 - d)
            total_loss += loss.item() * len(idx)
        train_loss = total_loss / n

        if swa_last > 0 and epoch >= max(0, epochs - swa_last):
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k] += v.detach().float()
                swa_count += 1

        if va is not None:
            vm = va.get("mt")
            met = evaluate(eval_model(), model_name, va["xt"], va["xi"], va["y"], xt_mask=vm)
            score = met[metric_key]
            if sched_name == "plateau" and scheduler is not None:
                scheduler.step(score)
            elif scheduler is not None:
                scheduler.step()
            history.append({"epoch": epoch + 1, "train_loss": float(train_loss), **{k: met[k] for k in ("accuracy", "macro_f1", "weighted_f1")}})
            if score > best_metric + 1e-6:
                best_metric = score
                best_epoch = epoch + 1
                best_state = copy.deepcopy(eval_model().state_dict())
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
    elif use_ema:
        model.load_state_dict(ema_model.state_dict())
    if va is None and swa_state is not None and swa_count > 0:
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_((swa_state[k] / swa_count).to(v.dtype))
    return {"model": model, "best_epoch": best_epoch, "best_score": best_metric, "history": history}


def to_tensors(xt=None, xi=None, y=None, xt_mask=None, xt_dtype=None):
    out = {}
    if xt is not None:
        if torch.is_tensor(xt):
            out["xt"] = xt
        else:
            out["xt"] = torch.tensor(xt, dtype=xt_dtype or torch.float32)
    else:
        out["xt"] = None
    out["xi"] = torch.tensor(xi, dtype=torch.float32) if xi is not None else None
    out["mt"] = (
        torch.tensor(np.asarray(xt_mask), dtype=torch.bool) if xt_mask is not None else None
    )
    if y is not None:
        out["y"] = torch.tensor(np.asarray(y), dtype=torch.long)
    else:
        out["y"] = None
    return out


def save_result(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
