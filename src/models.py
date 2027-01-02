"""Fusion models for multimodal (text + image) sentiment classification.

All models operate on precomputed frozen-encoder features:
    text  : (B, 768)  RoBERTa mean-pooled embedding
    image : (B, 512)  CLIP ViT-B/32 global embedding

Implemented families (for controlled comparison):
    - UniModalClassifier        : single-modality MLP (ablation baselines)
    - EarlyFusion               : feature concatenation + MLP
    - LateFusion                : independent unimodal logits, averaged
    - GMUFusion                 : Gated Multimodal Unit (Arevalo et al., 2017)
    - CrossModalAttentionFusion : our main model, learned-query cross-modal
                                  attention + modality gating + modality dropout
"""
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def compose_two_stage_probs(stage1_logits, stage2_logits):
    """Compose a two-stage decomposition into 3-class log-probabilities.

    ``stage1_logits`` is (B, 2) with columns ``[non-neutral, neutral]`` and
    ``stage2_logits`` is (B, 2) with columns ``[negative, positive]`` (the
    polarity prior only applies to the non-neutral branch).  Returns
    ``(log_probs, probs)`` with class order
    ``[negative, neutral, positive]``; probabilities sum to one per row.
    Using log-probabilities as the 3-class logits makes the standard CE loss
    equal the exact negative log-likelihood of the factorised model.
    """
    log_p1 = F.log_softmax(stage1_logits, dim=-1)
    log_p2 = F.log_softmax(stage2_logits, dim=-1)
    log_p3 = torch.stack(
        [
            log_p1[:, 0] + log_p2[:, 0],
            log_p1[:, 1],
            log_p1[:, 0] + log_p2[:, 1],
        ],
        dim=-1,
    )
    return log_p3, log_p3.exp()


class ModalityEncoder(nn.Module):
    """Project one modality embedding into the common latent space."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.proj(x)


class TokenAttentionPooling(nn.Module):
    """Learnable attention pooling over the last-layer token sequence.

    Replaces the fixed mean pooling of the frozen tweet-RoBERTa encoder with
    Q learnable queries that attend over all non-padding tokens.  With
    ``residual_mean=True`` the pooled vector is added to the mean-pooled
    embedding, so the layer can only improve on (never degrade) the frozen
    baseline.  Input ``tokens`` is (B, L, D) and ``mask`` is (B, L) with 1 for
    real tokens and 0 for padding.
    """

    def __init__(
        self,
        in_dim: int,
        num_queries: int = 4,
        dropout: float = 0.1,
        residual_mean: bool = True,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.num_queries = num_queries
        self.residual_mean = residual_mean
        self.norm = nn.LayerNorm(in_dim)
        self.queries = nn.Parameter(torch.randn(num_queries, in_dim) * (in_dim ** -0.5))
        self.drop = nn.Dropout(dropout)
        self.out_norm = nn.LayerNorm(in_dim)

    def forward(self, tokens, mask=None):
        x = self.norm(tokens.float())  # (B, L, D)
        if mask is None:
            mask = torch.ones(x.shape[:2], device=x.device, dtype=x.dtype)
        m = mask.float().unsqueeze(-1)  # (B, L, 1)
        scores = torch.einsum("bld,qd->bql", x, self.queries) / (self.in_dim ** 0.5)
        scores = scores.masked_fill(mask.unsqueeze(1) <= 0, -1e9)
        attn = torch.softmax(scores, dim=-1)  # (B, Q, L)
        pooled = torch.einsum("bql,bld->bqd", attn, x).mean(dim=1)  # (B, D)
        out = self.out_norm(self.drop(pooled))
        if self.residual_mean:
            mean = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            out = out + mean
        return out


class UniModalClassifier(nn.Module):
    """Single-modality baseline (text-only or image-only)."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        self.net = MLP(input_dim, hidden_dim, num_classes, dropout)

    def forward(self, text_x=None, image_x=None, text_mask=None):
        x = text_x if text_x is not None else image_x
        return self.net(x)


class EarlyFusion(nn.Module):
    """Early fusion: concatenate raw features then classify.

    Optional specialised heads (both disabled by default for backwards
    compatibility):
      * ``two_stage=True`` replaces the 3-class head with a neutral vs
        non-neutral head and a positive/negative polarity head whose
        probabilities are composed into the 3-class posterior.
      * ``aux_polarity=True`` keeps the standard 3-class head and adds an
        auxiliary positive/negative polarity head used as a multi-task loss.
    """

    def __init__(self, text_dim: int, image_dim: int, hidden_dim: int = 256, dropout: float = 0.3,
                 num_classes: int = 3, aux_polarity: bool = False, two_stage: bool = False):
        super().__init__()
        self.in_dim = text_dim + image_dim
        self.aux_polarity = bool(aux_polarity)
        self.two_stage = bool(two_stage)
        if self.two_stage:
            self.stage1_head = MLP(self.in_dim, hidden_dim, 2, dropout)
            self.stage2_head = MLP(self.in_dim, hidden_dim, 2, dropout)
        else:
            self.net = MLP(self.in_dim, hidden_dim, num_classes, dropout)
        if self.aux_polarity:
            self.polarity_head = MLP(self.in_dim, hidden_dim, 2, dropout)

    def forward(self, text_x=None, image_x=None, text_mask=None,
                return_aux: bool = False, return_stages: bool = False):
        feat = torch.cat([text_x, image_x], dim=-1)
        s1 = s2 = None
        if self.two_stage:
            s1 = self.stage1_head(feat)
            s2 = self.stage2_head(feat)
            logits, _ = compose_two_stage_probs(s1, s2)
        else:
            logits = self.net(feat)
        if return_stages and self.two_stage:
            return logits, s1, s2
        if return_aux and self.aux_polarity:
            return logits, self.polarity_head(feat)
        return logits


class LateFusion(nn.Module):
    """Late fusion: two independent unimodal classifiers, decision-level average."""

    def __init__(self, text_dim: int, image_dim: int, hidden_dim: int = 256, dropout: float = 0.3, num_classes: int = 3):
        super().__init__()
        self.text_head = MLP(text_dim, hidden_dim, num_classes, dropout)
        self.image_head = MLP(image_dim, hidden_dim, num_classes, dropout)

    def forward(self, text_x=None, image_x=None, text_mask=None):
        lt = self.text_head(text_x)
        li = self.image_head(image_x)
        logits = 0.5 * (lt + li)
        return logits, lt, li


class _DualEncoder(nn.Module):
    def __init__(self, text_dim, image_dim, hidden_dim, dropout):
        super().__init__()
        self.text_enc = ModalityEncoder(text_dim, hidden_dim, dropout)
        self.image_enc = ModalityEncoder(image_dim, hidden_dim, dropout)
        self.hidden_dim = hidden_dim
        self.modality_dropout = 0.0

    def _apply_modality_dropout(self, t, v):
        """During training, randomly drop one modality (replace by zeros)."""
        if not self.training or self.modality_dropout <= 0:
            return t, v, None
        b = t.size(0)
        keep_t = (torch.rand(b, device=t.device) >= self.modality_dropout).float().unsqueeze(1)
        keep_v = (torch.rand(b, device=v.device) >= self.modality_dropout).float().unsqueeze(1)
        # never drop both modalities of the same sample
        both = (keep_t == 0) & (keep_v == 0)
        keep_t = torch.where(both, torch.ones_like(keep_t), keep_t)
        t = t * keep_t
        v = v * keep_v
        return t, v, None


class GMUFusion(_DualEncoder):
    """Gated Multimodal Unit (Arevalo et al., 2017) on projected features."""

    def __init__(self, text_dim: int, image_dim: int, hidden_dim: int = 256, dropout: float = 0.3, num_classes: int = 3):
        super().__init__(text_dim, image_dim, hidden_dim, dropout)
        d = hidden_dim
        self.h_t = nn.Linear(d, d)
        self.h_v = nn.Linear(d, d)
        self.gate = nn.Linear(2 * d, d)
        self.head = MLP(d, d, num_classes, dropout)

    def forward(self, text_x=None, image_x=None, text_mask=None):
        t = self.text_enc(text_x)
        v = self.image_enc(image_x)
        t, v, _ = self._apply_modality_dropout(t, v)
        ht = torch.tanh(self.h_t(t))
        hv = torch.tanh(self.h_v(v))
        z = torch.sigmoid(self.gate(torch.cat([t, v], dim=-1)))
        h = z * ht + (1 - z) * hv
        return self.head(h)


class CrossModalAttentionFusion(_DualEncoder):
    """Our main model: Cross-Modal Attention + Modality Gating (CMA-Fusion).

    1. Project text and image embeddings into a shared d-dim space.
    2. A set of learnable "aspect queries" attends over the two modality
       tokens [t, v] via multi-head cross-attention, learning data-driven
       text-vs-image attention weights for each aspect.
    3. A learned modality gate z = sigmoid(W_g [t; v]) produces a gated
       summary g = z * t + (1 - z) * v.
    4. Concatenate attended aspects and gated summary -> MLP classifier.
    5. Optional modality dropout during training improves robustness to
       missing/noisy modalities.
    """

    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        num_classes: int = 3,
        num_heads: int = 4,
        num_queries: int = 4,
        modality_dropout: float = 0.1,
        text_input: str = "vector",
        token_pool_queries: int = 4,
        token_pool_residual: bool = True,
        aux_polarity: bool = False,
        two_stage: bool = False,
    ):
        super().__init__(text_dim, image_dim, hidden_dim, dropout)
        d = hidden_dim
        assert d % num_heads == 0
        self.num_queries = num_queries
        self.num_heads = num_heads
        self.head_dim = d // num_heads
        self.modality_dropout = modality_dropout
        self.text_input = text_input
        self.aux_polarity = bool(aux_polarity)
        self.two_stage = bool(two_stage)
        self.token_pool = None
        if text_input == "tokens":
            self.token_pool = TokenAttentionPooling(
                text_dim, num_queries=token_pool_queries, dropout=dropout,
                residual_mean=token_pool_residual,
            )
        self.queries = nn.Parameter(torch.randn(num_queries, d) * 0.02)
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.out_proj = nn.Linear(d, d)
        self.attn_drop = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(d)
        self.attn_ffn = MLP(d, d, d, dropout)
        self.gate = nn.Linear(2 * d, d)
        feat_dim = (num_queries + 1) * d
        if self.two_stage:
            self.stage1_head = MLP(feat_dim, d, 2, dropout)
            self.stage2_head = MLP(feat_dim, d, 2, dropout)
        else:
            self.head = MLP(feat_dim, d, num_classes, dropout)
        if self.aux_polarity:
            self.polarity_head = MLP(feat_dim, d, 2, dropout)

    def encode_text(self, text_x, text_mask=None):
        if self.token_pool is not None:
            return self.token_pool(text_x, text_mask)
        return text_x

    def forward(self, text_x=None, image_x=None, return_attn: bool = False,
                return_features: bool = False, text_mask=None,
                return_aux: bool = False, return_stages: bool = False):
        if isinstance(text_x, tuple):  # (tokens, mask) convenience form
            text_x, text_mask = text_x
        text_x = self.encode_text(text_x, text_mask)
        t = self.text_enc(text_x)
        v = self.image_enc(image_x)
        t, v, _ = self._apply_modality_dropout(t, v)
        b = t.size(0)
        tokens = torch.stack([t, v], dim=1)  # (B, 2, d)
        qn = self.queries.unsqueeze(0).expand(b, -1, -1)  # (B, Q, d)
        q = self.q_proj(qn).view(b, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).view(b, 2, self.num_heads, self.head_dim).transpose(1, 2)
        val = self.v_proj(tokens).view(b, 2, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, H, Q, 2)
        attn_w = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn_w, val)  # (B, H, Q, hd)
        out = out.transpose(1, 2).contiguous().view(b, -1, self.num_heads * self.head_dim)
        out = self.attn_drop(self.out_proj(out))
        q_out = self.attn_norm(qn + out)
        q_out = q_out + self.attn_ffn(q_out)
        g = torch.sigmoid(self.gate(torch.cat([t, v], dim=-1)))
        summary = g * t + (1 - g) * v
        feat = torch.cat([q_out.flatten(1), summary], dim=-1)
        s1 = s2 = None
        if self.two_stage:
            s1 = self.stage1_head(feat)
            s2 = self.stage2_head(feat)
            logits, _ = compose_two_stage_probs(s1, s2)
        else:
            logits = self.head(feat)
        if return_features:
            return logits, feat
        if return_attn:
            # attn_w: (B, H, Q, 2) -> average over heads: (B, Q, 2)
            return logits, attn_w.mean(dim=1)
        if return_stages and self.two_stage:
            return logits, s1, s2
        if return_aux and self.aux_polarity:
            return logits, self.polarity_head(feat)
        return logits


def build_model(name: str, text_dim: int, image_dim: int, cfg: dict) -> nn.Module:
    name = name.lower()
    hidden = cfg.get("hidden_dim", 256)
    dropout = cfg.get("dropout", 0.3)
    aux_polarity = bool(cfg.get("aux_polarity", False)) or float(cfg.get("aux_polarity_weight", 0.0)) > 0
    two_stage = bool(cfg.get("two_stage", False))
    if name == "text_only":
        return UniModalClassifier(text_dim, hidden, dropout)
    if name == "image_only":
        return UniModalClassifier(image_dim, hidden, dropout)
    if name == "early":
        return EarlyFusion(text_dim, image_dim, hidden, dropout,
                           aux_polarity=aux_polarity, two_stage=two_stage)
    if name == "late":
        return LateFusion(text_dim, image_dim, hidden, dropout)
    if name == "gmu":
        m = GMUFusion(text_dim, image_dim, hidden, dropout)
        m.modality_dropout = cfg.get("modality_dropout", 0.0)
        return m
    if name in ("cma", "cma_fusion", "cma_hier", "cma_two_stage"):
        model_two_stage = two_stage or name in ("cma_hier", "cma_two_stage")
        return CrossModalAttentionFusion(
            text_dim,
            image_dim,
            hidden,
            dropout,
            num_heads=cfg.get("num_heads", 4),
            num_queries=cfg.get("num_queries", 4),
            modality_dropout=cfg.get("modality_dropout", 0.1),
            text_input=cfg.get("text_input", "vector"),
            token_pool_queries=cfg.get("token_pool_queries", 4),
            token_pool_residual=bool(cfg.get("token_pool_residual", True)),
            aux_polarity=aux_polarity,
            two_stage=model_two_stage,
        )
    if name in ("text_only_tokens",):
        return TokenTextClassifier(
            text_dim, hidden, dropout,
            token_pool_queries=cfg.get("token_pool_queries", 4),
            token_pool_residual=bool(cfg.get("token_pool_residual", True)),
        )
    raise ValueError(f"Unknown model: {name}")


class TokenTextClassifier(nn.Module):
    """Text-only baseline that pools the token sequence with learned attention."""

    def __init__(self, text_dim: int, hidden_dim: int = 256, dropout: float = 0.3,
                 num_classes: int = 3, token_pool_queries: int = 4, token_pool_residual: bool = True):
        super().__init__()
        self.token_pool = TokenAttentionPooling(
            text_dim, num_queries=token_pool_queries, dropout=dropout,
            residual_mean=token_pool_residual,
        )
        self.net = MLP(text_dim, hidden_dim, num_classes, dropout)

    def forward(self, text_x=None, image_x=None, text_mask=None):
        if isinstance(text_x, tuple):
            text_x, text_mask = text_x
        return self.net(self.token_pool(text_x, text_mask))
