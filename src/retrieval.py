"""Retrieval-based (weighted kNN) posterior estimator used as an auxiliary
non-parametric branch on top of the frozen multimodal embeddings.

The text encoder and image encoder are pre-trained on large corpora, so cosine
similarity in their embedding space is already a meaningful metric.  A
distance-weighted kNN vote over the training set is a low-variance, strongly
regularised complement to the parametric CMA-Fusion classifier, especially for
near-duplicate / templated tweets (e.g. retweets and shared hashtags).
Blending the two posterior distributions improves both Accuracy and Macro-F1 on
held-out folds without adding any trainable parameters.
"""
import numpy as np

from src.data import LABELS


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def knn_probabilities(
    train_text: np.ndarray,
    train_image: np.ndarray,
    train_labels: np.ndarray,
    query_text: np.ndarray,
    query_image: np.ndarray,
    k: int = 40,
    temperature: float = 0.07,
    text_weight: float = 0.5,
    batch_size: int = 1024,
) -> np.ndarray:
    """Distance-weighted kNN posterior for each query sample.

    Similarity between a query and a training sample is the convex combination
    of cosine similarities in the L2-normalised text and image spaces:
        s(q, i) = text_weight * cos(t_q, t_i) + (1 - text_weight) * cos(v_q, v_i)
    The k nearest neighbours are weighted by softmax(s / temperature) and their
    labels are averaged into a 3-class posterior.
    """
    train_labels = np.asarray(train_labels, dtype=np.int64)
    t_tr = l2_normalize(train_text)
    i_tr = l2_normalize(train_image)
    t_q = l2_normalize(query_text)
    i_q = l2_normalize(query_image)
    n_train = len(train_labels)
    k_eff = max(1, min(int(k), n_train))
    tau = max(float(temperature), 1e-6)
    alpha = float(text_weight)
    out = np.zeros((len(t_q), 3), dtype=np.float32)

    for start in range(0, len(t_q), batch_size):
        end = min(start + batch_size, len(t_q))
        sim = alpha * (t_q[start:end] @ t_tr.T) + (1.0 - alpha) * (i_q[start:end] @ i_tr.T)
        # top-k neighbours (argpartition is O(n); sort only the selected k)
        idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        sel = sim[rows, idx]
        order = np.argsort(-sel, axis=1)
        idx = idx[rows, order]
        sel = sel[rows, order]
        weights = np.exp((sel - sel[:, :1]) / tau)
        labels = train_labels[idx]
        probs = np.stack([(weights * (labels == c)).sum(axis=1) for c in range(len(LABELS))], axis=1)
        out[start:end] = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return out


def knn_probs_from_store(store, cfg: dict, train_guids, query_guids, train_labels) -> np.ndarray:
    """Convenience wrapper: load cached embeddings by guid and run kNN."""
    train_text = store.load(cfg["text"], train_guids)
    train_image = store.load(cfg["image"], train_guids)
    query_text = store.load(cfg["text"], query_guids)
    query_image = store.load(cfg["image"], query_guids)
    return knn_probabilities(
        train_text,
        train_image,
        train_labels,
        query_text,
        query_image,
        k=cfg.get("knn_k", 40),
        temperature=cfg.get("knn_temperature", 0.07),
        text_weight=cfg.get("knn_text_weight", 0.5),
    )


def knn_from_embeddings(
    train_emb: np.ndarray,
    train_labels: np.ndarray,
    query_emb: np.ndarray,
    k: int = 40,
    temperature: float = 0.07,
    batch_size: int = 1024,
) -> np.ndarray:
    """Distance-weighted kNN on a single L2-normalised embedding space.

    Used for retrieval in the learned CMA hidden-feature space (or a supervised
    metric projection) instead of the frozen raw text/image embeddings.
    """
    train_labels = np.asarray(train_labels, dtype=np.int64)
    x_tr = l2_normalize(train_emb)
    x_q = l2_normalize(query_emb)
    n_train = len(train_labels)
    k_eff = max(1, min(int(k), n_train))
    tau = max(float(temperature), 1e-6)
    out = np.zeros((len(x_q), len(LABELS)), dtype=np.float32)
    for start in range(0, len(x_q), batch_size):
        end = min(start + batch_size, len(x_q))
        sim = x_q[start:end] @ x_tr.T
        idx = np.argpartition(-sim, kth=k_eff - 1, axis=1)[:, :k_eff]
        rows = np.arange(end - start)[:, None]
        sel = sim[rows, idx]
        order = np.argsort(-sel, axis=1)
        idx = idx[rows, order]
        sel = sel[rows, order]
        weights = np.exp((sel - sel[:, :1]) / tau)
        labels = train_labels[idx]
        probs = np.stack([(weights * (labels == c)).sum(axis=1) for c in range(len(LABELS))], axis=1)
        out[start:end] = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    return out


def lda_metric_knn_probs(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    query_features: np.ndarray,
    k: int = 40,
    temperature: float = 0.07,
    n_components: int = 2,
) -> np.ndarray:
    """Supervised metric retrieval: Fisher LDA projection fitted on the
    training fold, followed by cosine kNN in the projected space."""
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    lda = LinearDiscriminantAnalysis(
        solver="eigen", shrinkage="auto",
        n_components=min(int(n_components), len(LABELS) - 1),
    )
    z_tr = lda.fit_transform(np.asarray(train_features, dtype=np.float64),
                             np.asarray(train_labels, dtype=np.int64))
    z_q = lda.transform(np.asarray(query_features, dtype=np.float64))
    return knn_from_embeddings(z_tr, train_labels, z_q, k=k, temperature=temperature)


def blend_probs(model_probs: np.ndarray, knn_probs: np.ndarray, knn_weight: float) -> np.ndarray:
    """Convex combination of neural and kNN posteriors."""
    w = float(knn_weight)
    return (1.0 - w) * np.asarray(model_probs, dtype=np.float32) + w * np.asarray(knn_probs, dtype=np.float32)


def blend_weighted(probs_list, weights) -> np.ndarray:
    """Weighted average of a list of (N, C) posterior matrices."""
    w = np.asarray(weights, dtype=np.float32)
    w = w / max(w.sum(), 1e-12)
    out = np.zeros_like(np.asarray(probs_list[0], dtype=np.float32))
    for p, a in zip(probs_list, w):
        out += a * np.asarray(p, dtype=np.float32)
    return out


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scale a posterior matrix: softmax(log(p) / T)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(p) / max(float(temperature), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return (e / e.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_temperature(probs: np.ndarray, labels: np.ndarray) -> float:
    """Fit a single scalar temperature by minimizing negative log-likelihood."""
    from scipy.optimize import minimize_scalar

    y = np.asarray(labels, dtype=np.int64)

    def nll(t):
        p = apply_temperature(probs, t).astype(np.float64)
        return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded")
    return float(res.x)


def knn_cfg(cfg: dict) -> dict:
    return {
        "knn_k": int(cfg.get("knn_k", 40)),
        "knn_temperature": float(cfg.get("knn_temperature", 0.07)),
        "knn_text_weight": float(cfg.get("knn_text_weight", 0.5)),
        "knn_weight": float(cfg.get("knn_weight", 0.45)),
    }
