"""Unit / smoke tests for the multimodal sentiment pipeline.

Run with:
    python -m pytest tests -q
"""
import csv
import json
import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.cache_manifest import register_cache, verify_cache  # noqa: E402
from src.data import ID2LABEL, LABELS  # noqa: E402
from src.models import build_model, compose_two_stage_probs  # noqa: E402
from src.noise import clean_train_fold, confident_learning_filter, duplicate_stats  # noqa: E402
from src.predict import write_predictions  # noqa: E402
from src.run_polarity_optimizations import error_profile  # noqa: E402
from src.retrieval import (  # noqa: E402
    apply_temperature,
    blend_probs,
    blend_weighted,
    fit_temperature,
    knn_cfg,
    knn_from_embeddings,
    knn_probabilities,
    knn_probs_from_store,
    l2_normalize,
    lda_metric_knn_probs,
)
from src.stats import bootstrap_ci, mcnemar_test  # noqa: E402
from src.train import FeatureStore, evaluate, make_loss, to_tensors, train_model  # noqa: E402


def test_knn_probabilities_shape_and_normalisation():
    rng = np.random.RandomState(0)
    tr_t = rng.randn(30, 8).astype(np.float32)
    tr_i = rng.randn(30, 6).astype(np.float32)
    tr_y = np.array([0, 1, 2] * 10)
    q_t = rng.randn(7, 8).astype(np.float32)
    q_i = rng.randn(7, 6).astype(np.float32)
    p = knn_probabilities(tr_t, tr_i, tr_y, q_t, q_i, k=5, temperature=0.07, text_weight=0.5)
    assert p.shape == (7, 3)
    assert np.all(p >= 0)
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-5)


def test_knn_probabilities_exact_match_dominates():
    # identical query/train point should return its own label with k=1
    tr = np.eye(6, dtype=np.float32)
    tr_y = np.array([0, 1, 2, 0, 1, 2])
    p = knn_probabilities(tr, tr, tr_y, tr[:3], tr[:3], k=1, temperature=0.05, text_weight=1.0)
    assert p.argmax(axis=1).tolist() == [0, 1, 2]


def test_knn_probabilities_k_larger_than_train():
    rng = np.random.RandomState(1)
    tr = rng.randn(3, 4).astype(np.float32)
    q = rng.randn(2, 4).astype(np.float32)
    p = knn_probabilities(tr, tr, np.array([0, 1, 2]), q, q, k=50)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)


def test_l2_normalize_and_blend():
    x = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    n = l2_normalize(x)
    assert np.allclose(np.linalg.norm(n[0]), 1.0, atol=1e-5)
    assert np.all(np.isfinite(n))
    a = np.array([[0.8, 0.1, 0.1], [0.2, 0.6, 0.2]], dtype=np.float32)
    b = np.array([[0.2, 0.2, 0.6], [0.1, 0.1, 0.8]], dtype=np.float32)
    out = blend_probs(a, b, 0.45)
    assert np.allclose(out, 0.55 * a + 0.45 * b)
    w = blend_weighted([a, b], [1.0, 1.0])
    assert np.allclose(w, 0.5 * (a + b))


def test_temperature_scaling():
    probs = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]], dtype=np.float32)
    labels = np.array([0, 1, 2])
    t = fit_temperature(probs, labels)
    assert 0.05 <= t <= 20.0
    out = apply_temperature(probs, t)
    assert np.allclose(out.sum(1), 1.0, atol=1e-5)
    assert np.all(out >= 0)


def test_temperature_calibration_improves_nll():
    probs = np.array([[0.98, 0.01, 0.01], [0.98, 0.01, 0.01],
                      [0.01, 0.98, 0.01], [0.01, 0.01, 0.98]], dtype=np.float32)
    labels = np.array([1, 2, 0, 1])  # overconfident and wrong on every sample
    t = fit_temperature(probs, labels)
    cal = apply_temperature(probs, t)

    def nll(p):
        return float(-np.mean(np.log(np.clip(p[np.arange(len(labels)), labels], 1e-12, 1.0))))

    assert nll(cal) <= nll(probs) + 1e-6
    assert np.array_equal(cal.argmax(1), probs.argmax(1))


def test_knn_probs_from_store(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    guids = np.array(["g0", "g1", "g2", "g3", "g4", "g5"])
    rng = np.random.RandomState(3)
    text = rng.randn(6, 4).astype(np.float32)
    image = rng.randn(6, 3).astype(np.float32)
    p_t = cache / "text.npz"
    p_i = cache / "image.npz"
    np.savez(p_t, guids=guids, features=text)
    np.savez(p_i, guids=guids, features=image)
    register_cache(str(cache), "text", str(p_t), shape=text.shape, dtype="float32")
    register_cache(str(cache), "image", str(p_i), shape=image.shape, dtype="float32")
    store = FeatureStore(str(cache), verify=True)
    cfg = {"text": "text", "image": "image", "knn_k": 1, "knn_temperature": 0.05, "knn_text_weight": 1.0}
    labels = np.array([0, 1, 2, 0, 1, 2])
    p = knn_probs_from_store(store, cfg, list(guids), ["g0", "g4"], labels)
    assert p.shape == (2, 3)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert p.argmax(1).tolist() == [0, 1]


def test_embedding_knn_and_lda_metric():
    rng = np.random.RandomState(4)
    # three well-separated clusters
    centers = np.array([[5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0], [0.0, 0.0, 5.0, 0.0]], dtype=np.float32)
    labels = np.array([0, 1, 2] * 10)
    emb = centers[labels] + 0.3 * rng.randn(30, 4).astype(np.float32)
    q = centers[[0, 1, 2]] + 0.1 * rng.randn(3, 4).astype(np.float32)
    p = knn_from_embeddings(emb, labels, q, k=3, temperature=0.05)
    assert p.shape == (3, 3)
    assert np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert p.argmax(1).tolist() == [0, 1, 2]
    p_lda = lda_metric_knn_probs(emb, labels, q, k=3, temperature=0.05)
    assert p_lda.shape == (3, 3)
    assert np.allclose(p_lda.sum(1), 1.0, atol=1e-5)
    assert p_lda.argmax(1).tolist() == [0, 1, 2]


def test_duplicate_stats_and_cleaning():
    rows = [
        {"text": "same text", "label": 0},
        {"text": "same text", "label": 0},
        {"text": "same text", "label": 1},
        {"text": "unique", "label": 2},
        {"text": "other", "label": 1},
    ]
    stats = duplicate_stats(rows, mode="raw")
    assert stats["n_groups"] == 1
    assert stats["n_rows_in_groups"] == 3
    assert stats["n_conflict_groups"] == 1
    idx = np.array([0, 1, 2, 3])
    kept, y = clean_train_fold(rows, idx, "none", mode="raw")
    assert kept.tolist() == [0, 1, 2, 3]
    kept, y = clean_train_fold(rows, idx, "drop_conflict", mode="raw")
    assert kept.tolist() == [3]
    kept, y = clean_train_fold(rows, idx, "relabel_majority", mode="raw")
    assert kept.tolist() == [0, 1, 2, 3]
    assert y.tolist() == [0, 0, 0, 2]
    kept, y = clean_train_fold(rows, idx, "drop_minority", mode="raw")
    assert kept.tolist() == [0, 1, 3]
    prob = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]], dtype=np.float32)
    kept, y = clean_train_fold(rows, idx, "confident_clean", mode="raw", prob=prob, low_conf_threshold=0.5)
    # row 2 has true-label prob 0.8 (high confidence) -> kept
    assert kept.tolist() == [0, 1, 2, 3]
    mask = confident_learning_filter(prob, np.array([0, 1, 2, 2]), threshold=0.5)
    assert mask.tolist() == [True, False, False, True]


def test_stats_bootstrap_and_mcnemar():
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    pa = y.copy()
    pb = y.copy()
    pb[0] = 1
    ci = bootstrap_ci(y, pb, "accuracy", n_boot=200, seed=0)
    assert 0.5 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.0
    mc = mcnemar_test(y, pa, pb)
    assert mc["b"] == 1 and mc["c"] == 0
    assert mc["pvalue"] > 0.05


def test_manifest_checksum_detects_tampering(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    path = cache / "feat.npz"
    np.savez(path, guids=np.array(["a", "b"]), features=np.ones((2, 4), dtype=np.float32))
    register_cache(str(cache), "feat", str(path), shape=(2, 4), dtype="float32")
    assert verify_cache(str(cache), "feat", str(path))["verified"] is True
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        verify_cache(str(cache), "feat", str(path))


def test_feature_store_alignment_and_order(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    guids = np.array(["g1", "g2", "g3"])
    feats = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)
    path = cache / "feat.npz"
    np.savez(path, guids=guids, features=feats)
    register_cache(str(cache), "feat", str(path), shape=(3, 2), dtype="float32")
    store = FeatureStore(str(cache), verify=True)
    out = store.load("feat", ["g3", "g1"])
    assert np.allclose(out, [[1, 1], [1, 0]])
    with pytest.raises(KeyError):
        store.load("feat", ["missing"])


def test_token_pooling_ignores_padding():
    torch.manual_seed(0)
    m = build_model(
        "cma", 16, 8, {"hidden_dim": 16, "dropout": 0.0, "num_heads": 4, "num_queries": 2,
                        "modality_dropout": 0.0, "text_input": "tokens",
                        "token_pool_queries": 2, "token_pool_residual": False}
    )
    m.eval()
    tokens = torch.randn(3, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=torch.bool)
    image = torch.randn(3, 8)
    tokens2 = tokens.clone()
    tokens2[~mask] = 999.0  # garbage in padded positions must not matter
    with torch.no_grad():
        a = m(text_x=tokens, image_x=image, text_mask=mask)
        b = m(text_x=tokens2, image_x=image, text_mask=mask)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("model_name", ["text_only", "image_only", "early", "late", "gmu", "cma"])
def test_models_forward_shapes(model_name):
    cfg = {"hidden_dim": 16, "dropout": 0.1, "num_heads": 4, "num_queries": 2, "modality_dropout": 0.0}
    m = build_model(model_name, 12, 8, cfg)
    xt = torch.randn(5, 12)
    xi = torch.randn(5, 8)
    if model_name == "text_only":
        out = m(text_x=xt)
    elif model_name == "image_only":
        out = m(image_x=xi)
    else:
        out = m(text_x=xt, image_x=xi)
    logits = out[0] if isinstance(out, tuple) else out
    assert logits.shape == (5, 3)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("loss_name", ["ce", "weighted_ce", "focal", "focal_weighted", "sce", "gce", "bootstrap"])
def test_losses_finite(loss_name):
    criterion = make_loss({"loss": loss_name}, np.array([0, 1, 2] * 10))
    logits = torch.randn(6, 3, requires_grad=True)
    y = torch.tensor([0, 1, 2, 0, 1, 2])
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(logits.grad).all()


def test_train_smoke_ema_vector_and_tokens():
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    n = 24
    y = np.array([0, 1, 2] * 8)
    xi = rng.randn(n, 8).astype(np.float32)
    for tokens_mode in (False, True):
        if tokens_mode:
            xt = torch.tensor(rng.randn(n, 4, 12).astype(np.float16))
            mask = torch.ones(n, 4, dtype=torch.bool)
            tr = to_tensors(xt, xi, y, xt_mask=mask, xt_dtype=torch.float16)
            va = tr
            cfg = {"epochs": 2, "batch_size": 8, "hidden_dim": 16, "text_input": "tokens",
                   "ema_decay": 0.9, "mixup_alpha": 0.2, "threads": 1, "loss": "sce"}
        else:
            xt = rng.randn(n, 12).astype(np.float32)
            tr = to_tensors(xt, xi, y)
            va = tr
            cfg = {"epochs": 2, "batch_size": 8, "hidden_dim": 16, "ema_decay": 0.9,
                   "mixup_alpha": 0.2, "threads": 1, "loss": "gce"}
        res = train_model("cma", cfg, tr, va, seed=0)
        assert res["model"] is not None
        met = evaluate(res["model"], "cma", va["xt"], va["xi"], va["y"], xt_mask=va.get("mt"))
        assert 0.0 <= met["accuracy"] <= 1.0
        probs = evaluate(res["model"], "cma", va["xt"], va["xi"], va["y"],
                         xt_mask=va.get("mt"), return_preds=True)[2]
        assert np.allclose(probs.sum(1), 1.0, atol=1e-5)


def test_train_smoke_swa_and_bootstrap():
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    n = 24
    y = np.array([0, 1, 2] * 8)
    xt = rng.randn(n, 12).astype(np.float32)
    xi = rng.randn(n, 8).astype(np.float32)
    tr = to_tensors(xt, xi, y)
    cfg = {"epochs": 3, "batch_size": 8, "hidden_dim": 16, "threads": 1,
           "loss": "bootstrap", "bootstrap_beta": 0.8, "swa_last": 2}
    res = train_model("cma", cfg, tr, None, seed=0)
    probs = evaluate(res["model"], "cma", tr["xt"], tr["xi"], tr["y"], return_preds=True)[2]
    assert probs.shape == (n, 3)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
    assert res["best_epoch"] == 3


def test_write_predictions_format(tmp_path):
    path = tmp_path / "pred.txt"
    guids = ["a1", "b2", "c3"]
    write_predictions(str(path), guids, np.array([0, 2, 1]))
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["guid"] for r in rows] == guids
    assert [r["tag"] for r in rows] == [ID2LABEL[0], ID2LABEL[2], ID2LABEL[1]]
    assert all(r["tag"] in LABELS for r in rows)


def test_compose_two_stage_probs_factorisation():
    s1 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]])  # [non-neutral, neutral]
    s2 = torch.tensor([[0.0, 0.0], [10.0, 0.0], [-10.0, 0.0]])  # [negative, positive]
    logp, probs = compose_two_stage_probs(s1, s2)
    assert probs.shape == (3, 3)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(logp, probs.clamp_min(1e-12).log(), atol=1e-6)
    # equal stage-1 split * equal polarity -> negative 0.25, neutral 0.5, positive 0.25
    assert torch.allclose(probs[0], torch.tensor([0.25, 0.5, 0.25]), atol=1e-6)
    # mostly non-neutral and mostly negative -> negative dominates
    assert int(probs[1].argmax()) == 0
    # mostly neutral -> neutral dominates
    assert int(probs[2].argmax()) == 1


@pytest.mark.parametrize("model_name", ["cma", "cma_hier", "early"])
@pytest.mark.parametrize("mode", ["two_stage", "aux", "default"])
def test_specialised_model_forward(model_name, mode):
    torch.manual_seed(0)
    cfg = {"hidden_dim": 16, "dropout": 0.0, "num_heads": 4, "num_queries": 2,
           "modality_dropout": 0.0}
    if mode == "two_stage":
        cfg["two_stage"] = True
    elif mode == "aux":
        cfg["aux_polarity"] = True
        cfg["aux_polarity_weight"] = 0.3
    m = build_model(model_name, 12, 8, cfg)
    m.eval()
    xt, xi = torch.randn(5, 12), torch.randn(5, 8)
    with torch.no_grad():
        logits = m(text_x=xt, image_x=xi)
        assert logits.shape == (5, 3)
        assert torch.isfinite(logits).all()
        is_two_stage = mode == "two_stage" or model_name == "cma_hier"
        if is_two_stage:
            # two-stage logits are log-probabilities with matching composition
            assert torch.allclose(logits.exp().sum(dim=-1), torch.ones(5), atol=1e-5)
            out = m(text_x=xt, image_x=xi, return_stages=True)
            assert len(out) == 3 and out[1].shape == (5, 2) and out[2].shape == (5, 2)
        if mode == "aux":
            logits2, aux_logits = m(text_x=xt, image_x=xi, return_aux=True)
            assert torch.allclose(logits2, logits)
            assert aux_logits.shape == (5, 2)
            assert torch.isfinite(aux_logits).all()
            assert hasattr(m, "polarity_head")


def test_default_model_backward_compatible_state_dict():
    torch.manual_seed(0)
    cfg = {"hidden_dim": 16, "dropout": 0.1, "num_heads": 4, "num_queries": 2,
           "modality_dropout": 0.0}
    m_default = build_model("cma", 12, 8, cfg)
    m_explicit = build_model("cma", 12, 8, {**cfg, "two_stage": False, "aux_polarity": False})
    keys_a = set(m_default.state_dict().keys())
    keys_b = set(m_explicit.state_dict().keys())
    assert keys_a == keys_b
    assert not any("polarity_head" in k or "stage1_head" in k or "stage2_head" in k
                   for k in keys_a)
    assert "head.net.0.weight" in keys_a


@pytest.mark.parametrize("mode", ["two_stage", "aux"])
def test_train_smoke_specialised_modes(mode):
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    n = 30
    y = np.array([0, 1, 2] * 10)
    xt = rng.randn(n, 12).astype(np.float32)
    xi = rng.randn(n, 8).astype(np.float32)
    tr = to_tensors(xt, xi, y)
    cfg = {"epochs": 2, "batch_size": 8, "hidden_dim": 16, "threads": 1,
           "mixup_alpha": 0.2, "modality_dropout": 0.0}
    if mode == "two_stage":
        model_name = "cma_hier"
        cfg["two_stage_weight"] = 0.1
    else:
        model_name = "cma"
        cfg.update({"aux_polarity": True, "aux_polarity_weight": 0.3})
    res = train_model(model_name, cfg, tr, None, seed=0)
    probs = evaluate(res["model"], model_name, tr["xt"], tr["xi"], tr["y"],
                     return_preds=True)[2]
    assert probs.shape == (n, 3)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5)
    assert np.isfinite(probs).all()


def test_error_profile_counts():
    labels = np.array([0, 1, 2, 2, 1, 0])
    preds = np.array([2, 1, 0, 1, 0, 0])
    prof = error_profile(labels, preds)
    assert prof["total_errors"] == 4
    assert prof["polarity_flips"] == 2  # 0->2 and 2->0
    assert prof["neutral_missed"] == 1  # 1->0
    assert prof["non_neutral_to_neutral"] == 1  # 2->1
    assert prof["error_pairs"]["negative->positive"] == 1


def test_project_submission_file_format():
    """Smoke test on the generated submission file (skipped if not generated)."""
    pred_path = os.path.join(ROOT, "outputs", "test_with_label.txt")
    ref_path = os.path.join(ROOT, "test_without_label.txt")
    if not (os.path.exists(pred_path) and os.path.exists(ref_path)):
        pytest.skip("submission file not generated yet")
    with open(ref_path, encoding="utf-8") as f:
        ref_guids = [r["guid"].strip() for r in csv.DictReader(f)]
    with open(pred_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["guid"] for r in rows] == ref_guids
    assert len(rows) == len(ref_guids)
    assert all(r["tag"] in LABELS for r in rows)
    assert list(rows[0].keys()) == ["guid", "tag"]
