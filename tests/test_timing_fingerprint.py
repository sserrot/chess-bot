"""Unit tests for pipeline/eval_timing_fingerprint.py."""

from __future__ import annotations

import math

import numpy as np
import torch

from pipeline.eval_timing_fingerprint import (
    FEAT_DIM,
    MAX_MOVES,
    TimingFingerprintNet,
    compute_roc_auc,
    encode_timing_sequence,
)


def test_encode_timing_sequence_quantizes_and_masks():
    # Float times get quantized to 0.1s ticks cleanly
    x, m = encode_timing_sequence([0.13, 0.54, 4.98], is_white=True, max_moves=10)
    assert x.shape == (10, FEAT_DIM)
    assert m.shape == (10,)
    assert m[:3].tolist() == [1.0, 1.0, 1.0]
    assert m[3:].sum() == 0.0
    # 0.13 -> 0.1s (<= 0.15s premove/instant indicator == 1.0); 0.54 -> 0.5s (0.0)
    assert x[0, 3] == 1.0
    assert x[1, 3] == 0.0
    # Clock after 0.1 + 0.5 + 5.0 = 5.6s spent from 180.0s -> 174.4 / 180.0
    assert math.isclose(float(x[2, 2]), (180.0 - 5.6) / 180.0, abs_tol=1e-5)


def test_timing_fingerprint_net_and_auc():
    torch.manual_seed(0)
    net = TimingFingerprintNet(in_dim=FEAT_DIM, hidden=32)
    x = torch.randn(4, MAX_MOVES, FEAT_DIM)
    m = torch.ones(4, MAX_MOVES)
    m[:, 20:] = 0.0
    logits = net(x, m)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()

    # Exact ROC-AUC sanity checks
    y = np.array([1, 1, 0, 0], dtype=np.float32)
    assert math.isclose(compute_roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])), 1.0)
    assert math.isclose(compute_roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 0.0)
    assert math.isclose(compute_roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)


def test_bootstrap_auc_and_rhythm_summary_cis():
    from pipeline.eval_timing_fingerprint import _bootstrap_auc_ci, _rhythm_summary

    y = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    s = np.array([0.9, 0.85, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    ci = _bootstrap_auc_ci(y, s, n_boot=200, seed=42)
    assert ci == [1.0, 1.0]

    seqs = [[0.1, 0.5, 1.2, 2.5, 3.0, 1.0, 0.4, 0.8, 1.5, 2.0, 0.1, 0.6] for _ in range(6)]
    summ = _rhythm_summary(seqs, n_boot=50, seed=42)
    assert "median_sec_ci95" in summ and len(summ["median_sec_ci95"]) == 2
    assert "lag1_log_autocorr_ci95" in summ and len(summ["lag1_log_autocorr_ci95"]) == 2
    assert "instant_le0_15s_ci95" in summ and len(summ["instant_le0_15s_ci95"]) == 2
