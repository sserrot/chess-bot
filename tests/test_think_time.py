"""Unit tests for 26-feature causal rhythm builder and K-component MDN ThinkTimeMLP."""

from __future__ import annotations

import importlib
import math

import numpy as np
import torch

from pipeline.export_helpers import ThinkTimeMLP as ExportThinkTimeMLP
from pipeline.export_helpers import TimingAssets
from pipeline.features import FEATURE_NAMES, build_think_features, compute_rhythm_features

_tt = importlib.import_module("pipeline.04_train_think_time")


def test_rhythm_features_empty_and_short_history():
    assert compute_rhythm_features(None) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert compute_rhythm_features([]) == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    prev2, prev3, prev4, mean5, fast_streak, long_count = compute_rhythm_features([0.4])
    assert (prev2, prev3, prev4) == (0.0, 0.0, 0.0)
    assert math.isclose(mean5, 0.4, rel_tol=1e-6)
    assert fast_streak == 1.0
    assert long_count == 0.0


def test_rhythm_features_streaks_and_caps():
    hist = [12.0, 15.0, 2.5, 0.8, 0.3, 0.5]
    prev2, prev3, prev4, mean5, fast_streak, long_count = compute_rhythm_features(hist)
    assert math.isclose(prev2, 0.3)
    assert math.isclose(prev3, 0.8)
    assert math.isclose(prev4, 2.5)
    assert math.isclose(mean5, (15.0 + 2.5 + 0.8 + 0.3 + 0.5) / 5.0, rel_tol=1e-6)
    assert fast_streak == 3.0
    assert long_count == 2.0

    # Cap at 10 for both fast_streak and long_count
    long_hist = [11.0] * 15 + [0.2] * 14
    _, _, _, _, fs, lc = compute_rhythm_features(long_hist)
    assert fs == 10.0
    assert lc == 10.0


def test_build_think_features_26_dims():
    feat = build_think_features(
        policy_entropy=1.2,
        top1_prob=0.55,
        prob_gap=0.25,
        wdl_win_prob=0.60,
        num_legal_moves=32,
        ply=18,
        in_check=False,
        is_capture=True,
        is_recapture=True,
        gives_check=False,
        is_promotion=False,
        total_material=64,
        self_clk_sec=140.0,
        oppo_clk_sec=130.0,
        base_sec=180.0,
        inc_sec=0.0,
        self_prev_think_sec=0.6,
        oppo_prev_think_sec=2.1,
        self_think_history=[1.5, 11.0, 0.8, 0.6],
    )
    assert len(feat) == 32
    assert len(FEATURE_NAMES) == 32
    assert math.isclose(feat[FEATURE_NAMES.index("self_prev2_think_sec")], 0.8)
    assert math.isclose(feat[FEATURE_NAMES.index("self_prev3_think_sec")], 11.0)
    assert math.isclose(feat[FEATURE_NAMES.index("self_prev4_think_sec")], 1.5)
    assert feat[FEATURE_NAMES.index("self_fast_streak")] == 2.0
    assert feat[FEATURE_NAMES.index("self_long_think_count")] == 1.0


def test_mdn_forward_loss_and_sampling():
    torch.manual_seed(0)
    for k in (1, 3):
        mlp = _tt.ThinkTimeMLP(in_dim=26, num_components=k)
        x = torch.randn(8, 26)
        mix_logits, mus, log_sigmas, pm_logit = mlp(x)
        assert mix_logits.shape == (8, k)
        assert mus.shape == (8, k)
        assert log_sigmas.shape == (8, k)
        assert pm_logit.shape == (8,)
        assert float(log_sigmas.detach().min()) >= -2.5
        assert float(log_sigmas.detach().max()) <= 1.5

        y = torch.randn(8)
        loss = _tt.mixture_nll_vec(mix_logits, mus, log_sigmas, y).mean()
        assert torch.isfinite(loss)
        loss.backward()

    # Check ExportThinkTimeMLP parity & TimingAssets.sample_think_ms
    tctrl = TimingAssets(None, None)
    tctrl.num_components = 3
    tctrl.mean = np.zeros(26, dtype=np.float32)
    tctrl.std = np.ones(26, dtype=np.float32)
    tctrl.mlp = ExportThinkTimeMLP(26, num_components=3).eval()
    rng = np.random.default_rng(7)
    think_ms, is_pm = tctrl.sample_think_ms([0.0] * 26, ply=10, clk_ms=10000.0, rng=rng)
    assert isinstance(is_pm, bool)
    assert 100.0 <= think_ms <= 3500.0


def test_premove_bias_calibration_matches_val_rate():
    torch.manual_seed(0)
    mlp = _tt.ThinkTimeMLP(in_dim=26, num_components=3)
    X_val = np.random.default_rng(1).standard_normal((200, 26)).astype(np.float32)
    plies = np.arange(200, dtype=np.int32)
    pm = np.zeros(200, dtype=np.float32)
    pm[10:26] = 1.0  # 16 / 198 = 8.08% on ply >= 2
    val_data = {"ply": plies, "premove": pm}

    res = _tt.calibrate_premove_bias(mlp, X_val, val_data)
    assert abs(res["val_pred_after_pct"] - res["val_actual_pm_pct"]) < 0.05

