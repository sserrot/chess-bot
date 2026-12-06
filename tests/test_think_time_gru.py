from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import torch

from pipeline.export_helpers import ThinkTimeGRU, TimingAssets
from pipeline.features import FEATURE_NAMES, build_think_features, compute_regime_features

_exp = importlib.import_module("pipeline.06_export_onnx")


def test_build_think_features_has_32_elements_and_regime_cues():
    assert len(FEATURE_NAMES) == 32
    f = build_think_features(
        policy_entropy=1.1,
        top1_prob=0.5,
        prob_gap=0.2,
        wdl_win_prob=0.55,
        num_legal_moves=30,
        ply=12,
        in_check=False,
        is_capture=True,
        is_recapture=False,
        gives_check=False,
        is_promotion=False,
        total_material=62,
        self_clk_sec=150.0,
        oppo_clk_sec=145.0,
        base_sec=180.0,
        inc_sec=0.0,
        self_prev_think_sec=0.1,
        oppo_prev_think_sec=1.5,
        self_think_history=[10.5, 2.0, 0.1],
    )
    assert len(f) == 32
    assert f[28] == 1.0  # prev_was_premove (0.1 <= 0.15)
    assert f[29] == 0.0  # prev_was_deep
    assert f[30] == 3.0  # moves_since_deep (10.5 was 3 moves back)
    assert f[31] == 0.0  # is_opening_move1

    # Move 1 check
    r = compute_regime_features([], 0.0, 0)
    assert r == (0.0, 0.0, 0.0, 0.0, 10.0, 1.0)


def test_think_time_gru_step_matches_sequence_and_exports(tmp_path: Path):
    torch.manual_seed(7)
    gru = ThinkTimeGRU(in_dim=32, hidden_dim=16, num_components=3, dropout=0.0).eval()
    mean = np.zeros(32, dtype=np.float32)
    std = np.ones(32, dtype=np.float32)
    ckpt_path = tmp_path / "think_gru.pt"
    torch.save(
        {
            "version": 3,
            "arch": "gru",
            "hidden_dim": 16,
            "num_components": 3,
            "sigma_clip": 2.5,
            "allow_move1_premove": True,
            "state_dict": gru.state_dict(),
            "feature_names": list(FEATURE_NAMES),
            "mean": mean.tolist(),
            "std": std.tolist(),
            "log_eps": 0.05,
        },
        ckpt_path,
    )

    tc = TimingAssets(ckpt_path, None)
    assert tc.arch == "gru"
    assert tc.hidden_dim == 16
    assert tc.allow_move1_premove is True
    assert tc.sigma_clip == 2.5

    seq = torch.randn(1, 5, 32)
    with torch.no_grad():
        ml_seq, mu_seq, ls_seq, pm_seq, h_seq = gru(seq)

    state = tc.init_game_state()
    assert state is not None
    h_last = None
    for t in range(5):
        ml_t, mu_t, ls_t, pm_t, h_last = tc.step_model(seq[0, t].tolist(), state=state)
        assert torch.allclose(ml_t, ml_seq[0, t], atol=1e-5)
        assert torch.allclose(mu_t, mu_seq[0, t], atol=1e-5)
        assert torch.allclose(ls_t, ls_seq[0, t], atol=1e-5)
        assert torch.allclose(pm_t, pm_seq[0, t], atol=1e-5)
    assert h_last is not None and torch.allclose(h_last, h_seq, atol=1e-5)

    payload = _exp.build_think_time_payload(tc)
    assert payload["version"] == 3
    assert payload["arch"] == "gru"
    assert payload["hidden_dim"] == 16
    assert payload["allow_move1_premove"] is True
    assert len(payload["gru"]["weight_ih"]) == 48
