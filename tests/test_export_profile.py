"""Tests for anonymized profile and monthly Elo history export."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pandas as pd
import pytest


export_mod = importlib.import_module("pipeline.06_export_onnx")


def test_build_elo_history_filters_sparse_months_and_sorts():
    df = pd.DataFrame(
        {
            "end_ts_utc": [
                # 2021-01: 3 games (median 1100)
                1609545600,
                1609632000,
                1609718400,
                # 2021-02: 1 game (dropped under min_games=3)
                1612224000,
                # 2021-03: 4 games (median 1350)
                1614643200,
                1614729600,
                1614816000,
                1614902400,
            ],
            "self_elo": [1050, 1100, 1150, 1200, 1300, 1340, 1360, 1400],
        }
    )

    history = export_mod.build_elo_history(df, min_games=3)
    assert history == [
        {"ym": "2021-01", "elo": 1100, "games": 3},
        {"ym": "2021-03", "elo": 1350, "games": 4},
    ]


def test_build_sanitized_profile_includes_elo_history_and_strips_player(tmp_path: Path):
    profile_path = tmp_path / "player_profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "player": "SyntheticTestUser",
                "default_elo": 1600,
                "elo_offset": 200,
                "default_temperature": 1.03,
                "default_top_p": 0.95,
                "premove_rate_pct": 8.5,
            }
        ),
        encoding="utf-8",
    )

    rows = []
    # 16 games in 2022-04 (median 1420), 2 resignation losses
    for i in range(16):
        rows.append(
            {
                "end_ts_utc": 1648857600 + i * 3600,
                "self_elo": 1400 + (i % 5) * 10,
                "outcome": "loss" if i < 2 else "win",
                "termination": "resignation" if i < 2 else "checkmate",
                "final_material_diff": -6.0 if i < 2 else 3.0,
            }
        )
    games_parquet = tmp_path / "games.parquet"
    pd.DataFrame(rows).to_parquet(games_parquet, index=False)

    sanitized = export_mod.build_sanitized_profile(profile_path, games_parquet)
    assert "SyntheticTestUser".lower() not in json.dumps(sanitized).lower()
    assert sanitized["resignation"]["min_material_deficit"] == 3
    assert sanitized["resignation"]["wdl_win_prob_threshold"] == 0.08
    assert sanitized["resignation"]["consecutive_moves"] == 2
    assert sanitized["resignation"]["min_opponent_clock_ms"] == 15000
    assert sanitized["resignation"]["sample_count"] == 2
    assert sanitized["elo_history"] == [{"ym": "2022-04", "elo": 1420, "games": 16}]


def test_training_provenance_comes_from_run_config(tmp_path: Path):
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps({"kl_weight": 0.1, "wdl_kl_weight": 0.5, "white_move2": "Nc3", "trained_games": 42}), encoding="utf-8")
    assert export_mod.load_training_provenance(path) == {
        "klWeight": 0.1,
        "wdlKlWeight": 0.5,
        "whiteMove2": "Nc3",
        "trainedGames": 42,
    }

    # Training writes null for disabled KL terms and for no White move-2 filter.
    # Runs from before trained_games was recorded have no count, never someone else's.
    path.write_text(json.dumps({"kl_weight": None, "wdl_kl_weight": None, "white_move2": None}), encoding="utf-8")
    assert export_mod.load_training_provenance(path) == {
        "klWeight": 0.0,
        "wdlKlWeight": 0.0,
        "whiteMove2": None,
        "trainedGames": None,
    }


def test_training_provenance_rejects_missing_config_or_fields(tmp_path: Path):
    path = tmp_path / "run_config.json"
    with pytest.raises(FileNotFoundError, match="--run-config"):
        export_mod.load_training_provenance(path)
    path.write_text(json.dumps({"kl_weight": 0.1, "white_move2": "Nc3"}), encoding="utf-8")
    with pytest.raises(ValueError, match="wdl_kl_weight"):
        export_mod.load_training_provenance(path)
