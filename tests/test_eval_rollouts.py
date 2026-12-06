"""Unit tests for pipeline/eval_rollouts.py sampling, summaries, and move-11 start loading."""

import json
from pathlib import Path

import chess
import torch

from pipeline.eval_rollouts import _sample_batch_gpu, load_move11_starts, summarize_rollouts


def test_sample_batch_gpu_temperature_zero_and_top_p():
    logits = torch.tensor([[1.0, 5.0, 2.0, float("-inf")], [3.0, 0.5, 4.0, float("-inf")]])
    argmax = _sample_batch_gpu(logits, 0.0, 0.95)
    assert argmax.tolist() == [1, 2]

    # With tiny top-p and sharp temperature, must always pick argmax (and never -inf index 3)
    gen = torch.Generator().manual_seed(0)
    picks = _sample_batch_gpu(logits, 0.1, 0.5, generator=gen)
    assert picks.tolist() == [1, 2]


def test_summarize_rollouts_opening_rates_and_scores():
    games = [
        # Clone White: 1.e4 e5 2.Nc3 -> win
        {"id": 0, "clone_is_white": True, "start_ply": 0, "uci_moves": ["e2e4", "e7e5", "b1c3", "g8f6"], "plies": 40, "clone_score": 1.0, "termination": "checkmate", "think_times_clone": None, "premoves_clone": None},
        # Clone White: 1.e4 c5 2.d4 (not Nc3) -> loss
        {"id": 1, "clone_is_white": True, "start_ply": 0, "uci_moves": ["e2e4", "c7c5", "d2d4", "c5d4"], "plies": 50, "clone_score": 0.0, "termination": "checkmate", "think_times_clone": None, "premoves_clone": None},
        # Clone Black: 1.e4 g6 -> draw
        {"id": 2, "clone_is_white": False, "start_ply": 0, "uci_moves": ["e2e4", "g7g6", "d2d4", "f8g7"], "plies": 60, "clone_score": 0.5, "termination": "stalemate", "think_times_clone": None, "premoves_clone": None},
        # Clone Black: 1.d4 g6 -> win
        {"id": 3, "clone_is_white": False, "start_ply": 0, "uci_moves": ["d2d4", "g7g6", "c2c4", "f8g7"], "plies": 44, "clone_score": 1.0, "termination": "checkmate", "think_times_clone": None, "premoves_clone": None},
    ]
    s = summarize_rollouts(games)
    assert s["n_games"] == 4
    assert s["match_score_pct"] == 62.5
    assert s["openings"]["white_1e4"]["pct"] == 100.0
    assert s["openings"]["white_2Nc3_after_1e4"]["pct"] == 50.0
    assert s["openings"]["black_1g6_after_1e4_or_1d4"]["pct"] == 100.0


def test_load_move11_starts_wraps_cleanly(tmp_path: Path):
    rows = [
        {"game_idx": 10, "ply": 0, "color": "white", "fen": chess.STARTING_FEN, "history_fens": [chess.STARTING_FEN]},
        {"game_idx": 10, "ply": 20, "color": "white", "fen": chess.STARTING_FEN, "history_fens": [chess.STARTING_FEN]},
        {"game_idx": 11, "ply": 21, "color": "black", "fen": chess.STARTING_FEN, "history_fens": [chess.STARTING_FEN]},
    ]
    p = tmp_path / "test.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    starts = load_move11_starts(p, num_games=5)
    assert len(starts) == 5
    assert [s["clone_is_white"] for s in starts] == [True, False, True, False, True]


def test_summarize_rollouts_tracks_illegal_moves():
    games = [
        {"id": 0, "clone_is_white": True, "start_ply": 0, "uci_moves": ["e2e4", "e7e5"], "plies": 2, "clone_score": 0.5, "termination": "draw", "think_times_clone": None, "premoves_clone": None, "illegal_sampled_moves": 0, "total_sampled_moves": 200},
        {"id": 1, "clone_is_white": False, "start_ply": 0, "uci_moves": ["e2e4", "g7g6"], "plies": 2, "clone_score": 0.5, "termination": "draw", "think_times_clone": None, "premoves_clone": None, "illegal_sampled_moves": 1, "total_sampled_moves": 800},
    ]
    s = summarize_rollouts(games)
    assert s["illegal_sampled_moves"] == 1
    assert s["total_sampled_moves"] == 1000
    assert s["illegal_sampled_pct"] == 0.1
