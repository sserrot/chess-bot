"""Unit tests for pipeline/eval_suite.py headline filtering and bootstrap CIs."""

import json
from pathlib import Path

import chess
import numpy as np

from pipeline.eval_suite import (
    _bootstrap_game_ci,
    annotate_test_rows,
    classify_phase,
    compare_arms,
    compute_standard_slices,
    compute_wdl_drift,
)


def _row(game_idx: int, ply: int, color: str, fen: str, move_uci: str) -> dict:
    return {
        "game_idx": game_idx,
        "ply": ply,
        "color": color,
        "fen": fen,
        "move_uci": move_uci,
    }


def test_annotate_test_rows_filters_non_nc3_white_opening():
    b_nc3 = chess.Board()
    b_nc3.push_san("e4")
    b_nc3.push_san("e5")
    fen_nc3_m2 = b_nc3.fen()

    b_d4 = chess.Board()
    b_d4.push_san("d4")
    b_d4.push_san("d5")
    fen_d4_m2 = b_d4.fen()

    start_fen = chess.STARTING_FEN
    rows = [
        # Game 0: White 2.Nc3 -> moves 1-10 kept in headline
        _row(0, 0, "white", start_fen, "e2e4"),
        _row(0, 2, "white", fen_nc3_m2, "b1c3"),
        _row(0, 20, "white", start_fen, "a2a3"),
        # Game 1: White 1.d4 d5 2.c4 -> moves 1-10 excluded, moves 11+ kept
        _row(1, 0, "white", start_fen, "d2d4"),
        _row(1, 2, "white", fen_d4_m2, "c2c4"),
        _row(1, 18, "white", start_fen, "h2h3"),
        _row(1, 20, "white", start_fen, "a2a3"),
        # Game 2: Black -> always kept in headline
        _row(2, 1, "black", start_fen, "g7g6"),
        _row(2, 21, "black", start_fen, "g8f6"),
    ]

    meta = annotate_test_rows(rows)
    assert [m["in_headline"] for m in meta] == [
        True, True, True,
        False, False, False, True,
        True, True,
    ]
    assert meta[1]["white_move2_san"] == "Nc3"
    assert meta[4]["white_move2_san"] == "c4"
    assert meta[6]["move_num"] == 11


def test_bootstrap_game_ci_bounds():
    game_ids = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    mask = np.ones(8, dtype=bool)
    nll = np.array([1.0, 1.2, 0.8, 1.0, 1.4, 1.0, 0.9, 1.1])
    t1 = np.array([1, 0, 1, 1, 0, 1, 1, 0], dtype=float)
    t3 = np.ones(8, dtype=float)
    gen_nll = np.full(8, 1.3)
    gen_t1 = np.array([0, 0, 1, 0, 0, 1, 0, 0], dtype=float)

    res = _bootstrap_game_ci(game_ids, mask, nll, t1, t3, gen_nll, gen_t1, n_boot=200, seed=0)
    assert res["n_games"] == 4
    assert res["top1_ci95"][0] <= 62.5 <= res["top1_ci95"][1]
    assert res["gain_top1"] == 37.5
    assert res["gain_top1_ci95"][0] <= 37.5 <= res["gain_top1_ci95"][1]


def test_compute_wdl_drift():
    gen = np.array([0.01, 0.02, 0.50, 0.80, 0.95], dtype=np.float32)
    mask = np.ones(5, dtype=bool)
    zero = compute_wdl_drift(gen, gen, mask)
    assert zero["mean_abs_diff"] == 0.0
    assert zero["pearson_r"] == 1.0
    assert zero["lt03_disagree_pct"] == 0.0

    # Flip index 1 from 0.02 (<0.03) to 0.05 (>=0.03) -> 1/5 = 20% lt03 disagreement
    shifted = np.array([0.01, 0.05, 0.52, 0.78, 0.95], dtype=np.float32)
    drift = compute_wdl_drift(shifted, gen, mask)
    assert drift["lt03_disagree_pct"] == 20.0
    assert drift["arm_lt03_pct"] == 20.0
    assert drift["generic_lt03_pct"] == 40.0
    assert drift["max_abs_diff"] == 0.03


def test_compare_arms_paired_bootstrap(tmp_path: Path):
    b_nc3 = chess.Board()
    b_nc3.push_san("e4")
    b_nc3.push_san("e5")
    b_d4 = chess.Board()
    b_d4.push_san("d4")
    b_d4.push_san("d5")

    rows = [
        _row(0, 0, "white", chess.STARTING_FEN, "e2e4"),
        _row(0, 2, "white", b_nc3.fen(), "b1c3"),
        _row(0, 20, "white", chess.STARTING_FEN, "a2a3"),
        # Off-repertoire White move 1-10 -> excluded from headline & moves 11+
        _row(1, 2, "white", b_d4.fen(), "c2c4"),
        _row(1, 20, "white", chess.STARTING_FEN, "a2a3"),
        _row(2, 1, "black", chess.STARTING_FEN, "g7g6"),
        _row(2, 21, "black", chess.STARTING_FEN, "g8f6"),
    ]
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    preds_a = tmp_path / "preds_full_nc3.npz"
    preds_b = tmp_path / "preds_head_nc3.npz"
    # Arm A beats Arm B on moves 11+ (indices 2, 4, 6); differs wildly on excluded index 3
    np.savez(
        preds_a,
        nll=np.array([0.5, 0.5, 0.8, 9.9, 0.8, 0.5, 0.8], dtype=np.float32),
        t1=np.array([1, 1, 1, 0, 1, 1, 1], dtype=np.float32),
        t3=np.ones(7, dtype=np.float32),
    )
    np.savez(
        preds_b,
        nll=np.array([0.5, 0.5, 1.0, 0.1, 1.0, 0.5, 1.0], dtype=np.float32),
        t1=np.array([1, 1, 0, 1, 0, 1, 0], dtype=np.float32),
        t3=np.ones(7, dtype=np.float32),
    )

    cmp = compare_arms(preds_a, preds_b, test_jsonl, n_boot=200, seed=0)
    assert cmp["arm_a"] == "full_nc3"
    assert cmp["arm_b"] == "head_nc3"
    # Headline includes 6 rows (index 3 excluded): A hits 6/6, B hits 3/6 -> +50.0pp
    assert cmp["headline"]["diff_top1"] == 50.0
    assert cmp["headline"]["diff_nll"] == -0.1
    # Moves 11+ includes 3 rows (indices 2, 4, 6): A hits 3/3, B hits 0/3 -> +100.0pp
    assert cmp["moves_11_plus"]["diff_top1"] == 100.0
    assert cmp["moves_11_plus"]["diff_nll"] == -0.2
    assert "standard_slices" in cmp
    assert cmp["standard_slices"]["color"]["white"]["n"] == 4
    assert cmp["standard_slices"]["color"]["black"]["n"] == 2


def test_classify_phase_and_standard_slices():
    # Opening is always moves 1-10 regardless of material
    assert classify_phase("4k3/8/8/8/8/8/8/4K3 w - - 0 5", 5) == "opening"
    # Queenless position at move 15 is endgame
    assert classify_phase("r3k2r/ppp2ppp/8/8/8/8/PPP2PPP/R3K2R w KQkq - 0 15", 15) == "endgame"
    # Both sides non-pawn material <= 13 (Q+N = 12 vs Q+B = 12) at move 20 is endgame
    assert classify_phase("4k3/8/3q1b2/8/8/3Q1N2/8/4K3 w - - 0 20", 20) == "endgame"
    # Full middlegame with queens and >13 NPM
    assert classify_phase(chess.STARTING_FEN, 12) == "middlegame"

    start_fen = chess.STARTING_FEN
    end_fen = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 25"
    b_nc3 = chess.Board()
    b_nc3.push_san("e4")
    b_nc3.push_san("e5")
    rows = [
        {**_row(0, 0, "white", start_fen, "e2e4"), "is_clock_valid": True, "think_time_sec": 0.1, "self_clk_sec": 179.0},
        {**_row(0, 2, "white", b_nc3.fen(), "b1c3"), "is_clock_valid": True, "think_time_sec": 0.5, "self_clk_sec": 175.0},
        {**_row(0, 22, "white", start_fen, "a2a3"), "is_clock_valid": True, "think_time_sec": 2.0, "self_clk_sec": 45.0},
        {**_row(0, 48, "white", end_fen, "e2e3"), "is_clock_valid": True, "think_time_sec": 9.5, "self_clk_sec": 4.0},
    ]
    train_counts = {" ".join(start_fen.split()[:4]): 10}
    meta = annotate_test_rows(rows, train_pos_counts=train_counts)
    nll = np.array([0.2, 0.4, 1.0, 1.2], dtype=np.float32)
    t1 = np.array([1, 1, 1, 0], dtype=np.float32)
    t3 = np.ones(4, dtype=np.float32)
    gnll = np.array([1.0, 1.0, 1.2, 1.3], dtype=np.float32)
    gt1 = np.array([0, 1, 0, 0], dtype=np.float32)
    gt3 = np.ones(4, dtype=np.float32)
    sl = compute_standard_slices(meta, nll, t1, t3, gnll, gt1, gt3, n_boot=100, seed=0)
    assert sl["phase"]["opening"]["n"] == 2
    assert sl["phase"]["middlegame"]["n"] == 1
    assert sl["phase"]["endgame"]["n"] == 1
    assert sl["think_time"]["<=0.2s"]["n"] == 1
    assert sl["think_time"][">8s"]["n"] == 1
    assert sl["own_clock"][">60s"]["n"] == 2
    assert sl["own_clock"]["<5s"]["n"] == 1
    assert sl["familiarity"]["seen_ge5"]["n"] == 2
    assert sl["familiarity"]["novel_lt5"]["n"] == 2

