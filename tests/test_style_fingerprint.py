"""Unit tests for pipeline/style_fingerprint.py (hand-checked games + closeness gates)."""

from __future__ import annotations

import math

import chess

from pipeline.style_fingerprint import (
    analyze_game_moves,
    analyze_pgn_text,
    build_reference_report,
    compare_style_fingerprint,
    filter_last_n_games,
)


def _uci_list_to_moves(ucis: list[str]) -> list[chess.Move]:
    return [chess.Move.from_uci(u) for u in ucis]


def test_hand_checked_game_metrics_no_sac():
    # White plays 1.e4 e5 2.Nc3 Nf6 3.Bc4 Nc6 4.Nf3 Bb4 5.O-O O-O 6.Nd5 Nxd5 7.Bxd5 d6 8.Bxc6 bxc6 9.c3 Ba5 10.Qa4 Bb6
    # Check: white_move2_san == "Nc3", both castle kingside on move 5, White plays BxN on c6,
    # Black plays Ba5 (retreat from b4 to a5? No, b4->a5 is forward for Black; wait: rank 3->4 for Black is retreat!)
    ucis = [
        "e2e4", "e7e5",
        "b1c3", "g8f6",
        "f1c4", "b8c6",
        "g1f3", "f8b4",
        "e1g1", "e8g8",
        "c3d5", "f6d5",
        "c4d5", "d7d6",
        "d5c6", "b7c6",
        "c2c3", "b4a5",
        "d1a4", "a5b6",
        "a4d1", "c8d7",  # White retreats queen a4->d1 (rank 3->0) at ply 20 (move 11!)
    ]
    rec = analyze_game_moves(
        _uci_list_to_moves(ucis),
        subject_color=chess.WHITE,
        result="1-0",
    )
    assert rec is not None
    assert rec["white"] is True
    assert rec["score"] == 1.0
    assert rec["white_move2_san"] == "Nc3"
    assert "sac" not in rec["me"]
    assert "sac" not in rec["op"]

    # Castling on ply 8 (move 5) for White, ply 9 (move 5) for Black
    assert rec["me"]["castle_side"] == "K"
    assert rec["me"]["castle_ply"] == 8
    assert rec["op"]["castle_side"] == "K"
    assert rec["op"]["castle_ply"] == 9

    # White played Bxd5 (Bishop takes Knight) AND Bxc6 (Bishop takes Knight) -> 2 BxN; Black played Nxd5 (not NxB)
    assert rec["me"]["BxN"] == 2
    assert rec["me"]["NxB"] == 0
    assert rec["op"]["BxN"] == 0

    # Retreats: White's Qa4->d1 (rank 3 -> 0) is 1 retreat; Black's Bb4->a5 (rank 3 -> 4) & Ba5->b6 (rank 4 -> 5) = 2 retreats
    assert rec["me"]["retreats"] == 1
    assert rec["op"]["retreats"] == 2

    # Moves 11-40 (20 <= ply < 80): White played Qd1 at ply 20, Black played Bd7 at ply 21
    assert rec["me"]["piece_mid"]["Q"] == 1
    assert sum(rec["me"]["piece_mid"].values()) == 1
    assert rec["op"]["piece_mid"]["B"] == 1

    # First queen move for White was ply 18 (move 10 -> not by move 6)
    assert rec["me"]["q_first_ply"] == 18


def test_sustained_state_flags_and_last_n_nc3_filter():
    # White wins a queen on move 3 and keeps >= +3 for >= 4 consecutive plies
    pgn_nc3 = """[Event "Live Chess"]
[UTCDate "2026.01.02"]
[UTCTime "12:00:00"]
[White "TestHero"]
[Black "OpponentA"]
[Result "1-0"]
[WhiteElo "1650"]
[BlackElo "1650"]

1. e4 e5 2. Nc3 Qh4 3. Nf3 Qxe4+ 4. Nxe4 d5 5. Nc3 Nf6 6. Nxe5 Bd6 7. d4 O-O 1-0
"""
    pgn_d4 = """[Event "Live Chess"]
[UTCDate "2026.01.03"]
[UTCTime "12:00:00"]
[White "TestHero"]
[Black "OpponentB"]
[Result "0-1"]
[WhiteElo "1650"]
[BlackElo "1650"]

1. e4 e5 2. d4 exd4 3. Qxd4 Nc6 4. Qe3 Nf6 0-1
"""
    pgn_black = """[Event "Live Chess"]
[UTCDate "2026.01.04"]
[UTCTime "12:00:00"]
[White "OpponentC"]
[Black "TestHero"]
[Result "0-1"]
[WhiteElo "1650"]
[BlackElo "1650"]

1. d4 g6 2. c4 Bg7 3. Nc3 d6 4. e4 Nf6 5. Nf3 O-O 0-1
"""
    r1 = analyze_pgn_text(pgn_nc3, "testhero")
    r2 = analyze_pgn_text(pgn_d4, "testhero")
    r3 = analyze_pgn_text(pgn_black, "testhero")
    assert r1 is not None and r2 is not None and r3 is not None
    assert r1["white_move2_san"] == "Nc3"
    assert r2["white_move2_san"] == "d4"
    assert "up3" in r1["flag"]  # White won the Black Queen and held +3 for >=4 plies

    filtered = filter_last_n_games([r1, r2, r3], last_n=3, white_move2="Nc3")
    assert len(filtered) == 2  # r2 (2.d4 White) excluded; r1 (2.Nc3 White) and r3 (Black) kept
    assert all((not r["white"]) or r["white_move2_san"] == "Nc3" for r in filtered)


def test_closeness_and_3se_gate():
    # Construct synthetic game records where player castles K 100%, generic 20%, clone 60% -> closeness = 0.5
    def _make_rec(castle_k: bool, bxn: int) -> dict:
        me = {
            "moves": 20, "capt": 4, "check": 1,
            "castle_ply": 12 if castle_k else None,
            "castle_side": "K" if castle_k else None,
            "BxN": bxn, "NxB": 0, "q_first_ply": 16, "h_push_20": 0,
            "piece": {"P": 5, "N": 4, "B": 3, "R": 3, "Q": 3, "K": 2},
            "piece_mid": {"P": 3, "N": 2, "B": 2, "R": 2, "Q": 3, "K": 1},
            "retreats": 2, "promo": 0,
        }
        return {
            "score": 0.5, "white": True, "elo_me": 1650, "elo_op": 1650,
            "plies": 40, "start_ply": 0, "term": "", "flag": {},
            "me": me, "op": dict(me), "mat_at": {}, "date": "", "date_utc": "", "white_move2_san": "Nc3",
        }

    player = [_make_rec(True, 1) for _ in range(50)]
    generic = [_make_rec(i < 10, 0) for i in range(50)]  # 20% K-castle, 0 BxN
    clone = [_make_rec(i < 30, 1 if i < 25 else 0) for i in range(50)]  # 60% K-castle, 50 BxN/100

    ref = build_reference_report(player, n_boot=200, seed=0)
    assert math.isclose(ref["player"]["castle_k_pct"]["value"], 100.0)

    cmp = compare_style_fingerprint(player, generic, clone, mode="startpos", n_boot=300, seed=0)
    ck = cmp["high_signal_traits"]["castle_k_pct"]
    assert ck["passes_3se_gate"] is True
    assert math.isclose(ck["closeness"], 0.5, abs_tol=1e-3)

    bxn = cmp["high_signal_traits"]["bxn_per_100"]
    assert bxn["passes_3se_gate"] is True
    assert math.isclose(bxn["closeness"], 0.5, abs_tol=1e-3)
    assert math.isclose(bxn["abs_err_from_1"], 0.5, abs_tol=1e-3)
    assert bxn["status"] == "MATCH"

    # Overshoot detection (> 1.5 marked OVERSHOOT) & paired comparison
    from pipeline.style_fingerprint import compare_two_arms_paired

    over_clone = [_make_rec(True, 2) for _ in range(50)]  # BxN=200 vs player 100 / generic 0 -> closeness 2.0
    cmp_over = compare_style_fingerprint(player, generic, over_clone, mode="startpos", n_boot=200, seed=0)
    assert cmp_over["high_signal_traits"]["bxn_per_100"]["status"] == "OVERSHOOT"
    assert cmp_over["summary_gates"]["all_gated_traits"]["status"] == "OVERSHOOT"

    paired = compare_two_arms_paired(player, generic, clone, over_clone, mode="startpos", n_boot=200, seed=0)
    assert paired["n_paired_games"] == 50
    assert math.isclose(paired["gated_traits"]["bxn_per_100"]["diff_abs_err"], -0.5, abs_tol=1e-3)
