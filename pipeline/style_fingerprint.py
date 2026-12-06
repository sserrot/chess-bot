#!/usr/bin/env python3
"""Style fingerprint evaluation (Round 4 Part B, Round 5 item 5, Round 6 Step 8).

Ported from analysis/scripts/style.py and style_agg.py (dropping the crude `sac` counter).
Computes game-level behavioral & outcome statistics for:
- Real PGN archives (all games + last-3,000 filtered to exclude non-2.Nc3 White games)
- Batched rollout JSONL files from pipeline/eval_rollouts.py (startpos & paired move-11)
- Bootstrap 95% CIs and high-signal closeness: (clone - generic_maia) / (player - generic_maia)
  gated on traits where |player - generic_maia| >= 3 * bootstrap_SE.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import chess
import chess.pgn
import numpy as np

VAL = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
PT = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}

OPENING_HIGH_SIGNAL_TRAITS = [
    ("castle_k_pct", "Castles kingside (%)"),
    ("castle_never_pct", "Never castled (%)"),
    ("median_castle_move", "Median castling move"),
]

POST_OPENING_HIGH_SIGNAL_TRAITS = [
    ("bxn_per_100", "B×N per 100 games"),
    ("piece_mid_Q_pct", "Queen share, moves 11–40 (%)"),
    ("retreat_pct", "Piece retreats (% of moves)"),
    ("piece_mid_P_pct", "Pawn share, moves 11–40 (%)"),
]

ALL_BEHAVIOR_METRICS = [
    "bxn_per_100",
    "nxb_per_100",
    "castle_k_pct",
    "castle_q_pct",
    "castle_never_pct",
    "median_castle_move",
    "piece_all_P_pct",
    "piece_all_N_pct",
    "piece_all_B_pct",
    "piece_all_R_pct",
    "piece_all_Q_pct",
    "piece_all_K_pct",
    "piece_mid_P_pct",
    "piece_mid_N_pct",
    "piece_mid_B_pct",
    "piece_mid_R_pct",
    "piece_mid_Q_pct",
    "piece_mid_K_pct",
    "capture_pct",
    "check_pct",
    "retreat_pct",
    "h_push_20_per_game",
    "queen_by_move6_pct",
    "promo_per_100",
    "mean_plies",
    "median_plies",
]


def side_stats() -> dict:
    return {
        "moves": 0,
        "capt": 0,
        "check": 0,
        "castle_ply": None,
        "castle_side": None,
        "BxN": 0,
        "NxB": 0,
        "q_first_ply": None,
        "h_push_20": 0,
        "piece": {k: 0 for k in "PNBRQK"},
        "piece_mid": {k: 0 for k in "PNBRQK"},
        "retreats": 0,
        "promo": 0,
    }


def _parse_utc_iso(headers: chess.pgn.Headers) -> str:
    d = headers.get("UTCDate") or headers.get("Date") or "2020.01.01"
    t = headers.get("UTCTime") or headers.get("StartTime") or "00:00:00"
    try:
        dt = datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return "2020-01-01T00:00:00Z"


def analyze_game_moves(
    moves: Iterable[chess.Move],
    *,
    subject_color: chess.Color,
    result: str,
    start_fen: str = chess.STARTING_FEN,
    start_ply: int = 0,
    elo_me: int | None = None,
    elo_op: int | None = None,
    term: str = "",
    date: str = "",
    date_utc: str = "",
) -> dict | None:
    """Compute per-game style features matching analysis/scripts/style.py (without crude `sac`)."""
    if result not in ("1-0", "0-1", "1/2-1/2"):
        return None
    me = subject_color
    score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == (me == chess.WHITE))
    board = chess.Board(start_fen)
    st = {True: side_stats(), False: side_stats()}  # True = subject ("me")
    run: dict[str, int] = {}
    flag: dict[str, int] = {}
    ply = int(start_ply)
    mat_at: dict[str, int] = {}
    white_move2_san: str | None = None
    black_move1_san: str | None = None

    need = {"up3": 4, "down3": 4, "up1": 4, "down1": 4}

    for mv in moves:
        if start_ply == 0 and ply == 1 and board.turn == chess.BLACK:
            black_move1_san = board.san(mv).rstrip("+#")
        if start_ply == 0 and ply == 2 and board.turn == chess.WHITE:
            white_move2_san = board.san(mv).rstrip("+#")

        mine = board.turn == me
        s = st[mine]
        p = board.piece_type_at(mv.from_square)
        if p is None:
            break
        cap = board.is_capture(mv)
        if cap:
            victim = chess.PAWN if board.is_en_passant(mv) else board.piece_type_at(mv.to_square)
        else:
            victim = None

        s["moves"] += 1
        s["piece"][PT[p]] += 1
        if 20 <= ply < 80:
            s["piece_mid"][PT[p]] += 1

        if cap:
            s["capt"] += 1
            if p == chess.BISHOP and victim == chess.KNIGHT:
                s["BxN"] += 1
            if p == chess.KNIGHT and victim == chess.BISHOP:
                s["NxB"] += 1

        if board.is_castling(mv):
            s["castle_ply"] = ply
            s["castle_side"] = "K" if board.is_kingside_castling(mv) else "Q"

        if p == chess.QUEEN and s["q_first_ply"] is None:
            s["q_first_ply"] = ply
        if p == chess.PAWN and chess.square_file(mv.from_square) == 7 and ply < 40:
            s["h_push_20"] += 1
        if mv.promotion:
            s["promo"] += 1
        if p != chess.PAWN and p != chess.KING:
            fr, to = chess.square_rank(mv.from_square), chess.square_rank(mv.to_square)
            if (to < fr) if board.turn == chess.WHITE else (to > fr):
                s["retreats"] += 1
        if board.gives_check(mv):
            s["check"] += 1

        board.push(mv)
        ply += 1

        mB = len(board.pieces(chess.BISHOP, me))
        mN = len(board.pieces(chess.KNIGHT, me))
        oB = len(board.pieces(chess.BISHOP, not me))
        oN = len(board.pieces(chess.KNIGHT, not me))
        mQ = len(board.pieces(chess.QUEEN, me))
        oQ = len(board.pieces(chess.QUEEN, not me))
        mR = len(board.pieces(chess.ROOK, me))
        oR = len(board.pieces(chess.ROOK, not me))
        mP = len(board.pieces(chess.PAWN, me))
        oP = len(board.pieces(chess.PAWN, not me))

        diff = (mP - oP) + 3 * (mN + mB - oN - oB) + 5 * (mR - oR) + 9 * (mQ - oQ)
        abs_diff_le1 = abs(diff) <= 1
        total_q = mQ + oQ

        states = {
            "bpair_me": mB == 2 and oB < 2 and abs_diff_le1,
            "bpair_op": oB == 2 and mB < 2 and abs_diff_le1,
            "B_me_vs_N_op": mB > oB and mN < oN and (mB + mN == oB + oN) and abs_diff_le1,
            "N_me_vs_B_op": mN > oN and mB < oB and (mB + mN == oB + oN) and abs_diff_le1,
            "up3": diff >= 3,
            "down3": diff <= -3,
            "up1": 1 <= diff < 3,
            "down1": -3 < diff <= -1,
            "opp_colour_B": (
                mB == 1
                and oB == 1
                and mN == 0
                and oN == 0
                and total_q == 0
                and ((chess.BB_LIGHT_SQUARES & int(board.pieces(chess.BISHOP, me))) > 0)
                != ((chess.BB_LIGHT_SQUARES & int(board.pieces(chess.BISHOP, not me))) > 0)
            ),
            "rook_end": (total_q == 0 and mB == 0 and oB == 0 and mN == 0 and oN == 0 and mR >= 1 and oR >= 1),
            "minor_end": (total_q == 0 and mR == 0 and oR == 0 and (mB + mN + oB + oN) >= 1),
            "pawn_end": (total_q == 0 and mR == 0 and oR == 0 and mB == 0 and oB == 0 and mN == 0 and oN == 0),
            "queenless": total_q == 0,
        }
        for k, v in states.items():
            run[k] = run.get(k, 0) + 1 if v else 0
            if run[k] >= need.get(k, 6) and k not in flag:
                flag[k] = ply
        if ply in (20, 40, 60):
            mat_at[str(ply)] = diff

    return {
        "score": score,
        "white": me == chess.WHITE,
        "elo_me": elo_me,
        "elo_op": elo_op,
        "plies": ply,
        "start_ply": int(start_ply),
        "term": term,
        "flag": flag,
        "me": st[True],
        "op": st[False],
        "mat_at": mat_at,
        "date": date,
        "date_utc": date_utc,
        "white_move2_san": white_move2_san,
        "black_move1_san": black_move1_san,
    }


def analyze_pgn_text(text: str, player_lower: str) -> dict | None:
    g = chess.pgn.read_game(io.StringIO(text))
    if g is None:
        return None
    h = g.headers
    w = h.get("White", "").lower()
    b = h.get("Black", "").lower()
    if player_lower not in (w, b):
        return None
    me = chess.WHITE if w == player_lower else chess.BLACK
    try:
        elo_me = int(h["WhiteElo" if me == chess.WHITE else "BlackElo"])
        elo_op = int(h["BlackElo" if me == chess.WHITE else "WhiteElo"])
    except Exception:
        return None
    return analyze_game_moves(
        g.mainline_moves(),
        subject_color=me,
        result=h.get("Result", "*"),
        start_fen=chess.STARTING_FEN,
        start_ply=0,
        elo_me=elo_me,
        elo_op=elo_op,
        term=h.get("Termination", ""),
        date=h.get("UTCDate", h.get("Date", "")),
        date_utc=_parse_utc_iso(h),
    )


def _parse_pgn_chunk(args: tuple[list[str], str]) -> list[dict]:
    texts, player_lower = args
    out: list[dict] = []
    for txt in texts:
        rec = analyze_pgn_text(txt, player_lower)
        if rec is not None:
            out.append(rec)
    return out


def parse_pgn_file(pgn_path: Path, player_name: str, *, workers: int | None = None) -> list[dict]:
    """Parse all games for player_name from a PGN file into per-game style records."""
    player_lower = player_name.strip().lower()
    if not player_lower:
        raise ValueError("Player username is required (pass --player or set CHESS_PLAYER)")
    txt = pgn_path.read_text(encoding="utf-8", errors="replace")
    raw_games = ["[Event " + t for t in re.split(r"(?:^|\n)\[Event ", txt) if t.strip()]
    if workers is None:
        workers = min(8, os.cpu_count() or 1)

    if workers <= 1 or len(raw_games) < 400:
        return _parse_pgn_chunk((raw_games, player_lower))

    chunk_size = max(100, (len(raw_games) + workers * 2 - 1) // (workers * 2))
    chunks = [(raw_games[i : i + chunk_size], player_lower) for i in range(0, len(raw_games), chunk_size)]
    records: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_parse_pgn_chunk, chunks):
            records.extend(part)
    return records


def parse_rollout_jsonl(jsonl_path: Path, *, move11_only: bool = False) -> list[dict]:
    """Parse rolled-out games written by pipeline/eval_rollouts.py into per-game style records."""
    records: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            start_ply = int(g.get("start_ply", 0))
            use_m11 = move11_only or start_ply > 0
            start_fen = g.get("start_fen", chess.STARTING_FEN) if use_m11 else chess.STARTING_FEN
            raw_moves = g["rollout_moves"] if use_m11 else g["uci_moves"]
            moves = [chess.Move.from_uci(u) for u in raw_moves]
            rec = analyze_game_moves(
                moves,
                subject_color=chess.WHITE if g["clone_is_white"] else chess.BLACK,
                result=g["result"],
                start_fen=start_fen,
                start_ply=start_ply if use_m11 else 0,
                term=str(g.get("termination", "")),
            )
            if rec is not None:
                records.append(rec)
    return records


def parse_test_move11_continuations(
    pgn_path: Path,
    test_jsonl: Path,
    player_name: str,
) -> list[dict]:
    """Extract the player's actual continuations from the exact ply-20/21 test games used in move11 rollouts."""
    player_lower = player_name.strip().lower()
    targets: dict[tuple[str, str], tuple[int, bool]] = {}
    needed_dates: set[str] = set()
    seen_gids: set[int] = set()
    with test_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = int(r["game_idx"])
            ply = int(r["ply"])
            if gid not in seen_gids and ply in (20, 21):
                seen_gids.add(gid)
                targets[(r["date"], r["fen"])] = (ply, r["color"] == "white")
                needed_dates.add(r["date"])

    records: list[dict] = []
    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            dt_iso = _parse_utc_iso(g.headers)
            if dt_iso not in needed_dates:
                continue
            w = g.headers.get("White", "").lower()
            b = g.headers.get("Black", "").lower()
            if player_lower not in (w, b):
                continue
            board = g.board()
            all_mvs = list(g.mainline_moves())
            for ply_idx, mv in enumerate(all_mvs):
                if ply_idx in (20, 21):
                    key = (dt_iso, board.fen())
                    if key in targets:
                        start_ply, is_white = targets[key]
                        rec = analyze_game_moves(
                            all_mvs[ply_idx:],
                            subject_color=chess.WHITE if is_white else chess.BLACK,
                            result=g.headers.get("Result", "*"),
                            start_fen=board.fen(),
                            start_ply=start_ply,
                            term=g.headers.get("Termination", ""),
                            date=g.headers.get("UTCDate", ""),
                            date_utc=dt_iso,
                        )
                        if rec is not None:
                            records.append(rec)
                        break
                if ply_idx > 21:
                    break
                board.push(mv)
    return records


def filter_last_n_games(
    records: list[dict],
    *,
    last_n: int = 3000,
    white_move2: str | None = "Nc3",
    black_move1: str | None = None,
) -> list[dict]:
    """Select the newest last_n games chronologically and optionally filter White move-2 / Black move-1."""
    ordered = [r for _, r in sorted(enumerate(records), key=lambda x: (x[1].get("date_utc", ""), x[0]))]
    window = ordered[-last_n:] if last_n > 0 else ordered
    out = []
    for r in window:
        if white_move2 and r["white"] and r.get("white_move2_san") != white_move2:
            continue
        if black_move1 and (not r["white"]) and r.get("black_move1_san") != black_move1:
            continue
        out.append(r)
    return out


def _extract_side_arrays(records: list[dict], who: str = "me") -> dict[str, np.ndarray]:
    n = len(records)
    bxn = np.empty(n, dtype=np.float64)
    nxb = np.empty(n, dtype=np.float64)
    ck = np.empty(n, dtype=np.float64)
    cq = np.empty(n, dtype=np.float64)
    cnever = np.empty(n, dtype=np.float64)
    cmove = np.full(n, np.nan, dtype=np.float64)
    moves = np.empty(n, dtype=np.float64)
    capt = np.empty(n, dtype=np.float64)
    chk = np.empty(n, dtype=np.float64)
    retreats = np.empty(n, dtype=np.float64)
    hpush = np.empty(n, dtype=np.float64)
    q6 = np.empty(n, dtype=np.float64)
    promo = np.empty(n, dtype=np.float64)
    plies = np.empty(n, dtype=np.float64)
    p_all = {p: np.empty(n, dtype=np.float64) for p in "PNBRQK"}
    p_mid = {p: np.empty(n, dtype=np.float64) for p in "PNBRQK"}

    for i, r in enumerate(records):
        s = r[who]
        bxn[i] = s["BxN"]
        nxb[i] = s["NxB"]
        cs = s["castle_side"]
        ck[i] = 1.0 if cs == "K" else 0.0
        cq[i] = 1.0 if cs == "Q" else 0.0
        cnever[i] = 1.0 if cs is None else 0.0
        if s["castle_ply"] is not None:
            cmove[i] = float(s["castle_ply"] // 2 + 1)
        moves[i] = s["moves"]
        capt[i] = s["capt"]
        chk[i] = s["check"]
        retreats[i] = s["retreats"]
        hpush[i] = s["h_push_20"]
        qf = s["q_first_ply"]
        q6[i] = 1.0 if (qf is not None and (qf // 2 + 1) <= 6) else 0.0
        promo[i] = s["promo"]
        plies[i] = r["plies"]
        for p in "PNBRQK":
            p_all[p][i] = s["piece"][p]
            p_mid[p][i] = s["piece_mid"][p]

    out = {
        "bxn": bxn,
        "nxb": nxb,
        "ck": ck,
        "cq": cq,
        "cnever": cnever,
        "cmove": cmove,
        "moves": moves,
        "capt": capt,
        "chk": chk,
        "retreats": retreats,
        "hpush": hpush,
        "q6": q6,
        "promo": promo,
        "plies": plies,
    }
    for p in "PNBRQK":
        out[f"p_all_{p}"] = p_all[p]
        out[f"p_mid_{p}"] = p_mid[p]
    return out


def _compute_metrics_from_arrays(arrs: dict[str, np.ndarray], idx: np.ndarray | None = None) -> dict[str, np.ndarray | float]:
    """Compute all behavior metrics for either a single sample (idx=None) or a [B, N] bootstrap index matrix."""
    axis = None if idx is None else 1

    def _sel(key: str) -> np.ndarray:
        a = arrs[key]
        return a if idx is None else a[idx]

    def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray | float:
        s_num = num.sum(axis=axis)
        s_den = den.sum(axis=axis)
        if axis is None:
            return float(100.0 * s_num / s_den) if s_den > 0 else 0.0
        return np.where(s_den > 0, 100.0 * s_num / np.maximum(1e-12, s_den), 0.0)

    cm = _sel("cmove")
    if axis is None:
        valid_cm = cm[~np.isnan(cm)]
        med_castle = float(np.median(valid_cm)) if len(valid_cm) else 0.0
        med_plies = float(np.median(_sel("plies"))) if len(arrs["plies"]) else 0.0
    else:
        med_castle = np.nanmedian(cm, axis=1)
        med_castle = np.where(np.isnan(med_castle), 0.0, med_castle)
        med_plies = np.median(_sel("plies"), axis=1)

    tot_all = sum(_sel(f"p_all_{p}") for p in "PNBRQK")
    tot_mid = sum(_sel(f"p_mid_{p}") for p in "PNBRQK")
    mvs = _sel("moves")

    res: dict[str, np.ndarray | float] = {
        "bxn_per_100": 100.0 * _sel("bxn").mean(axis=axis),
        "nxb_per_100": 100.0 * _sel("nxb").mean(axis=axis),
        "castle_k_pct": 100.0 * _sel("ck").mean(axis=axis),
        "castle_q_pct": 100.0 * _sel("cq").mean(axis=axis),
        "castle_never_pct": 100.0 * _sel("cnever").mean(axis=axis),
        "median_castle_move": med_castle,
        "capture_pct": _safe_ratio(_sel("capt"), mvs),
        "check_pct": _safe_ratio(_sel("chk"), mvs),
        "retreat_pct": _safe_ratio(_sel("retreats"), mvs),
        "h_push_20_per_game": _sel("hpush").mean(axis=axis),
        "queen_by_move6_pct": 100.0 * _sel("q6").mean(axis=axis),
        "promo_per_100": 100.0 * _sel("promo").mean(axis=axis),
        "mean_plies": _sel("plies").mean(axis=axis),
        "median_plies": med_plies,
    }
    for p in "PNBRQK":
        res[f"piece_all_{p}_pct"] = _safe_ratio(_sel(f"p_all_{p}"), tot_all)
        res[f"piece_mid_{p}_pct"] = _safe_ratio(_sel(f"p_mid_{p}"), tot_mid)
    return res


def _outcome_score_ci(scores: list[float], *, n_boot: int = 2000, seed: int = 42) -> dict:
    n = len(scores)
    if n == 0:
        return {"n": 0, "score_pct": None, "ci95": None}
    arr = np.asarray(scores, dtype=np.float64)
    val = round(float(100.0 * arr.mean()), 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    b = 100.0 * arr[idx].mean(axis=1)
    return {"n": n, "score_pct": val, "ci95": [round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2)]}


def summarize_outcomes(records: list[dict], *, n_boot: int = 2000, seed: int = 42) -> dict:
    """Compute raw outcome scores + 95% bootstrap CIs (Round 4 Part A & Part B)."""
    def _sel(pred) -> list[float]:
        return [float(r["score"]) for r in records if pred(r)]

    up = [r for r in records if "up3" in r["flag"] and ("down3" not in r["flag"] or r["flag"]["up3"] < r["flag"]["down3"])]
    dn = [r for r in records if "down3" in r["flag"] and ("up3" not in r["flag"] or r["flag"]["down3"] < r["flag"]["up3"])]
    first_up_vals = [1.0] * len(up) + [0.0] * len(dn)

    return {
        "overall": _outcome_score_ci([float(r["score"]) for r in records], n_boot=n_boot, seed=seed),
        "white": _outcome_score_ci(_sel(lambda r: r["white"]), n_boot=n_boot, seed=seed + 1),
        "black": _outcome_score_ci(_sel(lambda r: not r["white"]), n_boot=n_boot, seed=seed + 2),
        "excl_B_vs_N": _outcome_score_ci(
            _sel(lambda r: "B_me_vs_N_op" in r["flag"] and "N_me_vs_B_op" not in r["flag"]), n_boot=n_boot, seed=seed + 3
        ),
        "excl_N_vs_B": _outcome_score_ci(
            _sel(lambda r: "N_me_vs_B_op" in r["flag"] and "B_me_vs_N_op" not in r["flag"]), n_boot=n_boot, seed=seed + 4
        ),
        "bpair_me": _outcome_score_ci(_sel(lambda r: "bpair_me" in r["flag"]), n_boot=n_boot, seed=seed + 5),
        "bpair_op": _outcome_score_ci(_sel(lambda r: "bpair_op" in r["flag"]), n_boot=n_boot, seed=seed + 6),
        "queens_off_by_20": _outcome_score_ci(
            _sel(lambda r: r["flag"].get("queenless") is not None and r["flag"]["queenless"] <= 40),
            n_boot=n_boot,
            seed=seed + 7,
        ),
        "queens_stay_on_30": _outcome_score_ci(
            _sel(lambda r: "queenless" not in r["flag"] and r["plies"] >= 60), n_boot=n_boot, seed=seed + 8
        ),
        "opp_castle": _outcome_score_ci(
            _sel(
                lambda r: r["me"]["castle_side"] is not None
                and r["op"]["castle_side"] is not None
                and r["me"]["castle_side"] != r["op"]["castle_side"]
            ),
            n_boot=n_boot,
            seed=seed + 9,
        ),
        "same_castle": _outcome_score_ci(
            _sel(lambda r: r["me"]["castle_side"] is not None and r["me"]["castle_side"] == r["op"]["castle_side"]),
            n_boot=n_boot,
            seed=seed + 10,
        ),
        "len_le20": _outcome_score_ci(_sel(lambda r: (r["plies"] + 1) // 2 <= 20), n_boot=n_boot, seed=seed + 11),
        "len_21_40": _outcome_score_ci(_sel(lambda r: 21 <= (r["plies"] + 1) // 2 <= 40), n_boot=n_boot, seed=seed + 12),
        "len_gt60": _outcome_score_ci(_sel(lambda r: (r["plies"] + 1) // 2 > 60), n_boot=n_boot, seed=seed + 13),
        "first_up3_share": _outcome_score_ci(first_up_vals, n_boot=n_boot, seed=seed + 14),
        "conv_up3_me": _outcome_score_ci([float(r["score"]) for r in up], n_boot=n_boot, seed=seed + 15),
        "conv_up3_op": _outcome_score_ci([float(1.0 - r["score"]) for r in dn], n_boot=n_boot, seed=seed + 16),
        "opp_colour_B": _outcome_score_ci(_sel(lambda r: "opp_colour_B" in r["flag"]), n_boot=n_boot, seed=seed + 17),
    }


def summarize_behavior(
    records: list[dict],
    *,
    who: str = "me",
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, dict], dict[str, np.ndarray]]:
    """Return (metric -> {value, ci95}, metric -> bootstrap_samples) for records."""
    if not records:
        return {}, {}
    arrs = _extract_side_arrays(records, who=who)
    point = _compute_metrics_from_arrays(arrs, idx=None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(records), size=(n_boot, len(records)))
    boot = _compute_metrics_from_arrays(arrs, idx=idx)

    summary: dict[str, dict] = {}
    boot_arrays: dict[str, np.ndarray] = {}
    for k in ALL_BEHAVIOR_METRICS:
        v = float(point[k])
        b = np.asarray(boot[k], dtype=np.float64)
        boot_arrays[k] = b
        summary[k] = {
            "value": round(v, 3),
            "ci95": [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)],
            "se": round(float(np.std(b, ddof=1)), 4),
        }
    return summary, boot_arrays


def build_reference_report(records: list[dict], *, n_boot: int = 2000, seed: int = 42) -> dict:
    """Emit player + opponents behavior and outcome tables for a PGN slice."""
    me_beh, _ = summarize_behavior(records, who="me", n_boot=n_boot, seed=seed)
    op_beh, _ = summarize_behavior(records, who="op", n_boot=n_boot, seed=seed + 100)
    outcomes = summarize_outcomes(records, n_boot=n_boot, seed=seed + 200)
    return {
        "n_games": len(records),
        "n_white": sum(1 for r in records if r["white"]),
        "n_black": sum(1 for r in records if not r["white"]),
        "player": me_beh,
        "opponents": op_beh,
        "outcomes": outcomes,
    }


def compare_style_fingerprint(
    player_records: list[dict],
    generic_records: list[dict],
    clone_records: list[dict],
    *,
    opponent_records: list[dict] | None = None,
    mode: str = "startpos",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compare player vs opponents vs generic_maia vs clone and compute high-signal closeness with CIs."""
    pl_beh, pl_boot = summarize_behavior(player_records, who="me", n_boot=n_boot, seed=seed)
    op_beh, _ = (
        summarize_behavior(opponent_records, who="op", n_boot=n_boot, seed=seed + 10)
        if opponent_records is not None
        else summarize_behavior(player_records, who="op", n_boot=n_boot, seed=seed + 10)
    )
    gen_beh, gen_boot = summarize_behavior(generic_records, who="me", n_boot=n_boot, seed=seed + 20)
    cl_beh, cl_boot = summarize_behavior(clone_records, who="me", n_boot=n_boot, seed=seed + 30)

    candidates = (
        OPENING_HIGH_SIGNAL_TRAITS + POST_OPENING_HIGH_SIGNAL_TRAITS
        if mode == "startpos"
        else list(POST_OPENING_HIGH_SIGNAL_TRAITS)
    )
    opening_keys = {k for k, _ in OPENING_HIGH_SIGNAL_TRAITS}
    post_keys = {k for k, _ in POST_OPENING_HIGH_SIGNAL_TRAITS}

    high_signal: dict[str, dict] = {}
    gated_all_boot: list[np.ndarray] = []
    gated_post_boot: list[np.ndarray] = []
    gated_all_point: list[float] = []
    gated_post_point: list[float] = []

    for key, label in candidates:
        p_val = pl_beh[key]["value"]
        o_val = op_beh[key]["value"] if key in op_beh else None
        g_val = gen_beh[key]["value"]
        c_val = cl_beh[key]["value"]

        diff_pg = p_val - g_val
        b_diff_pg = pl_boot[key] - gen_boot[key]
        se_pg = float(np.std(b_diff_pg, ddof=1))
        z_pg = abs(diff_pg) / se_pg if se_pg > 1e-12 else (float("inf") if abs(diff_pg) > 1e-9 else 0.0)
        passes_3se = bool(abs(diff_pg) >= 3.0 * se_pg and abs(diff_pg) > 1e-9)

        if passes_3se:
            closeness = float((c_val - g_val) / diff_pg)
            abs_err = float(abs(closeness - 1.0))
            safe_denom = np.where(np.abs(b_diff_pg) < 1e-9, np.sign(diff_pg) * 1e-9, b_diff_pg)
            b_close = (cl_boot[key] - gen_boot[key]) / safe_denom
            b_abs_err = np.abs(b_close - 1.0)
            close_ci = [round(float(np.percentile(b_close, 2.5)), 3), round(float(np.percentile(b_close, 97.5)), 3)]
            abs_err_ci = [round(float(np.percentile(b_abs_err, 2.5)), 3), round(float(np.percentile(b_abs_err, 97.5)), 3)]
            trait_status = "OVERSHOOT" if closeness > 1.5 else ("UNDERSHOOT" if closeness < 0.5 else "MATCH")
            gated_all_point.append(closeness)
            gated_all_boot.append(b_close)
            if key in post_keys:
                gated_post_point.append(closeness)
                gated_post_boot.append(b_close)
        else:
            closeness = None
            abs_err = None
            close_ci = None
            abs_err_ci = None
            trait_status = "UNGATED"

        high_signal[key] = {
            "label": label,
            "group": "opening" if key in opening_keys else "post_opening",
            "player": pl_beh[key],
            "opponents": op_beh[key] if key in op_beh else None,
            "generic_maia": gen_beh[key],
            "clone": cl_beh[key],
            "player_minus_generic": round(diff_pg, 3),
            "player_minus_generic_se": round(se_pg, 4),
            "z_score": round(z_pg, 2) if np.isfinite(z_pg) else None,
            "passes_3se_gate": passes_3se,
            "closeness": round(closeness, 3) if closeness is not None else None,
            "closeness_ci95": close_ci,
            "abs_err_from_1": round(abs_err, 3) if abs_err is not None else None,
            "abs_err_from_1_ci95": abs_err_ci,
            "status": trait_status,
        }

    def _median_gate(pts: list[float], boots: list[np.ndarray]) -> dict:
        if not pts:
            return {"n_traits": 0, "median": None, "ci95": None, "median_abs_err_from_1": None, "median_abs_err_from_1_ci95": None, "min_trait": None, "max_trait": None, "n_overshoot_gt_1_5": 0, "status": "EMPTY"}
        med_pt = float(np.median(pts))
        abs_errs = [abs(p - 1.0) for p in pts]
        med_abs_err = float(np.median(abs_errs))
        stacked = np.vstack(boots)
        b_med = np.median(stacked, axis=0)
        b_med_abs_err = np.median(np.abs(stacked - 1.0), axis=0)
        n_over = sum(1 for p in pts if p > 1.5)
        if med_pt > 1.5 or n_over > 0:
            gate_status = "OVERSHOOT"
        elif med_pt < 0.5 or min(pts) < 0.25:
            gate_status = "BELOW_TARGET"
        else:
            gate_status = "IN_BAND"
        return {
            "n_traits": len(pts),
            "median": round(med_pt, 3),
            "ci95": [round(float(np.percentile(b_med, 2.5)), 3), round(float(np.percentile(b_med, 97.5)), 3)],
            "median_abs_err_from_1": round(med_abs_err, 3),
            "median_abs_err_from_1_ci95": [round(float(np.percentile(b_med_abs_err, 2.5)), 3), round(float(np.percentile(b_med_abs_err, 97.5)), 3)],
            "min_trait": round(float(min(pts)), 3),
            "max_trait": round(float(max(pts)), 3),
            "n_overshoot_gt_1_5": n_over,
            "passes_median_ge_0_5": bool(med_pt >= 0.5),
            "passes_min_ge_0_25": bool(min(pts) >= 0.25),
            "status": gate_status,
        }

    return {
        "mode": mode,
        "counts": {
            "player": len(player_records),
            "generic_maia": len(generic_records),
            "clone": len(clone_records),
        },
        "high_signal_traits": high_signal,
        "summary_gates": {
            "all_gated_traits": _median_gate(gated_all_point, gated_all_boot),
            "post_opening_gated_traits": _median_gate(gated_post_point, gated_post_boot),
        },
        "all_behavior": {
            "player": pl_beh,
            "opponents": op_beh,
            "generic_maia": gen_beh,
            "clone": cl_beh,
        },
        "outcomes": {
            "player": summarize_outcomes(player_records, n_boot=n_boot, seed=seed + 40),
            "generic_maia": summarize_outcomes(generic_records, n_boot=n_boot, seed=seed + 50),
            "clone": summarize_outcomes(clone_records, n_boot=n_boot, seed=seed + 60),
        },
    }


def compare_two_arms_paired(
    player_records: list[dict],
    generic_records: list[dict],
    arm_a_records: list[dict],
    arm_b_records: list[dict],
    *,
    mode: str = "move11",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired game-level bootstrap comparison (Arm A minus Arm B) resampling identical game indices together."""
    assert len(arm_a_records) == len(arm_b_records) and len(arm_a_records) > 0, "Paired arms must have identical non-zero game counts"
    n_arm = len(arm_a_records)
    rng = np.random.default_rng(seed)
    idx_arm = rng.integers(0, n_arm, size=(n_boot, n_arm))

    # Paired match score difference (A - B)
    sc_a = np.array([float(r["score"]) for r in arm_a_records], dtype=np.float64)
    sc_b = np.array([float(r["score"]) for r in arm_b_records], dtype=np.float64)
    diff_sc = 100.0 * (sc_a[idx_arm].mean(axis=1) - sc_b[idx_arm].mean(axis=1))

    # Paired behavior & closeness bootstrap
    pl_beh, pl_boot = summarize_behavior(player_records, who="me", n_boot=n_boot, seed=seed + 10)
    gen_beh, gen_boot = summarize_behavior(generic_records, who="me", n_boot=n_boot, seed=seed + 20)

    arr_a = _extract_side_arrays(arm_a_records, who="me")
    arr_b = _extract_side_arrays(arm_b_records, who="me")
    pt_a = _compute_metrics_from_arrays(arr_a, idx=None)
    pt_b = _compute_metrics_from_arrays(arr_b, idx=None)
    bt_a = _compute_metrics_from_arrays(arr_a, idx=idx_arm)
    bt_b = _compute_metrics_from_arrays(arr_b, idx=idx_arm)

    candidates = (
        OPENING_HIGH_SIGNAL_TRAITS + POST_OPENING_HIGH_SIGNAL_TRAITS
        if mode == "startpos"
        else list(POST_OPENING_HIGH_SIGNAL_TRAITS)
    )
    traits_out: dict[str, dict] = {}
    b_err_a_list, b_err_b_list = [], []
    pt_err_a_list, pt_err_b_list = [], []

    for key, label in candidates:
        p_val = pl_beh[key]["value"]
        g_val = gen_beh[key]["value"]
        diff_pg = p_val - g_val
        b_diff_pg = pl_boot[key] - gen_boot[key]
        se_pg = float(np.std(b_diff_pg, ddof=1))
        if not (abs(diff_pg) >= 3.0 * se_pg and abs(diff_pg) > 1e-9):
            continue
        safe_denom = np.where(np.abs(b_diff_pg) < 1e-9, np.sign(diff_pg) * 1e-9, b_diff_pg)
        ca = float((float(pt_a[key]) - g_val) / diff_pg)
        cb = float((float(pt_b[key]) - g_val) / diff_pg)
        bca = (np.asarray(bt_a[key], dtype=np.float64) - gen_boot[key]) / safe_denom
        bcb = (np.asarray(bt_b[key], dtype=np.float64) - gen_boot[key]) / safe_denom
        ea = abs(ca - 1.0)
        eb = abs(cb - 1.0)
        bea = np.abs(bca - 1.0)
        beb = np.abs(bcb - 1.0)
        pt_err_a_list.append(ea)
        pt_err_b_list.append(eb)
        b_err_a_list.append(bea)
        b_err_b_list.append(beb)
        d_raw = np.asarray(bt_a[key], dtype=np.float64) - np.asarray(bt_b[key], dtype=np.float64)
        d_close = bca - bcb
        d_err = bea - beb
        traits_out[key] = {
            "label": label,
            "arm_a_val": round(float(pt_a[key]), 3),
            "arm_b_val": round(float(pt_b[key]), 3),
            "diff_val": round(float(pt_a[key]) - float(pt_b[key]), 3),
            "diff_val_ci95": [round(float(np.percentile(d_raw, 2.5)), 3), round(float(np.percentile(d_raw, 97.5)), 3)],
            "arm_a_closeness": round(ca, 3),
            "arm_b_closeness": round(cb, 3),
            "diff_closeness": round(ca - cb, 3),
            "diff_closeness_ci95": [round(float(np.percentile(d_close, 2.5)), 3), round(float(np.percentile(d_close, 97.5)), 3)],
            "arm_a_abs_err": round(ea, 3),
            "arm_b_abs_err": round(eb, 3),
            "diff_abs_err": round(ea - eb, 3),
            "diff_abs_err_ci95": [round(float(np.percentile(d_err, 2.5)), 3), round(float(np.percentile(d_err, 97.5)), 3)],
        }

    med_err_diff = None
    med_err_diff_ci = None
    if pt_err_a_list:
        med_a = float(np.median(pt_err_a_list))
        med_b = float(np.median(pt_err_b_list))
        bm_diff = np.median(np.vstack(b_err_a_list), axis=0) - np.median(np.vstack(b_err_b_list), axis=0)
        med_err_diff = round(med_a - med_b, 3)
        med_err_diff_ci = [round(float(np.percentile(bm_diff, 2.5)), 3), round(float(np.percentile(bm_diff, 97.5)), 3)]

    return {
        "mode": mode,
        "n_paired_games": n_arm,
        "match_score": {
            "arm_a_pct": round(float(100.0 * sc_a.mean()), 2),
            "arm_b_pct": round(float(100.0 * sc_b.mean()), 2),
            "diff_pct": round(float(100.0 * (sc_a.mean() - sc_b.mean())), 2),
            "diff_ci95": [round(float(np.percentile(diff_sc, 2.5)), 2), round(float(np.percentile(diff_sc, 97.5)), 2)],
        },
        "median_abs_err_from_1_diff": med_err_diff,
        "median_abs_err_from_1_diff_ci95": med_err_diff_ci,
        "gated_traits": traits_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute style fingerprint reference tables and clone comparisons.")
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--player", type=str, default=os.environ.get("CHESS_PLAYER", ""))
    parser.add_argument("--last-n", type=int, default=3000)
    parser.add_argument("--white-move2", type=str, default="Nc3")
    parser.add_argument("--black-move1", type=str, default=None, help="Optional Black move-1 filter (e.g. 'g6') for repertoire-matched reference check.")
    parser.add_argument("--generic-jsonl", type=Path, default=None, help="Generic control rollout JSONL")
    parser.add_argument("--clone-jsonl", type=Path, default=None, help="Clone rollout JSONL")
    parser.add_argument("--compare-arm-b-jsonl", type=Path, default=None, help="Second arm rollout JSONL for paired bootstrap comparison (clone minus arm B).")
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--mode", choices=["reference", "startpos", "move11"], default="reference")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "reference":
        all_recs = parse_pgn_file(args.pgn, args.player)
        last3k_recs = filter_last_n_games(
            all_recs, last_n=args.last_n, white_move2=args.white_move2 or None, black_move1=args.black_move1 or None
        )
        report = {
            "all_games": build_reference_report(all_recs, n_boot=args.n_boot, seed=args.seed),
            "last_3k_filtered": build_reference_report(last3k_recs, n_boot=args.n_boot, seed=args.seed + 1000),
            "filter": {"last_n": args.last_n, "white_move2": args.white_move2, "black_move1": args.black_move1},
        }
    elif args.mode == "startpos":
        assert args.generic_jsonl and args.clone_jsonl, "--generic-jsonl and --clone-jsonl required"
        all_recs = parse_pgn_file(args.pgn, args.player)
        last3k_recs = filter_last_n_games(
            all_recs, last_n=args.last_n, white_move2=args.white_move2 or None, black_move1=args.black_move1 or None
        )
        gen_recs = parse_rollout_jsonl(args.generic_jsonl, move11_only=False)
        cl_recs = parse_rollout_jsonl(args.clone_jsonl, move11_only=False)
        report = compare_style_fingerprint(
            last3k_recs,
            gen_recs,
            cl_recs,
            mode="startpos",
            n_boot=args.n_boot,
            seed=args.seed,
        )
        if args.compare_arm_b_jsonl is not None:
            b_recs = parse_rollout_jsonl(args.compare_arm_b_jsonl, move11_only=False)
            report["paired_vs_arm_b"] = compare_two_arms_paired(
                last3k_recs, gen_recs, cl_recs, b_recs, mode="startpos", n_boot=args.n_boot, seed=args.seed
            )
    else:  # move11
        assert args.generic_jsonl and args.clone_jsonl, "--generic-jsonl and --clone-jsonl required"
        pl_m11 = parse_test_move11_continuations(args.pgn, args.test_jsonl, args.player)
        gen_recs = parse_rollout_jsonl(args.generic_jsonl, move11_only=True)
        cl_recs = parse_rollout_jsonl(args.clone_jsonl, move11_only=True)
        report = compare_style_fingerprint(
            pl_m11,
            gen_recs,
            cl_recs,
            mode="move11",
            n_boot=args.n_boot,
            seed=args.seed,
        )
        if args.compare_arm_b_jsonl is not None:
            b_recs = parse_rollout_jsonl(args.compare_arm_b_jsonl, move11_only=True)
            report["paired_vs_arm_b"] = compare_two_arms_paired(
                pl_m11, gen_recs, cl_recs, b_recs, mode="move11", n_boot=args.n_boot, seed=args.seed
            )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote style fingerprint ({args.mode}) -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
