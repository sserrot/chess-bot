#!/usr/bin/env python3
"""Phase 2: Parallel multiprocess PGN + PubAPI JSON extractor -> games.parquet & moves.parquet."""

from __future__ import annotations

import argparse
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import chess
import chess.pgn
import pandas as pd

from pipeline.clocks import compute_think_time, format_time_control, parse_time_control
from analytics.parsers.openings import parse_opening_slug
from analytics.parsers.termination import resolve_outcome_and_termination

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}
PIECE_SYM = {
    chess.PAWN: "P",
    chess.KNIGHT: "N",
    chess.BISHOP: "B",
    chess.ROOK: "R",
    chess.QUEEN: "Q",
    chess.KING: "K",
}

_WORKER_PLAYER = "your_username"
_WORKER_TZ = ZoneInfo("America/New_York")
_WORKER_META: dict[str, dict] = {}


def _init_worker(player_lower: str, tz_name: str, meta_by_url: dict[str, dict]) -> None:
    global _WORKER_PLAYER, _WORKER_TZ, _WORKER_META
    _WORKER_PLAYER = player_lower
    _WORKER_TZ = ZoneInfo(tz_name)
    _WORKER_META = meta_by_url


def _median(xs: list[float]) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 == 1 else float((s[mid - 1] + s[mid]) / 2.0)


def _parse_pgn_end_ts(headers: chess.pgn.Headers) -> int:
    d = headers.get("EndDate") or headers.get("UTCDate") or headers.get("Date") or "2020.01.01"
    t = headers.get("EndTime") or headers.get("UTCTime") or headers.get("StartTime") or "00:00:00"
    try:
        return int(datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp())
    except ValueError:
        return 0


def _material_diff(board: chess.Board, player_color: chess.Color) -> int:
    score = 0
    for piece in board.piece_map().values():
        v = PIECE_VALUES[piece.piece_type]
        score += v if piece.color == player_color else -v
    return score


def _process_chunk(raw_pgns: list[str]) -> tuple[list[dict], list[dict], int, int]:
    games_out: list[dict] = []
    moves_out: list[dict] = []
    total_clks = 0
    invalid_clks = 0

    for raw in raw_pgns:
        game = chess.pgn.read_game(io.StringIO(raw))
        if game is None:
            continue

        h = game.headers
        white = h.get("White", "")
        black = h.get("Black", "")
        if white.lower() == _WORKER_PLAYER:
            p_color = chess.WHITE
            self_elo = int(h.get("WhiteElo", 0) or 0)
            oppo_elo = int(h.get("BlackElo", 0) or 0)
            oppo_name = black
        elif black.lower() == _WORKER_PLAYER:
            p_color = chess.BLACK
            self_elo = int(h.get("BlackElo", 0) or 0)
            oppo_elo = int(h.get("WhiteElo", 0) or 0)
            oppo_name = white
        else:
            continue

        link = h.get("Link", "")
        meta = _WORKER_META.get(link) or {}
        game_id = str(meta.get("uuid") or link or f"{_parse_pgn_end_ts(h)}_{white}_{black}")
        end_ts_utc = int(meta.get("end_time") or _parse_pgn_end_ts(h))
        dt_local = datetime.fromtimestamp(end_ts_utc, tz=timezone.utc).astimezone(_WORKER_TZ)

        tc_raw = h.get("TimeControl", meta.get("time_control", "180"))
        base_sec, inc_sec = parse_time_control(tc_raw)
        tc_label = format_time_control(base_sec, inc_sec)
        rated = bool(meta.get("rated", True))

        pub_w_res = (meta.get("white") or {}).get("result")
        pub_b_res = (meta.get("black") or {}).get("result")
        outcome, termination = resolve_outcome_and_termination(
            h.get("Result", "*"),
            p_color == chess.WHITE,
            h.get("Termination", ""),
            pub_w_res,
            pub_b_res,
        )

        acc = meta.get("accuracies") or {}
        self_acc = acc.get("white" if p_color == chess.WHITE else "black")
        oppo_acc = acc.get("black" if p_color == chess.WHITE else "white")

        eco = h.get("ECO", "")
        eco_url = h.get("ECOUrl", meta.get("eco", ""))
        opening_family, opening_variation = parse_opening_slug(eco, eco_url)

        board = game.board()
        clks = {chess.WHITE: base_sec, chess.BLACK: base_sec}
        self_clks: list[float] = []
        oppo_clks: list[float] = []
        thinks_open: list[float] = []
        thinks_mid: list[float] = []
        thinks_end: list[float] = []
        max_think_sec = 0.0
        max_think_ply = -1
        premove_count = 0
        player_moves = 0
        valid_player_clks = 0
        clk_diff_ply30 = None
        clk_diff_ply50 = None
        self_castle = "none"
        castle_ply = None
        queens_traded_ply = None
        last_move = None

        node = game
        ply = 0
        while node.variations:
            next_node = node.variation(0)
            move = next_node.move
            turn = board.turn
            curr_clk = next_node.clock()
            think_sec, is_pm, is_valid = compute_think_time(clks[turn], curr_clk, base_sec, inc_sec)
            total_clks += 1
            if not is_valid:
                invalid_clks += 1

            if turn == p_color:
                player_moves += 1
                if board.is_kingside_castling(move):
                    self_castle = "K"
                    castle_ply = ply
                elif board.is_queenside_castling(move):
                    self_castle = "Q"
                    castle_ply = ply

                if is_valid and think_sec is not None and curr_clk is not None:
                    valid_player_clks += 1
                    self_clks.append(curr_clk)
                    if ply < 20:
                        phase = "open"
                        thinks_open.append(think_sec)
                    elif ply < 50:
                        phase = "mid"
                        thinks_mid.append(think_sec)
                    else:
                        phase = "end"
                        thinks_end.append(think_sec)

                    if think_sec > max_think_sec:
                        max_think_sec = think_sec
                        max_think_ply = ply
                    if is_pm:
                        premove_count += 1

                    moves_out.append(
                        {
                            "game_id": game_id,
                            "ply": ply,
                            "phase": phase,
                            "think_time_sec": think_sec,
                            "is_premove": is_pm,
                            "self_clk_sec": curr_clk,
                        }
                    )
                if curr_clk is not None and (ply == 28 or ply == 29):
                    clk_diff_ply30 = round(curr_clk - clks[not turn], 2)
                if curr_clk is not None and (ply == 48 or ply == 49):
                    clk_diff_ply50 = round(curr_clk - clks[not turn], 2)
            else:
                if curr_clk is not None:
                    oppo_clks.append(curr_clk)

            if curr_clk is not None:
                clks[turn] = curr_clk

            board.push(move)
            if queens_traded_ply is None and ply >= 2:
                if not board.pieces(chess.QUEEN, chess.WHITE) and not board.pieces(chess.QUEEN, chess.BLACK):
                    queens_traded_ply = ply

            last_move = move
            node = next_node
            ply += 1

        mating_piece = None
        is_back_rank_mate = False
        if termination == "checkmate" and board.is_checkmate() and last_move is not None:
            mp = board.piece_at(last_move.to_square)
            if mp is not None:
                mating_piece = PIECE_SYM[mp.piece_type]
            mated_king_sq = board.king(board.turn)
            if mated_king_sq is not None:
                k_rank = chess.square_rank(mated_king_sq)
                if (board.turn == chess.WHITE and k_rank == 0) or (board.turn == chess.BLACK and k_rank == 7):
                    if mp is not None and mp.piece_type in (chess.QUEEN, chess.ROOK):
                        is_back_rank_mate = True

        has_clocks = valid_player_clks > 0
        min_self_clk = min(self_clks) if self_clks else None
        final_self_clk = self_clks[-1] if self_clks else None
        final_oppo_clk = oppo_clks[-1] if oppo_clks else None

        games_out.append(
            {
                "game_id": game_id,
                "url": link,
                "end_ts_utc": end_ts_utc,
                "local_dt": dt_local.strftime("%Y-%m-%d %H:%M:%S"),
                "local_date": dt_local.strftime("%Y-%m-%d"),
                "local_dow": dt_local.weekday(),  # 0=Mon .. 6=Sun
                "local_hour": dt_local.hour,
                "time_control_str": tc_label,
                "base_sec": float(base_sec),
                "inc_sec": float(inc_sec),
                "rated": rated,
                "player_color": "w" if p_color == chess.WHITE else "b",
                "opponent": oppo_name,
                "self_elo": self_elo,
                "oppo_elo": oppo_elo,
                "elo_diff": self_elo - oppo_elo,
                "self_accuracy": float(self_acc) if self_acc is not None else None,
                "oppo_accuracy": float(oppo_acc) if oppo_acc is not None else None,
                "outcome": outcome,
                "termination": termination,
                "plies": ply,
                "final_material_diff": _material_diff(board, p_color),
                "mating_piece": mating_piece,
                "is_back_rank_mate": is_back_rank_mate,
                "has_clocks": has_clocks,
                "final_self_clk_sec": final_self_clk,
                "final_oppo_clk_sec": final_oppo_clk,
                "min_self_clk_sec": min_self_clk,
                "entered_under_30s": bool(min_self_clk is not None and min_self_clk < 30.0),
                "entered_under_10s": bool(min_self_clk is not None and min_self_clk < 10.0),
                "clk_diff_ply30": clk_diff_ply30,
                "clk_diff_ply50": clk_diff_ply50,
                "median_think_open": _median(thinks_open),
                "median_think_mid": _median(thinks_mid),
                "median_think_end": _median(thinks_end),
                "max_think_sec": round(max_think_sec, 2),
                "max_think_ply": max_think_ply,
                "premove_count": premove_count,
                "premove_rate": round(premove_count / max(1, valid_player_clks), 4) if has_clocks else 0.0,
                "eco": eco,
                "opening_family": opening_family,
                "opening_variation": opening_variation,
                "self_castle": self_castle,
                "castle_ply": castle_ply,
                "queens_traded_ply": queens_traded_ply,
            }
        )

    return games_out, moves_out, total_clks, invalid_clks


def split_raw_pgns(pgn_path: Path) -> list[str]:
    text = pgn_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    parts = text.split("\n\n[Event ")
    out = [parts[0]]
    for p in parts[1:]:
        out.append("[Event " + p)
    return out


def assign_sessions_and_streaks(df: pd.DataFrame, gap_seconds: int = 1200) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["game_id"]).sort_values(["end_ts_utc", "game_id"]).reset_index(drop=True)
    session_ids: list[int] = []
    game_nums: list[int] = []
    prev_streaks: list[int] = []

    sess_id = 1
    game_in_sess = 0
    prev_ts: int | None = None
    streak = 0

    for row in df.itertuples(index=False):
        ts = int(row.end_ts_utc)
        if prev_ts is not None and (ts - prev_ts) > gap_seconds:
            sess_id += 1
            game_in_sess = 1
        else:
            game_in_sess += 1
        prev_ts = ts

        session_ids.append(sess_id)
        game_nums.append(game_in_sess)
        prev_streaks.append(streak)

        if row.outcome == "win":
            streak = streak + 1 if streak > 0 else 1
        elif row.outcome == "loss":
            streak = streak - 1 if streak < 0 else -1
        else:
            streak = 0

    df["session_id"] = session_ids
    df["game_num_in_session"] = game_nums
    df["prev_streak"] = prev_streaks
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel extraction of Chess.com blitz analytics Parquet tables.")
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--meta", type=Path, default=Path("data/raw_blitz_meta.jsonl"))
    parser.add_argument("--player", type=str, default="your_username")
    parser.add_argument("--tz", type=str, default="America/New_York")
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--chunk-size", type=int, default=250)
    args = parser.parse_args()

    t0 = time.perf_counter()
    meta_by_url: dict[str, dict] = {}
    if args.meta and args.meta.exists():
        with args.meta.open("r", encoding="utf-8") as f:
            for line in f:
                m = json.loads(line)
                if m.get("url"):
                    meta_by_url[m["url"]] = m
        print(f"Loaded {len(meta_by_url):,} PubAPI metadata records from {args.meta}")

    raw_pgns = split_raw_pgns(args.pgn)
    chunks = [raw_pgns[i : i + args.chunk_size] for i in range(0, len(raw_pgns), args.chunk_size)]
    workers = max(1, min(os.cpu_count() or 4, len(chunks)))
    print(f"Extracting {len(raw_pgns):,} games across {len(chunks)} chunks ({workers} workers)...")

    all_games: list[dict] = []
    all_moves: list[dict] = []
    tot_clks = 0
    bad_clks = 0

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(args.player.lower(), args.tz, meta_by_url),
    ) as pool:
        for g_rows, m_rows, tc, bc in pool.map(_process_chunk, chunks):
            all_games.extend(g_rows)
            all_moves.extend(m_rows)
            tot_clks += tc
            bad_clks += bc

    df_games = assign_sessions_and_streaks(pd.DataFrame(all_games))
    valid_ids = set(df_games["game_id"])
    df_moves = pd.DataFrame([m for m in all_moves if m["game_id"] in valid_ids])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    games_path = args.out_dir / "games.parquet"
    moves_path = args.out_dir / "moves.parquet"
    df_games.to_parquet(games_path, index=False)
    df_moves.to_parquet(moves_path, index=False)

    elapsed = time.perf_counter() - t0
    other_pct = 100.0 * float((df_games["termination"] == "other").sum()) / max(1, len(df_games))
    bad_clk_pct = 100.0 * bad_clks / max(1, tot_clks)

    print(
        f"Done in {elapsed:.1f}s -> {games_path} ({len(df_games):,} games), "
        f"{moves_path} ({len(df_moves):,} moves)"
    )
    print(
        f"Validation gates: unknown_termination={other_pct:.3f}% (<0.5%), "
        f"malformed_clocks={bad_clk_pct:.3f}% (<1.0%), sessions={df_games['session_id'].nunique():,}"
    )


if __name__ == "__main__":
    main()
