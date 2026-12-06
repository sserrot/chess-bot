#!/usr/bin/env python3
"""Phase 2: Parse PGN archive into chronological train.jsonl / val.jsonl with clock & history metadata."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn

from pipeline.clocks import compute_think_time, parse_time_control

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def parse_game_datetime(headers: chess.pgn.Headers) -> datetime:
    d = headers.get("UTCDate") or headers.get("Date") or "2020.01.01"
    t = headers.get("UTCTime") or headers.get("StartTime") or "00:00:00"
    try:
        return datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError:
        return datetime(2020, 1, 1, tzinfo=timezone.utc)


def total_board_material(board: chess.Board) -> int:
    return sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values())


def parse_int_header(val: str | None, default: int = 1500) -> int:
    try:
        return int(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def extract_game_records(
    game: chess.pgn.Game,
    player_name: str,
    game_idx: int,
    *,
    side: str = "player",
) -> tuple[dict | None, int]:
    """Extract move records and clock diagnostics for a single game (player or opponent side)."""
    white = game.headers.get("White", "")
    black = game.headers.get("Black", "")
    target = player_name.lower()

    if white.lower() == target:
        player_color = chess.WHITE
        p_elo = parse_int_header(game.headers.get("WhiteElo"))
        o_elo = parse_int_header(game.headers.get("BlackElo"))
    elif black.lower() == target:
        player_color = chess.BLACK
        p_elo = parse_int_header(game.headers.get("BlackElo"))
        o_elo = parse_int_header(game.headers.get("WhiteElo"))
    else:
        return None, 0

    if side == "opponent":
        subject_color = not player_color
        self_elo, oppo_elo = o_elo, p_elo
    else:
        subject_color = player_color
        self_elo, oppo_elo = p_elo, o_elo

    tc_raw = game.headers.get("TimeControl", "180").strip()
    base_sec, inc_sec = parse_time_control(tc_raw)
    dt = parse_game_datetime(game.headers)
    result = game.headers.get("Result", "*")

    board = game.board()
    fen_history: deque[str] = deque([board.fen()], maxlen=8)
    clks = {chess.WHITE: base_sec, chess.BLACK: base_sec}
    prev_thinks = {chess.WHITE: 0.0, chess.BLACK: 0.0}
    last_to_sq: chess.Square | None = None

    rows: list[dict] = []
    invalid_clks = 0
    white_move2_san: str | None = None

    node = game
    ply = 0
    while node.variations:
        next_node = node.variation(0)
        move = next_node.move
        turn = board.turn
        if ply == 2 and turn == chess.WHITE:
            white_move2_san = board.san(move).rstrip("+#")
        curr_clk = next_node.clock()
        think_sec, is_premove, is_valid = compute_think_time(
            clks[turn], curr_clk, base_sec, inc_sec
        )
        if not is_valid:
            invalid_clks += 1

        if turn == subject_color:
            is_capture = board.is_capture(move)
            is_recapture = bool(is_capture and last_to_sq is not None and move.to_square == last_to_sq)
            gives_check = board.gives_check(move)
            is_promotion = move.promotion is not None
            rows.append(
                {
                    "game_idx": game_idx,
                    "date": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "ply": ply,
                    "color": "white" if subject_color == chess.WHITE else "black",
                    "move_uci": move.uci(),
                    "fen": board.fen(),
                    "history_fens": list(fen_history),
                    "self_elo": self_elo,
                    "oppo_elo": oppo_elo,
                    "result": result,
                    "time_control": tc_raw,
                    "base_sec": base_sec,
                    "inc_sec": inc_sec,
                    "self_clk_sec": round(clks[turn], 2),
                    "oppo_clk_sec": round(clks[not turn], 2),
                    "self_prev_think_sec": prev_thinks[turn],
                    "oppo_prev_think_sec": prev_thinks[not turn],
                    "think_time_sec": think_sec,
                    "is_premove": is_premove,
                    "is_clock_valid": is_valid,
                    "in_check": board.is_check(),
                    "is_capture": is_capture,
                    "is_recapture": is_recapture,
                    "gives_check": gives_check,
                    "is_promotion": is_promotion,
                    "total_material": total_board_material(board),
                    "num_legal_moves": board.legal_moves.count(),
                }
            )

        if curr_clk is not None:
            clks[turn] = curr_clk
        if is_valid and think_sec is not None:
            prev_thinks[turn] = think_sec

        board.push(move)
        fen_history.append(board.fen())
        last_to_sq = move.to_square
        node = next_node
        ply += 1

    if not rows:
        return None, invalid_clks

    return {
        "dt": dt,
        "self_elo": self_elo,
        "time_control": tc_raw,
        "player_color": "white" if player_color == chess.WHITE else "black",
        "white_move2_san": white_move2_san,
        "rows": rows,
    }, invalid_clks


def filter_games_white_move2(
    games: list[dict],
    white_move2: str | None,
) -> tuple[list[dict], dict[str, int]]:
    """Drop player moves 1-10 (ply < 20) in White games where 2nd move != white_move2."""
    target = (white_move2 or "").strip().rstrip("+#")
    if not target or target.lower() == "off":
        return games, {"games_trimmed": 0, "games_removed": 0, "moves_removed": 0}

    filtered: list[dict] = []
    games_trimmed = 0
    games_removed = 0
    moves_removed = 0

    for g in games:
        if g["player_color"] == "white" and g.get("white_move2_san") != target:
            orig_len = len(g["rows"])
            kept_rows = [r for r in g["rows"] if r["ply"] >= 20]
            dropped = orig_len - len(kept_rows)
            if dropped > 0:
                games_trimmed += 1
                moves_removed += dropped
            if not kept_rows:
                games_removed += 1
                continue
            filtered.append({**g, "rows": kept_rows})
        else:
            filtered.append(g)

    return filtered, {
        "games_trimmed": games_trimmed,
        "games_removed": games_removed,
        "moves_removed": moves_removed,
    }


def prepare_dataset(
    pgn_path: Path,
    player_name: str,
    out_dir: Path,
    val_games: int = 750,
    test_games: int = 750,
    recency_floor: float = 0.25,
    half_life_days: float = 365.0,
    white_move2: str = "off",
    drop_newest_games: int = 0,
    side: str = "player",
) -> dict:
    """Parse PGNs, sort chronologically, compute recency weights, and write train/val/test JSONL."""
    games: list[dict] = []
    total_invalid_clks = 0
    total_plies_checked = 0

    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        idx = 0
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            parsed, bad_clks = extract_game_records(g, player_name, idx, side=side)
            total_invalid_clks += bad_clks
            if parsed is not None:
                total_plies_checked += len(parsed["rows"]) * 2
                games.append(parsed)
                idx += 1

    games.sort(key=lambda x: x["dt"])
    if drop_newest_games > 0:
        assert len(games) > drop_newest_games, f"Cannot drop {drop_newest_games} from {len(games)} games"
        games = games[:-drop_newest_games]
    holdout = val_games + test_games
    assert len(games) > holdout, f"Need > {holdout} games, got {len(games)}"

    train_games = games[:-holdout]
    val_slice = games[-holdout : -test_games] if test_games > 0 else games[-holdout:]
    test_slice = games[-test_games:] if test_games > 0 else []
    latest_train_dt = train_games[-1]["dt"]

    for g in train_games:
        age_days = max(0.0, (latest_train_dt - g["dt"]).total_seconds() / 86400.0)
        w = max(recency_floor, float(0.5 ** (age_days / half_life_days)))
        for row in g["rows"]:
            row["recency_weight"] = round(w, 6)

    for g in val_slice + test_slice:
        for row in g["rows"]:
            row["recency_weight"] = 1.0

    train_games, train_wm2_stats = filter_games_white_move2(train_games, white_move2)
    val_slice, val_wm2_stats = filter_games_white_move2(val_slice, white_move2)

    if white_move2 and white_move2.lower() != "off":
        print(
            f"[white-move2={white_move2}] train: trimmed {train_wm2_stats['games_trimmed']} games, "
            f"removed {train_wm2_stats['games_removed']} games & {train_wm2_stats['moves_removed']} moves | "
            f"val: trimmed {val_wm2_stats['games_trimmed']} games, "
            f"removed {val_wm2_stats['games_removed']} games & {val_wm2_stats['moves_removed']} moves",
            flush=True,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_path = out_dir / "test.jsonl"

    train_rows = [r for g in train_games for r in g["rows"]]
    val_rows = [r for g in val_slice for r in g["rows"]]
    test_rows = [r for g in test_slice for r in g["rows"]]

    with train_path.open("w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(r) + "\n")

    with val_path.open("w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(r) + "\n")

    with test_path.open("w", encoding="utf-8") as f:
        for r in test_rows:
            f.write(json.dumps(r) + "\n")

    all_rows = train_rows + val_rows + test_rows
    valid_thinks = [r["think_time_sec"] for r in all_rows if r["is_clock_valid"] and r["think_time_sec"] is not None]
    opening_thinks = sorted(r["think_time_sec"] for r in all_rows if r["is_clock_valid"] and r["ply"] < 20)
    middle_thinks = sorted(r["think_time_sec"] for r in all_rows if r["is_clock_valid"] and 20 <= r["ply"] < 60)
    endgame_thinks = sorted(r["think_time_sec"] for r in all_rows if r["is_clock_valid"] and r["ply"] >= 60)
    premoves = sum(1 for r in all_rows if r["is_premove"])
    tc_counts = Counter(g["time_control"] for g in games)
    elos = sorted(g["self_elo"] for g in games)

    def med(xs: list[float]) -> float:
        return round(xs[len(xs) // 2], 2) if xs else 0.0

    summary = {
        "games_total": len(games),
        "drop_newest_games": drop_newest_games,
        "train_games": len(train_games),
        "val_games": len(val_slice),
        "test_games": len(test_slice),
        "train_moves": len(train_rows),
        "val_moves": len(val_rows),
        "test_moves": len(test_rows),
        "half_life_days": half_life_days,
        "white_move2": white_move2,
        "white_move2_games_trimmed": train_wm2_stats["games_trimmed"] + val_wm2_stats["games_trimmed"],
        "white_move2_games_removed": train_wm2_stats["games_removed"] + val_wm2_stats["games_removed"],
        "white_move2_moves_removed": train_wm2_stats["moves_removed"] + val_wm2_stats["moves_removed"],
        "white_move2_train": train_wm2_stats,
        "white_move2_val": val_wm2_stats,
        "max_train_date": train_games[-1]["dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_val_date": val_slice[0]["dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "max_val_date": val_slice[-1]["dt"].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "min_test_date": test_slice[0]["dt"].strftime("%Y-%m-%dT%H:%M:%SZ") if test_slice else None,
        "clock_valid_pct": round(100.0 * len(valid_thinks) / max(1, len(all_rows)), 3),
        "malformed_clock_pct": round(100.0 * total_invalid_clks / max(1, total_plies_checked), 3),
        "premove_rate_pct": round(100.0 * premoves / max(1, len(valid_thinks)), 2),
        "median_think_opening_sec": med(opening_thinks),
        "median_think_middlegame_sec": med(middle_thinks),
        "median_think_endgame_sec": med(endgame_thinks),
        "top_time_controls": tc_counts.most_common(5),
        "elo_p10_p50_p90": [elos[len(elos) // 10], elos[len(elos) // 2], elos[(9 * len(elos)) // 10]],
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare chronological Maia-3 policy + timing JSONL datasets.")
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--player", type=str, default=os.environ.get("CHESS_PLAYER", "your_username"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--val-games", type=int, default=750)
    parser.add_argument("--test-games", type=int, default=750)
    parser.add_argument("--half-life-days", type=float, default=365.0)
    parser.add_argument("--white-move2", type=str, default="off", help="If set (e.g. 'Nc3'), drop moves 1-10 in train/val White games with a different 2nd move.")
    parser.add_argument("--drop-newest-games", type=int, default=0, help="Drop the newest N games before splitting (for rolling-window evaluation).")
    parser.add_argument("--side", choices=["player", "opponent"], default="player", help="Extract player moves (default) or pooled opponent moves (for opponent clock modeling).")
    args = parser.parse_args()
    prepare_dataset(
        args.pgn,
        args.player,
        args.out_dir,
        val_games=args.val_games,
        test_games=args.test_games,
        half_life_days=args.half_life_days,
        white_move2=args.white_move2,
        drop_newest_games=args.drop_newest_games,
        side=args.side,
    )


if __name__ == "__main__":
    main()
