#!/usr/bin/env python3
"""Phase 6 Behavioral Report: 'Does it play like me?' beyond move-match.

Evaluates on untouched test.jsonl + batched self-play 3+0 simulation:
1. Opening repertoire overlap (first 8 plies: bot self-play vs actual test games)
2. Blunder / mistake rate by game phase (WDL expected-score drop, player vs bot)
3. Think-time distribution by phase & low clock (p25 / median / p75 + premove %)
4. Resignation & flagging rates (bot self-play vs actual test games)
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import chess
import numpy as np
import pandas as pd
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.uci import sample_from_logits
from maia3.utils import get_all_possible_moves, mirror_move, seed_everything

from pipeline.common import DEFAULT_ELO_OFFSET, to_maia_elo
from pipeline.export_helpers import PIECE_VALUES, Maia3ExportEngine, TimingAssets
from pipeline.features import build_think_features, policy_signals_from_masked_logits


def _cosine_sim(c1: Counter[str], c2: Counter[str]) -> float:
    keys = set(c1) | set(c2)
    if not keys:
        return 0.0
    num = sum(c1[k] * c2[k] for k in keys)
    n1 = sum(v * v for v in c1.values()) ** 0.5
    n2 = sum(v * v for v in c2.values()) ** 0.5
    return float(num / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0


def _phase_for_ply(ply: int) -> str:
    if ply < 20:
        return "opening"
    if ply < 60:
        return "middlegame"
    return "endgame"


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0, "p25": 0.0, "median": 0.0, "p75": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
    }


@torch.no_grad()
def simulate_self_play_games(
    eng: Maia3ExportEngine,
    tctrl: TimingAssets,
    *,
    num_games: int = 200,
    self_elo: int = 1650,
    oppo_elo: int = 1650,
    temperature: float = 1.03,
    top_p: float = 0.95,
    max_plies: int = 180,
    seed: int = 42,
) -> dict:
    """Simulate batched 3+0 self-play games using the exact browser timing + resignation rules."""
    rng = np.random.default_rng(seed)
    res_cfg = tctrl.profile.get(
        "resignation",
        {
            "min_material_deficit": 5,
            "min_ply": 24,
            "wdl_win_prob_threshold": 0.03,
            "consecutive_moves": 3,
            "min_opponent_clock_ms": 10000,
        },
    )

    games = []
    for _ in range(num_games):
        b = chess.Board()
        games.append(
            {
                "board": b,
                "hist": deque([tokenize_board(b)], maxlen=eng.cfg.history),
                "last_to_sq": None,
                "clks_ms": [180000.0, 180000.0],  # [White, Black]
                "prev_thinks_ms": [0.0, 0.0],
                "think_hist_sec": [[], []],
                "low_wdl_streak": [0, 0],
                "uci_moves": [],
                "thinks_by_phase": defaultdict(list),
                "thinks_low10": [],
                "premoves": 0,
                "moves_total": 0,
                "termination": None,
                "resign_deficit": None,
            }
        )

    for ply in range(max_plies):
        active = [g for g in games if g["termination"] is None]
        if not active:
            break

        tok_list, mask_list, se_list, oe_list = [], [], [], []
        for g in active:
            b: chess.Board = g["board"]
            if b.is_game_over():
                if b.is_checkmate():
                    g["termination"] = "checkmate"
                else:
                    g["termination"] = "draw"
                continue
            turn_idx = 0 if b.turn == chess.WHITE else 1
            clk_ms = int(round(g["clks_ms"][turn_idx]))
            eff_elo, _ = tctrl.scale_for_time_trouble(self_elo, temperature, clk_ms, enabled=True)
            tok_list.append(get_historical_tokens(g["hist"], eng.cfg, 0.0, 0.0, 0.0, 0.0))
            mask_list.append(get_legal_moves_mask(b, eng.move_to_idx))
            se_list.append(to_maia_elo(eff_elo, eng.elo_offset))
            oe_list.append(to_maia_elo(oppo_elo, eng.elo_offset))

        active = [g for g in active if g["termination"] is None]
        if not active:
            break

        toks_t = torch.stack(tok_list, dim=0)
        masks_t = torch.stack(mask_list, dim=0)
        se_t = torch.tensor(se_list, dtype=torch.long)
        oe_t = torch.tensor(oe_list, dtype=torch.long)

        logits_move, logits_val, _ = eng.model(toks_t, se_t, oe_t)

        for i, g in enumerate(active):
            b = g["board"]
            turn_idx = 0 if b.turn == chess.WHITE else 1
            opp_idx = 1 - turn_idx
            clk_ms = g["clks_ms"][turn_idx]
            opp_clk_ms = g["clks_ms"][opp_idx]
            _, eff_temp = tctrl.scale_for_time_trouble(self_elo, temperature, int(round(clk_ms)), enabled=True)

            masked = logits_move[i].float().masked_fill(~masks_t[i], float("-inf"))
            ent, top1_p, gap, win_p = policy_signals_from_masked_logits(masked, logits_val[i])

            # Compute side material deficit (opp - self)
            self_mat = sum(PIECE_VALUES[p.piece_type] for p in b.piece_map().values() if p.color == b.turn)
            opp_mat = sum(PIECE_VALUES[p.piece_type] for p in b.piece_map().values() if p.color != b.turn)
            deficit = opp_mat - self_mat

            is_lost = (
                ply > int(res_cfg["min_ply"])
                and opp_clk_ms >= float(res_cfg["min_opponent_clock_ms"])
                and deficit >= int(res_cfg["min_material_deficit"])
                and win_p < float(res_cfg["wdl_win_prob_threshold"])
            )
            g["low_wdl_streak"][turn_idx] = g["low_wdl_streak"][turn_idx] + 1 if is_lost else 0
            if g["low_wdl_streak"][turn_idx] >= int(res_cfg["consecutive_moves"]):
                g["termination"] = "resignation"
                g["resign_deficit"] = deficit
                continue

            chosen_idx = sample_from_logits(masked, eff_temp, top_p)
            mv_uci = eng.idx_to_move[chosen_idx]
            if b.turn == chess.BLACK:
                mv_uci = mirror_move(mv_uci)
            mv = chess.Move.from_uci(mv_uci)
            if mv not in b.legal_moves:
                mv = next(iter(b.legal_moves))

            is_cap = b.is_capture(mv)
            is_recap = bool(is_cap and g["last_to_sq"] is not None and mv.to_square == g["last_to_sq"])
            gives_chk = b.gives_check(mv)
            is_promo = mv.promotion is not None
            total_mat = self_mat + opp_mat

            feat = build_think_features(
                policy_entropy=ent,
                top1_prob=top1_p,
                prob_gap=gap,
                wdl_win_prob=win_p,
                num_legal_moves=b.legal_moves.count(),
                ply=ply,
                in_check=b.is_check(),
                is_capture=is_cap,
                is_recapture=is_recap,
                gives_check=gives_chk,
                is_promotion=is_promo,
                total_material=total_mat,
                self_clk_sec=clk_ms / 1000.0,
                oppo_clk_sec=opp_clk_ms / 1000.0,
                base_sec=180.0,
                inc_sec=0.0,
                self_prev_think_sec=g["prev_thinks_ms"][turn_idx] / 1000.0,
                oppo_prev_think_sec=g["prev_thinks_ms"][opp_idx] / 1000.0,
                self_think_history=g["think_hist_sec"][turn_idx],
            )

            think_ms, is_pm = tctrl.sample_think_ms(feat, ply, clk_ms, rng, allow_flagging=True)

            if clk_ms - think_ms <= 0.0:
                g["clks_ms"][turn_idx] = 0.0
                g["termination"] = "timeout"
                continue

            phase = _phase_for_ply(ply)
            g["thinks_by_phase"][phase].append(think_ms / 1000.0)
            if clk_ms < 10000.0:
                g["thinks_low10"].append(think_ms / 1000.0)
            g["premoves"] += int(is_pm)
            g["moves_total"] += 1
            g["clks_ms"][turn_idx] -= think_ms
            g["prev_thinks_ms"][turn_idx] = think_ms
            g["think_hist_sec"][turn_idx].append(think_ms / 1000.0)

            g["uci_moves"].append(mv.uci())
            g["last_to_sq"] = mv.to_square
            b.push(mv)
            g["hist"].append(tokenize_board(b))

    for g in games:
        if g["termination"] is None:
            g["termination"] = "max_plies_draw"

    opening_lines = Counter(" ".join(g["uci_moves"][:8]) for g in games if len(g["uci_moves"]) >= 8)
    first_moves = Counter(g["uci_moves"][0] for g in games if g["uci_moves"])
    second_moves = Counter(f"{g['uci_moves'][0]} {g['uci_moves'][1]}" for g in games if len(g["uci_moves"]) >= 2)
    term_counts = Counter(g["termination"] for g in games)
    resign_deficits = [g["resign_deficit"] for g in games if g["resign_deficit"] is not None]

    thinks_phase = {
        p: _dist_stats([v for g in games for v in g["thinks_by_phase"][p]])
        for p in ("opening", "middlegame", "endgame")
    }
    thinks_low10 = _dist_stats([v for g in games for v in g["thinks_low10"]])
    total_moves = sum(g["moves_total"] for g in games)
    total_pm = sum(g["premoves"] for g in games)

    return {
        "num_games": num_games,
        "opening_8ply_counts": opening_lines,
        "first_move_counts": first_moves,
        "two_ply_counts": second_moves,
        "terminations": dict(term_counts),
        "resignation_pct": round(100.0 * term_counts.get("resignation", 0) / num_games, 2),
        "timeout_pct": round(100.0 * term_counts.get("timeout", 0) / num_games, 2),
        "median_resign_deficit": float(np.median(resign_deficits)) if resign_deficits else None,
        "premove_pct": round(100.0 * total_pm / max(1, total_moves), 2),
        "think_by_phase": thinks_phase,
        "think_low10": thinks_low10,
    }


@torch.no_grad()
def evaluate_wdl_blunder_rates(
    pers_eng: Maia3ExportEngine,
    eval_eng: Maia3ExportEngine,
    test_rows: list[dict],
    *,
    max_positions: int = 6000,
    batch_size: int = 256,
    temperature: float = 1.03,
    top_p: float = 0.95,
    seed: int = 42,
) -> dict:
    """Compare WDL expected-score drop by phase between player moves and bot-sampled moves on test.jsonl."""
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    step = max(1, len(test_rows) // max_positions)
    sub = test_rows[::step][:max_positions]

    tok_cache: dict[str, torch.Tensor] = {}

    def get_tok(fen: str) -> torch.Tensor:
        t = tok_cache.get(fen)
        if t is None:
            t = tokenize_board(chess.Board(fen))
            tok_cache[fen] = t
        return t

    player_drops = defaultdict(list)
    bot_drops = defaultdict(list)

    for start in range(0, len(sub), batch_size):
        chunk = sub[start : start + batch_size]
        before_toks, masks, se_list, oe_list = [], [], [], []
        boards = []
        for r in chunk:
            b = chess.Board(r["fen"])
            boards.append(b)
            hd = deque((get_tok(hf) for hf in r["history_fens"][-pers_eng.cfg.history :]), maxlen=pers_eng.cfg.history)
            before_toks.append(get_historical_tokens(hd, pers_eng.cfg, 0.0, 0.0, 0.0, 0.0))
            masks.append(get_legal_moves_mask(b, pers_eng.move_to_idx))
            se_list.append(to_maia_elo(int(r["self_elo"]), pers_eng.elo_offset))
            oe_list.append(to_maia_elo(int(r["oppo_elo"]), pers_eng.elo_offset))

        toks_t = torch.stack(before_toks, dim=0)
        masks_t = torch.stack(masks, dim=0)
        se_t = torch.tensor(se_list, dtype=torch.long)
        oe_t = torch.tensor(oe_list, dtype=torch.long)

        # Bot policy chooses moves
        p_logits, _, _ = pers_eng.model(toks_t, se_t, oe_t)
        # Neutral evaluator values positions before move
        _, eval_val_before, _ = eval_eng.model(toks_t, se_t, oe_t)
        wdl_before = torch.softmax(eval_val_before.float(), dim=-1).numpy()  # [L, D, W]

        after_player_toks, after_bot_toks = [], []
        after_se, after_oe = [], []
        phases = []

        for i, r in enumerate(chunk):
            b = boards[i]
            phases.append(_phase_for_ply(int(r["ply"])))
            masked = p_logits[i].float().masked_fill(~masks_t[i], float("-inf"))
            # Sample bot move
            chosen_idx = sample_from_logits(masked, temperature, top_p)
            bot_uci = pers_eng.idx_to_move[chosen_idx]
            if b.turn == chess.BLACK:
                bot_uci = mirror_move(bot_uci)
            bot_mv = chess.Move.from_uci(bot_uci)
            if bot_mv not in b.legal_moves:
                bot_mv = next(iter(b.legal_moves))

            hist_fens = r["history_fens"][-(eval_eng.cfg.history - 1) :]
            base_hd = [get_tok(hf) for hf in hist_fens]

            b_pl = b.copy(stack=False)
            b_pl.push(chess.Move.from_uci(r["move_uci"]))
            hd_pl = deque(base_hd + [get_tok(b_pl.fen())], maxlen=eval_eng.cfg.history)
            after_player_toks.append(get_historical_tokens(hd_pl, eval_eng.cfg, 0.0, 0.0, 0.0, 0.0))

            b_bot = b.copy(stack=False)
            b_bot.push(bot_mv)
            hd_bot = deque(base_hd + [get_tok(b_bot.fen())], maxlen=eval_eng.cfg.history)
            after_bot_toks.append(get_historical_tokens(hd_bot, eval_eng.cfg, 0.0, 0.0, 0.0, 0.0))

            # Swap Elos for opponent's turn after push
            after_se.append(oe_list[i])
            after_oe.append(se_list[i])

        _, val_pl, _ = eval_eng.model(
            torch.stack(after_player_toks, dim=0),
            torch.tensor(after_se, dtype=torch.long),
            torch.tensor(after_oe, dtype=torch.long),
        )
        _, val_bot, _ = eval_eng.model(
            torch.stack(after_bot_toks, dim=0),
            torch.tensor(after_se, dtype=torch.long),
            torch.tensor(after_oe, dtype=torch.long),
        )
        wdl_pl = torch.softmax(val_pl.float(), dim=-1).numpy()
        wdl_bot = torch.softmax(val_bot.float(), dim=-1).numpy()

        for i, phase in enumerate(phases):
            exp_before = float(wdl_before[i, 2] + 0.5 * wdl_before[i, 1])
            # Opponent's Loss == our Win
            exp_after_pl = float(wdl_pl[i, 0] + 0.5 * wdl_pl[i, 1])
            exp_after_bot = float(wdl_bot[i, 0] + 0.5 * wdl_bot[i, 1])
            player_drops[phase].append(max(0.0, exp_before - exp_after_pl))
            bot_drops[phase].append(max(0.0, exp_before - exp_after_bot))

    def summarize(drops: list[float]) -> dict[str, float]:
        arr = np.asarray(drops, dtype=np.float64)
        return {
            "n": int(len(arr)),
            "mean_wdl_loss": round(float(arr.mean()), 4),
            "mistake_pct_ge08": round(float(100.0 * (arr >= 0.08).mean()), 2),
            "blunder_pct_ge15": round(float(100.0 * (arr >= 0.15).mean()), 2),
        }

    _ = rng
    return {
        "evaluated_positions": len(sub),
        "player_by_phase": {p: summarize(player_drops[p]) for p in ("opening", "middlegame", "endgame")},
        "bot_by_phase": {p: summarize(bot_drops[p]) for p in ("opening", "middlegame", "endgame")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate behavioral similarity report (bot vs player on test set).")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/maia3_5m_personal.pt"))
    parser.add_argument("--think-model", type=Path, default=Path("artifacts/think_time_model.pt"))
    parser.add_argument("--profile", type=Path, default=Path("artifacts/player_profile.json"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--games-parquet", type=Path, default=Path("data/games.parquet"))
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--eda-json", type=Path, default=Path("data/eda_summary.json"))
    parser.add_argument("--sim-games", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("artifacts/behavioral_report.json"))
    args = parser.parse_args()

    pers_eng = Maia3ExportEngine("maia3-5m", args.checkpoint, device="cpu")
    eval_eng = Maia3ExportEngine("maia3-5m", None, device="cpu")
    tctrl = TimingAssets(args.think_model, args.profile)

    test_rows = [json.loads(line) for line in args.test_jsonl.open("r", encoding="utf-8")]
    eda = json.loads(args.eda_json.read_text(encoding="utf-8"))
    min_test_date = eda["min_test_date"]

    # Extract player's actual opening lines (first 8 plies) from test PGN slice
    import chess.pgn
    from datetime import datetime, timezone

    player_8ply: Counter[str] = Counter()
    player_1ply: Counter[str] = Counter()
    player_2ply: Counter[str] = Counter()
    with args.pgn.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            d = g.headers.get("UTCDate") or g.headers.get("Date") or "2020.01.01"
            t = g.headers.get("UTCTime") or g.headers.get("StartTime") or "00:00:00"
            try:
                dt_s = datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except ValueError:
                continue
            if dt_s < min_test_date:
                continue
            seq: list[str] = []
            node = g
            while node.variations and len(seq) < 8:
                node = node.variation(0)
                seq.append(node.move.uci())
            if seq:
                player_1ply[seq[0]] += 1
            if len(seq) >= 2:
                player_2ply[f"{seq[0]} {seq[1]}"] += 1
            if len(seq) >= 8:
                player_8ply[" ".join(seq[:8])] += 1

    # Player actual think times on test.jsonl
    pl_phase_thinks: dict[str, list[float]] = defaultdict(list)
    pl_low10_thinks: list[float] = []
    pl_pm = 0
    pl_valid = 0
    for r in test_rows:
        if r.get("is_clock_valid") and r.get("think_time_sec") is not None:
            pl_valid += 1
            pl_pm += int(bool(r["is_premove"]))
            pl_phase_thinks[_phase_for_ply(int(r["ply"]))].append(float(r["think_time_sec"]))
            if float(r["self_clk_sec"]) < 10.0:
                pl_low10_thinks.append(float(r["think_time_sec"]))

    # Player actual resignation / timeout stats from newest 750 games in games.parquet
    df = pd.read_parquet(args.games_parquet).sort_values("end_ts_utc").tail(750)
    term_vc = df["termination"].value_counts().to_dict()
    pl_resig = df[(df["outcome"] == "loss") & (df["termination"] == "resignation")]
    pl_self_resig_pct = round(100.0 * len(pl_resig) / max(1, len(df)), 2)
    pl_total_resig_pct = round(100.0 * float(term_vc.get("resignation", 0)) / max(1, len(df)), 2)
    pl_timeout_pct = round(100.0 * float(term_vc.get("timeout", 0)) / max(1, len(df)), 2)
    pl_self_timeout_pct = round(100.0 * len(df[(df["outcome"] == "loss") & (df["termination"] == "timeout")]) / max(1, len(df)), 2)

    print(f"Simulating {args.sim_games} 3+0 self-play games...")
    sim = simulate_self_play_games(
        pers_eng,
        tctrl,
        num_games=args.sim_games,
        self_elo=int(tctrl.profile.get("default_elo", 1650)),
        oppo_elo=int(tctrl.profile.get("default_elo", 1650)),
    )

    print("Evaluating WDL blunder rates by phase on test.jsonl...")
    wdl_cmp = evaluate_wdl_blunder_rates(pers_eng, eval_eng, test_rows)

    bot_top10_8ply = {k for k, _ in sim["opening_8ply_counts"].most_common(10)}
    pl_top10_8ply = {k for k, _ in player_8ply.most_common(10)}

    report = {
        "openings": {
            "first_move_cosine": round(_cosine_sim(sim["first_move_counts"], player_1ply), 4),
            "two_ply_cosine": round(_cosine_sim(sim["two_ply_counts"], player_2ply), 4),
            "eight_ply_cosine": round(_cosine_sim(sim["opening_8ply_counts"], player_8ply), 4),
            "top10_8ply_overlap_count": len(bot_top10_8ply & pl_top10_8ply),
            "bot_top5_first_moves": sim["first_move_counts"].most_common(5),
            "player_top5_first_moves": player_1ply.most_common(5),
            "bot_top5_8ply": sim["opening_8ply_counts"].most_common(5),
            "player_top5_8ply": player_8ply.most_common(5),
        },
        "wdl_blunder_rates": wdl_cmp,
        "think_time_by_phase": {
            "player": {
                "opening": _dist_stats(pl_phase_thinks["opening"]),
                "middlegame": _dist_stats(pl_phase_thinks["middlegame"]),
                "endgame": _dist_stats(pl_phase_thinks["endgame"]),
                "low10": _dist_stats(pl_low10_thinks),
                "premove_pct": round(100.0 * pl_pm / max(1, pl_valid), 2),
            },
            "bot_selfplay": {
                **sim["think_by_phase"],
                "low10": sim["think_low10"],
                "premove_pct": sim["premove_pct"],
            },
        },
        "outcomes_and_resignations": {
            "player_test_games": int(len(df)),
            "player_any_resignation_pct": pl_total_resig_pct,
            "player_self_resignation_pct": pl_self_resig_pct,
            "player_median_resign_deficit": float(-pl_resig["final_material_diff"].median()) if len(pl_resig) else None,
            "player_any_timeout_pct": pl_timeout_pct,
            "player_self_timeout_pct": pl_self_timeout_pct,
            "bot_selfplay_games": sim["num_games"],
            "bot_selfplay_terminations": sim["terminations"],
            "bot_selfplay_resignation_pct": sim["resignation_pct"],
            "bot_selfplay_timeout_pct": sim["timeout_pct"],
            "bot_selfplay_median_resign_deficit": sim["median_resign_deficit"],
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
