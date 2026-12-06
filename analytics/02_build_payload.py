#!/usr/bin/env python3
"""Phase 3 (& optional Phase 5): Build compact JSON payload for the interactive HTML dashboard."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import chess
import chess.pgn
import numpy as np
import pandas as pd

from pipeline.common import DEFAULT_ELO_OFFSET, to_maia_elo

TERMINATIONS = [
    "checkmate",
    "resignation",
    "timeout",
    "abandoned",
    "stalemate",
    "repetition",
    "insufficient",
    "timeout_vs_insufficient",
    "50move",
    "agreed",
    "other",
]
TERM_TO_IDX = {t: i for i, t in enumerate(TERMINATIONS)}

MATING_PIECES = ["None", "Q", "R", "B", "N", "P"]
MATE_TO_IDX = {m: i for i, m in enumerate(MATING_PIECES)}

CASTLES = ["none", "K", "Q"]
CASTLE_TO_IDX = {c: i for i, c in enumerate(CASTLES)}


def extract_live_id(url: str) -> str:
    if not url:
        return ""
    return url.rstrip("/").split("/")[-1]


def compute_maia3_enrichment(
    pgn_path: Path,
    player_name: str,
    model_alias: str,
    personal_ckpt: Path,
    num_recent_games: int = 500,
) -> dict:
    """Evaluate base Maia3-5M predictability across recent games by opening family & phase."""
    import torch
    from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
    from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
    from maia3.models import MAIA3Model
    from maia3.utils import get_all_possible_moves, mirror_move

    from analytics.parsers.openings import parse_opening_slug

    device = "cpu"
    spec = resolve_model_spec(model_alias)
    cfg = SimpleNamespace()
    apply_model_config(cfg, spec)
    base_ckpt = resolve_checkpoint_path(spec, local_files_only=True)

    base_model = MAIA3Model(cfg).to(device)
    sd_b = torch.load(base_ckpt, map_location=device, weights_only=True)
    sd_b = sd_b["model_state_dict"] if isinstance(sd_b, dict) and "model_state_dict" in sd_b else sd_b
    base_model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in sd_b.items()}, strict=True)
    base_model.eval()

    pers_model = None
    if personal_ckpt.exists():
        pers_model = MAIA3Model(cfg).to(device)
        sd_p = torch.load(personal_ckpt, map_location=device, weights_only=True)
        sd_p = sd_p["model_state_dict"] if isinstance(sd_p, dict) and "model_state_dict" in sd_p else sd_p
        pers_model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in sd_p.items()}, strict=True)
        pers_model.eval()

    all_moves = get_all_possible_moves()
    m2i = {m: i for i, m in enumerate(all_moves)}

    raw_text = pgn_path.read_text(encoding="utf-8", errors="replace").strip()
    parts = raw_text.split("\n\n[Event ")
    raw_games = [parts[0]] + ["[Event " + p for p in parts[1:]]
    recent_raw = raw_games[-num_recent_games:]

    by_phase: dict[str, list[int]] = defaultdict(list)
    by_phase_pers: dict[str, list[int]] = defaultdict(list)
    by_family: dict[str, list[int]] = defaultdict(list)
    by_family_pers: dict[str, list[int]] = defaultdict(list)

    import io

    target = player_name.lower()
    toks_batch, masks_batch, targets_batch, se_batch, oe_batch, meta_batch = [], [], [], [], [], []

    for raw in recent_raw:
        g = chess.pgn.read_game(io.StringIO(raw))
        if g is None:
            continue
        w, b = g.headers.get("White", ""), g.headers.get("Black", "")
        if w.lower() == target:
            p_color = chess.WHITE
            se = to_maia_elo(int(g.headers.get("WhiteElo", 1500) or 1500), DEFAULT_ELO_OFFSET)
            oe = to_maia_elo(int(g.headers.get("BlackElo", 1500) or 1500), DEFAULT_ELO_OFFSET)
        elif b.lower() == target:
            p_color = chess.BLACK
            se = to_maia_elo(int(g.headers.get("BlackElo", 1500) or 1500), DEFAULT_ELO_OFFSET)
            oe = to_maia_elo(int(g.headers.get("WhiteElo", 1500) or 1500), DEFAULT_ELO_OFFSET)
        else:
            continue

        fam, _ = parse_opening_slug(g.headers.get("ECO", ""), g.headers.get("ECOUrl", ""))
        board = g.board()
        hist: deque[torch.Tensor] = deque([tokenize_board(board)], maxlen=cfg.history)

        for ply, mv in enumerate(g.mainline_moves()):
            if board.turn == p_color:
                mv_uci = mv.uci() if board.turn == chess.WHITE else mirror_move(mv.uci())
                mv_idx = m2i.get(mv_uci)
                if mv_idx is not None:
                    phase = "Opening" if ply < 20 else ("Middlegame" if ply < 50 else "Endgame")
                    toks_batch.append(get_historical_tokens(hist, cfg, 0.0, 0.0, 0.0, 0.0))
                    masks_batch.append(get_legal_moves_mask(board, m2i))
                    targets_batch.append(mv_idx)
                    se_batch.append(se)
                    oe_batch.append(oe)
                    meta_batch.append((phase, fam))
            board.push(mv)
            hist.append(tokenize_board(board))

    with torch.no_grad():
        for i in range(0, len(toks_batch), 512):
            bt = torch.stack(toks_batch[i : i + 512])
            bm = torch.stack(masks_batch[i : i + 512])
            bse = torch.tensor(se_batch[i : i + 512], dtype=torch.long)
            boe = torch.tensor(oe_batch[i : i + 512], dtype=torch.long)
            btarg = targets_batch[i : i + 512]
            bmeta = meta_batch[i : i + 512]

            lm_b, _, _ = base_model(bt, bse, boe)
            preds_b = lm_b.float().masked_fill(~bm, -1e9).argmax(dim=-1).tolist()

            preds_p = None
            if pers_model is not None:
                lm_p, _, _ = pers_model(bt, bse, boe)
                preds_p = lm_p.float().masked_fill(~bm, -1e9).argmax(dim=-1).tolist()

            for j, (phase, fam) in enumerate(bmeta):
                hit_b = 1 if preds_b[j] == btarg[j] else 0
                by_phase[phase].append(hit_b)
                by_family[fam].append(hit_b)
                if preds_p is not None:
                    hit_p = 1 if preds_p[j] == btarg[j] else 0
                    by_phase_pers[phase].append(hit_p)
                    by_family_pers[fam].append(hit_p)

    phase_rows = []
    for ph in ("Opening", "Middlegame", "Endgame"):
        xs = by_phase[ph]
        xp = by_phase_pers.get(ph, [])
        phase_rows.append(
            {
                "phase": ph,
                "moves": len(xs),
                "base_top1_pct": round(100.0 * sum(xs) / max(1, len(xs)), 2),
                "personal_top1_pct": round(100.0 * sum(xp) / max(1, len(xp)), 2) if xp else None,
            }
        )

    fam_rows = []
    for fam, xs in sorted(by_family.items(), key=lambda kv: len(kv[1]), reverse=True)[:12]:
        if len(xs) < 25:
            continue
        xp = by_family_pers.get(fam, [])
        fam_rows.append(
            {
                "family": fam,
                "moves": len(xs),
                "base_top1_pct": round(100.0 * sum(xs) / len(xs), 2),
                "personal_top1_pct": round(100.0 * sum(xp) / len(xp), 2) if xp else None,
            }
        )

    return {
        "games_analyzed": len(recent_raw),
        "moves_analyzed": len(targets_batch),
        "by_phase": phase_rows,
        "by_opening": fam_rows,
    }


def build_payload(
    games_parquet: Path,
    moves_parquet: Path,
    out_json: Path,
    player_name: str,
    maia3_enrichment: dict | None = None,
) -> dict:
    df = pd.read_parquet(games_parquet)
    df_moves = pd.read_parquet(moves_parquet)

    # Top-level lookup tables to keep per-game array super compact
    tcs = df["time_control_str"].value_counts().index.tolist()
    tc_to_idx = {t: i for i, t in enumerate(tcs)}

    families = df["opening_family"].value_counts().index.tolist()
    fam_to_idx = {f: i for i, f in enumerate(families)}

    # Compute overall p50/p90 phase distributions from moves.parquet as reference
    move_phase_summary = {}
    for ph in ("open", "mid", "end"):
        sub = df_moves[df_moves["phase"] == ph]["think_time_sec"].dropna()
        if len(sub) > 0:
            move_phase_summary[ph] = {
                "count": int(len(sub)),
                "p50": round(float(np.percentile(sub, 50)), 2),
                "p90": round(float(np.percentile(sub, 90)), 2),
            }

    # Build compact per-game rows for instant JS cross-filtering
    # Schema indices documented in payload["schema"]
    schema = [
        "ts", "date", "dow", "hr", "tc", "rated", "color", "selfElo", "oppoElo",
        "outcome", "term", "plies", "matDiff", "matePiece", "backRank",
        "minClk", "under30", "under10", "oppoUnder30", "clkDiff30", "clkDiff50",
        "medOpen", "medMid", "medEnd", "maxThink", "pmRatePct",
        "fam", "castle", "qTradePly", "sessId", "gameInSess", "prevStreak",
        "selfAcc", "liveId", "opp",
    ]

    rows = []
    for r in df.itertuples(index=False):
        out_code = 2 if r.outcome == "win" else (1 if r.outcome == "draw" else 0)
        term_code = TERM_TO_IDX.get(r.termination, TERM_TO_IDX["other"])
        mp = r.mating_piece if (isinstance(r.mating_piece, str) and r.mating_piece in MATE_TO_IDX) else "None"
        mate_code = MATE_TO_IDX[mp]
        castle_code = CASTLE_TO_IDX.get(r.self_castle, 0)
        oppo_under30 = 1 if (pd.notna(r.final_oppo_clk_sec) and float(r.final_oppo_clk_sec) < 30.0) else 0

        def num_or_none(v, ndigits=1):
            return None if pd.isna(v) else round(float(v), ndigits)

        def int_or_none(v):
            return None if pd.isna(v) else int(v)

        rows.append(
            [
                int(r.end_ts_utc),
                str(r.local_date),
                int(r.local_dow),
                int(r.local_hour),
                tc_to_idx[r.time_control_str],
                1 if r.rated else 0,
                0 if r.player_color == "w" else 1,
                int(r.self_elo),
                int(r.oppo_elo),
                out_code,
                term_code,
                int(r.plies),
                int(r.final_material_diff),
                mate_code,
                1 if r.is_back_rank_mate else 0,
                num_or_none(r.min_self_clk_sec, 1),
                1 if r.entered_under_30s else 0,
                1 if r.entered_under_10s else 0,
                oppo_under30,
                num_or_none(r.clk_diff_ply30, 1),
                num_or_none(r.clk_diff_ply50, 1),
                num_or_none(r.median_think_open, 2),
                num_or_none(r.median_think_mid, 2),
                num_or_none(r.median_think_end, 2),
                num_or_none(r.max_think_sec, 1),
                round(float(r.premove_rate) * 100.0, 1),
                fam_to_idx[r.opening_family],
                castle_code,
                int_or_none(r.queens_traded_ply),
                int(r.session_id),
                int(r.game_num_in_session),
                int(r.prev_streak),
                num_or_none(r.self_accuracy, 1),
                extract_live_id(str(r.url)),
                str(r.opponent),
            ]
        )

    payload = {
        "player": player_name,
        "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "total_games": len(rows),
        "has_accuracies": bool(df["self_accuracy"].notna().any()),
        "schema": schema,
        "lookups": {
            "time_controls": tcs,
            "terminations": TERMINATIONS,
            "mating_pieces": MATING_PIECES,
            "castles": CASTLES,
            "opening_families": families,
        },
        "move_phase_summary": move_phase_summary,
        "maia3_enrichment": maia3_enrichment,
        "games": rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, separators=(",", ":"))
    out_json.write_text(text, encoding="utf-8")
    size_mb = len(text.encode("utf-8")) / (1024 * 1024)
    print(f"Wrote {out_json} ({size_mb:.2f} MB uncompressed, {len(rows):,} games)")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact analytics payload JSON for HTML dashboard.")
    parser.add_argument("--games", type=Path, default=Path("data/games.parquet"))
    parser.add_argument("--moves", type=Path, default=Path("data/moves.parquet"))
    parser.add_argument("--out", type=Path, default=Path("data/analytics_payload.json"))
    parser.add_argument("--player", type=str, default="your_username")
    parser.add_argument("--enrich-maia3", action="store_true")
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--personal-ckpt", type=Path, default=Path("artifacts/maia3_5m_personal.pt"))
    args = parser.parse_args()

    enrich = None
    if args.enrich_maia3:
        print("Running optional Maia-3 predictability enrichment on recent 500 games...")
        enrich = compute_maia3_enrichment(args.pgn, args.player, "maia3-5m", args.personal_ckpt, num_recent_games=500)

    build_payload(args.games, args.moves, args.out, args.player, maia3_enrichment=enrich)


if __name__ == "__main__":
    main()
