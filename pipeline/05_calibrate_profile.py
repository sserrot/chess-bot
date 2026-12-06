#!/usr/bin/env python3
"""Phase 4b: Calibrate low-clock (elo_delta, temp_delta) curve and build artifacts/player_profile.json."""

from __future__ import annotations

import argparse
import importlib
import json
from collections import defaultdict, deque
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn as nn
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.utils import get_all_possible_moves, mirror_move

from pipeline.common import DEFAULT_ELO_OFFSET, build_run_config, to_maia_elo

load_maia3_model = importlib.import_module("pipeline.03_finetune_maia3").load_maia3_model

CLOCK_BUCKETS = [
    (">60s", 60.0, 99999.0),
    ("30-60s", 30.0, 60.0),
    ("15-30s", 15.0, 30.0),
    ("5-15s", 5.0, 15.0),
    ("<5s", -1.0, 5.0),
]


def format_tc_label(tc_raw: str) -> tuple[str, int, int]:
    if "+" in tc_raw:
        b, inc = tc_raw.split("+", 1)
        b_i, inc_i = int(float(b)), int(float(inc))
    else:
        b_i, inc_i = int(float(tc_raw or 180)), 0
    return f"{b_i // 60}+{inc_i}", b_i, inc_i


def bucket_for_clk(sec: float) -> str:
    for name, lo, hi in CLOCK_BUCKETS:
        if lo < sec <= hi:
            return name
    return ">60s"


@torch.no_grad()
def calibrate_buckets(
    rows: list[dict],
    model,
    cfg,
    move_to_idx: dict[str, int],
    device: str,
    max_per_bucket: int = 2000,
    base_temperature: float = 1.03,
) -> list[dict]:
    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("is_clock_valid"):
            by_bucket[bucket_for_clk(float(r["self_clk_sec"]))].append(r)

    elo_deltas = [0, -100, -200, -350]
    temp_deltas = [0.0, 0.05, 0.10, 0.20, 0.35]
    ce = nn.CrossEntropyLoss()

    tok_cache: dict[str, torch.Tensor] = {}

    def get_tok(fen: str) -> torch.Tensor:
        t = tok_cache.get(fen)
        if t is None:
            t = tokenize_board(chess.Board(fen))
            tok_cache[fen] = t
        return t

    results = []
    for name, lo, hi in CLOCK_BUCKETS:
        all_sub = by_bucket.get(name, [])
        pm_pct = round(100.0 * sum(1 for r in all_sub if r["is_premove"]) / max(1, len(all_sub)), 2)
        sub = all_sub[-max_per_bucket:]
        if not sub:
            results.append(
                {
                    "name": name,
                    "min_clk_sec": lo,
                    "max_clk_sec": hi,
                    "count": 0,
                    "base_nll": 0.0,
                    "calibrated_nll": 0.0,
                    "top1_pct": 0.0,
                    "premove_pct": 0.0,
                    "elo_delta": 0,
                    "temp_delta": 0.0,
                }
            )
            continue

        toks, masks, mv_idxs, self_elos, oppo_elos = [], [], [], [], []
        for r in sub:
            b = chess.Board(r["fen"])
            mv_uci = r["move_uci"] if b.turn == chess.WHITE else mirror_move(r["move_uci"])
            mv_idx = move_to_idx.get(mv_uci)
            if mv_idx is None:
                continue
            hd: deque[torch.Tensor] = deque(maxlen=cfg.history)
            for hf in r["history_fens"][-cfg.history :]:
                hd.append(get_tok(hf))
            toks.append(get_historical_tokens(hd, cfg, 0.0, 0.0, 0.0, 0.0))
            masks.append(get_legal_moves_mask(b, move_to_idx))
            mv_idxs.append(mv_idx)
            self_elos.append(r["self_elo"])
            oppo_elos.append(r["oppo_elo"])

        toks_t = torch.stack(toks, dim=0).to(device)
        masks_t = torch.stack(masks, dim=0).to(device)
        targets_t = torch.tensor(mv_idxs, dtype=torch.long, device=device)
        oe_t = torch.tensor([to_maia_elo(e, DEFAULT_ELO_OFFSET) for e in oppo_elos], dtype=torch.long, device=device)

        best = None
        base_nll = None
        base_top1 = 0.0

        for ed in elo_deltas:
            se_t = torch.tensor(
                [to_maia_elo(max(400, e + ed), DEFAULT_ELO_OFFSET) for e in self_elos],
                dtype=torch.long,
                device=device,
            )
            logits_chunks = []
            for i in range(0, toks_t.size(0), 512):
                lm, _, _ = model(toks_t[i : i + 512], se_t[i : i + 512], oe_t[i : i + 512])
                logits_chunks.append(lm.float().masked_fill(~masks_t[i : i + 512], -1e9))
            masked_logits = torch.cat(logits_chunks, dim=0)

            top1 = 100.0 * float((masked_logits.argmax(dim=-1) == targets_t).float().mean().item())
            if ed == 0:
                base_top1 = top1

            for td in temp_deltas:
                eff_t = max(0.05, float(base_temperature) + float(td))
                nll = float(ce(masked_logits / eff_t, targets_t).item())
                if ed == 0 and td == 0.0:
                    base_nll = nll
                if best is None or nll < best[0]:
                    best = (nll, ed, round(float(td), 2), top1)

        assert best is not None and base_nll is not None
        results.append(
            {
                "name": name,
                "min_clk_sec": lo,
                "max_clk_sec": hi,
                "count": len(all_sub),
                "base_nll": round(base_nll, 4),
                "calibrated_nll": round(best[0], 4),
                "top1_pct": round(base_top1, 2),
                "premove_pct": pm_pct,
                "elo_delta": int(best[1]),
                "temp_delta": float(best[2]),
            }
        )
        print(
            f"  Bucket {name:>6s} (n={len(all_sub):6,}): top1={base_top1:.2f}% | "
            f"nll {base_nll:.4f} -> {best[0]:.4f} | elo_delta={best[1]}, temp_delta={best[2]}"
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate low-clock profile and save player_profile.json.")
    parser.add_argument("--player", type=str, default="your_username")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--eda-json", type=Path, default=Path("data/eda_summary.json"))
    parser.add_argument("--model", type=str, default="maia3-5m")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/maia3_5m_personal.pt"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/player_profile.json"))
    parser.add_argument("--base-temperature", type=float, default=1.03, help="Fitted base sampling temperature (Round 6 Addendum B).")
    parser.add_argument("--default-top-p", type=float, default=0.95)
    parser.add_argument("--recent-moves", type=int, default=60000)
    args = parser.parse_args()

    eda = json.loads(args.eda_json.read_text(encoding="utf-8"))
    recent_dq: deque[dict] = deque(maxlen=args.recent_moves)
    with args.train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            recent_dq.append(json.loads(line))
    recent_rows = list(recent_dq)

    recent_elos = [r["self_elo"] for r in recent_rows[-10000:]]
    default_elo = int(round(float(np.median(recent_elos)) / 50.0) * 50)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cfg = load_maia3_model(args.model, args.checkpoint if args.checkpoint.exists() else None, device, local_files_only=True)
    model.eval()
    move_to_idx = {m: i for i, m in enumerate(get_all_possible_moves())}

    print(
        f"Calibrating clock buckets on {len(recent_rows):,} recent training moves "
        f"(default_elo={default_elo}, base_T={args.base_temperature:.2f})..."
    )
    buckets = calibrate_buckets(
        recent_rows,
        model,
        cfg,
        move_to_idx,
        device,
        base_temperature=args.base_temperature,
    )

    # 13,009 of 13,020 historical games are 3+0 (180s, 0s inc); ship 3+0 only.
    tc_counts = dict(eda.get("top_time_controls", []))
    three_plus_zero_count = int(tc_counts.get("180", 0))
    presets = [
        {
            "label": "3+0",
            "time_control": "180",
            "base_sec": 180,
            "inc_sec": 0,
            "count": three_plus_zero_count,
        }
    ]

    profile = {
        "player": args.player,
        "default_elo": default_elo,
        "default_temperature": round(float(args.base_temperature), 2),
        "default_top_p": round(float(args.default_top_p), 2),
        "elo_offset": DEFAULT_ELO_OFFSET,
        "premove_rate_pct": eda.get("premove_rate_pct", 0.0),
        "timing_stats": {
            "median_opening_sec": eda.get("median_think_opening_sec", 0.9),
            "median_middlegame_sec": eda.get("median_think_middlegame_sec", 3.5),
            "median_endgame_sec": eda.get("median_think_endgame_sec", 1.7),
        },
        "top_time_controls": presets,
        "clock_buckets": buckets,
        "resignation": {
            "min_material_deficit": 3,
            "min_ply": 20,
            "wdl_win_prob_threshold": 0.08,
            "consecutive_moves": 2,
            "min_opponent_clock_ms": 15000,
        },
        "run_config": build_run_config(
            data_files={"train_jsonl": args.train_jsonl, "eda_json": args.eda_json},
            init_checkpoint=args.checkpoint,
            extra={
                "base_temperature": float(args.base_temperature),
                "default_top_p": float(args.default_top_p),
                "recent_moves": int(args.recent_moves),
            },
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Saved profile to {args.output}")


if __name__ == "__main__":
    main()
