#!/usr/bin/env python3
"""Batched GPU rollout generator & temperature-fitting evaluator (Round 6 Steps 6 & 8, Addendum B).

Supports:
- temp_fit: fit sampling temperature T on held-out val logits by minimizing NLL + check top-p on/off.
- startpos: batched full games from startpos (clone vs generic, alternating colors, matched Elo) + 2.Nc3 / 1...g6 / strength checks.
- control:  generic vs generic baseline games from startpos.
- move11:   paired rollouts starting from real test.jsonl ply-20 positions (clone takes the player's side).
- timed:    3+0 timed rollouts with ThinkTimeMLP + low-clock scaling + resignation for flagging & game-length stats.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from collections import Counter, deque
from pathlib import Path

import chess
import numpy as np
import torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.utils import get_all_possible_moves, mirror_move, seed_everything

from pipeline.common import DEFAULT_ELO_OFFSET, MAX_MAIA_ELO, build_run_config, relativize_path_str, to_maia_elo
from pipeline.export_helpers import PIECE_VALUES, TimingAssets
from pipeline.features import build_think_features, policy_signals_from_masked_logits

_ft = importlib.import_module("pipeline.03_finetune_maia3")
PackedBatchLoader = _ft.PackedBatchLoader
PackedMaia3Dataset = _ft.PackedMaia3Dataset
forward_maia3_fast = _ft.forward_maia3_fast
load_jsonl = _ft.load_jsonl
load_maia3_model = _ft.load_maia3_model
pick_device = _ft.pick_device
unpack_batch_tensors = _ft.unpack_batch_tensors


def _bootstrap_rate_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 42) -> list[float]:
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = 100.0 * values[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 2), round(float(np.percentile(means, 97.5)), 2)]


@torch.no_grad()
def fit_temperature_on_val(
    checkpoint_path: Path,
    val_cache: Path,
    *,
    model_alias: str = "maia3-5m",
    device: str = "cuda",
    batch_size: int = 512,
    shipped_temp: float = 0.35,
    shipped_top_p: float = 0.95,
    local_files_only: bool = False,
) -> dict:
    """Round 6 Addendum B: fit temperature T minimizing val NLL and compare top-p on vs off."""
    model, _ = load_maia3_model(model_alias, checkpoint_path, device, local_files_only=local_files_only)
    model.eval()
    val_ds = PackedMaia3Dataset.load(val_cache)
    unpack_dims = (val_ds.token_dim, val_ds.bit_dim, val_ds.mask_dim)
    loader = PackedBatchLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Collect masked FP32 logits & targets on CPU (28k x 4352 fp32 ~ 480 MB, or evaluate grid on GPU in chunks)
    # To stay memory-lean and fast on GPU, cache per-batch logits? Better: accumulate NLL across grid on the fly!
    coarse_grid = [round(0.20 + 0.05 * i, 2) for i in range(27)]  # 0.20 .. 1.50
    if shipped_temp not in coarse_grid:
        coarse_grid.append(shipped_temp)
    coarse_grid = sorted(set(coarse_grid))

    ce = torch.nn.CrossEntropyLoss(reduction="sum")
    coarse_sums = {t: 0.0 for t in coarse_grid}
    total_n = 0
    top1_hits = 0

    for tok_in, mask_in, mv_idxs, raw_se, raw_oe, _ in loader:
        se = torch.clamp(raw_se + DEFAULT_ELO_OFFSET, 0, MAX_MAIA_ELO).to(device)
        oe = torch.clamp(raw_oe + DEFAULT_ELO_OFFSET, 0, MAX_MAIA_ELO).to(device)
        tokens, masks = unpack_batch_tensors(tok_in.to(device), mask_in.to(device), *unpack_dims)
        mv_t = mv_idxs.to(device)
        logits_move, _ = forward_maia3_fast(model, tokens, se, oe, need_value=False)
        masked = logits_move.float().masked_fill(~masks, -1e9)
        top1_hits += int((masked.argmax(dim=-1) == mv_t).sum().item())
        total_n += len(mv_t)
        for t in coarse_grid:
            coarse_sums[t] += float(ce(masked / t, mv_t).item())

    coarse_nlls = {t: coarse_sums[t] / total_n for t in coarse_grid}
    best_coarse_t = min(coarse_nlls, key=lambda t: coarse_nlls[t])

    # Fine 0.01 grid around best_coarse_t + top-p on/off check at best_t and shipped_temp
    fine_grid = sorted({round(max(0.20, min(1.50, best_coarse_t + 0.01 * d)), 2) for d in range(-6, 7)})
    fine_sums = {t: 0.0 for t in fine_grid}

    # For top-p check, measure exact NLL (with 1e-12 floor for truncated moves) and top-1 at best_coarse_t and shipped_temp
    topp_stats: dict[str, dict[str, float]] = {}
    check_temps = sorted({best_coarse_t, shipped_temp})
    for t in check_temps:
        for tp in (1.0, shipped_top_p):
            topp_stats[f"T={t:.2f}_topp={tp:.2f}"] = {"nll_sum": 0.0, "top1_sum": 0.0, "covered_sum": 0.0}

    for tok_in, mask_in, mv_idxs, raw_se, raw_oe, _ in loader:
        se = torch.clamp(raw_se + DEFAULT_ELO_OFFSET, 0, MAX_MAIA_ELO).to(device)
        oe = torch.clamp(raw_oe + DEFAULT_ELO_OFFSET, 0, MAX_MAIA_ELO).to(device)
        tokens, masks = unpack_batch_tensors(tok_in.to(device), mask_in.to(device), *unpack_dims)
        mv_t = mv_idxs.to(device)
        logits_move, _ = forward_maia3_fast(model, tokens, se, oe, need_value=False)
        masked = logits_move.float().masked_fill(~masks, -1e9)
        for t in fine_grid:
            fine_sums[t] += float(ce(masked / t, mv_t).item())

        for t in check_temps:
            probs = torch.softmax(masked / t, dim=-1)
            # top_p = 1.0 (off)
            p_true = probs.gather(1, mv_t.unsqueeze(1)).squeeze(1).clamp_min(1e-12)
            k_off = f"T={t:.2f}_topp=1.00"
            topp_stats[k_off]["nll_sum"] += float((-torch.log(p_true)).sum().item())
            topp_stats[k_off]["top1_sum"] += float((probs.argmax(dim=-1) == mv_t).sum().item())
            topp_stats[k_off]["covered_sum"] += float(len(mv_t))

            # top_p = shipped_top_p (on)
            sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            keep = cum <= shipped_top_p
            keep[:, 0] = True
            trunc_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
            trunc_p = trunc_p / trunc_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            # Map back to vocab order
            restored = torch.zeros_like(probs).scatter(1, sorted_idx, trunc_p)
            p_true_tp = restored.gather(1, mv_t.unsqueeze(1)).squeeze(1)
            k_on = f"T={t:.2f}_topp={shipped_top_p:.2f}"
            topp_stats[k_on]["covered_sum"] += float((p_true_tp > 0).sum().item())
            topp_stats[k_on]["nll_sum"] += float((-torch.log(p_true_tp.clamp_min(1e-12))).sum().item())
            topp_stats[k_on]["top1_sum"] += float((restored.argmax(dim=-1) == mv_t).sum().item())

    fine_nlls = {t: fine_sums[t] / total_n for t in fine_grid}
    best_t = min(fine_nlls, key=lambda t: fine_nlls[t])

    topp_report = {}
    for k, v in topp_stats.items():
        topp_report[k] = {
            "nll": round(v["nll_sum"] / total_n, 4),
            "top1": round(100.0 * v["top1_sum"] / total_n, 2),
            "target_in_nucleus_pct": round(100.0 * v["covered_sum"] / total_n, 2),
        }

    return {
        "checkpoint": str(checkpoint_path),
        "val_count": total_n,
        "val_top1_argmax": round(100.0 * top1_hits / total_n, 2),
        "fitted_temperature": best_t,
        "val_nll_at_fitted_T": round(fine_nlls[best_t], 4),
        "val_nll_at_1_00": round(coarse_nlls[1.0], 4),
        "val_nll_at_0_35": round(coarse_nlls[shipped_temp], 4),
        "coarse_grid": {f"{t:.2f}": round(v, 4) for t, v in coarse_nlls.items()},
        "top_p_comparison": topp_report,
    }


def _sample_batch_gpu(
    masked_logits: torch.Tensor,
    temperature: float | torch.Tensor,
    top_p: float,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Vectorized temperature + top-p sampling matching frontend/src/engine/sampler.ts."""
    if isinstance(temperature, (int, float)) and temperature <= 0:
        return masked_logits.argmax(dim=-1)

    if isinstance(temperature, torch.Tensor):
        scaled = masked_logits / temperature.unsqueeze(-1).clamp_min(1e-6)
    else:
        scaled = masked_logits / float(temperature)
    probs = torch.softmax(scaled, dim=-1)

    if top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        keep = cum <= top_p
        keep[:, 0] = True
        kept_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
        kept_p = kept_p / kept_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        pick_sorted = torch.multinomial(kept_p, num_samples=1, generator=generator).squeeze(-1)
        return sorted_idx.gather(1, pick_sorted.unsqueeze(-1)).squeeze(-1)

    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _board_result_and_term(board: chess.Board) -> tuple[str, str]:
    if board.is_checkmate():
        return ("0-1" if board.turn == chess.WHITE else "1-0"), "checkmate"
    if board.is_stalemate():
        return "1/2-1/2", "stalemate"
    if board.is_insufficient_material():
        return "1/2-1/2", "insufficient"
    if board.is_fifty_moves():
        return "1/2-1/2", "50move"
    if board.is_repetition(3):
        return "1/2-1/2", "repetition"
    return "1/2-1/2", "draw"


@torch.no_grad()
def run_batched_games(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module | None,
    cfg,
    all_moves: list[str],
    move_to_idx: dict[str, int],
    *,
    initial_states: list[dict],
    device: str = "cuda",
    elo: int = 1600,
    temperature: float = 0.35,
    top_p: float = 0.95,
    batch_size: int = 256,
    max_plies: int = 240,
    seed: int = 42,
    timed: bool = False,
    tctrl: TimingAssets | None = None,
    opp_tctrl: TimingAssets | None = None,
    max_illegal_rate: float = 0.001,
) -> list[dict]:
    """Run batched games where model_a is the subject ('clone') and model_b (or model_a if None) is opponent.

    Each item in initial_states has:
      - clone_is_white: bool
      - fen: str (default startpos)
      - history_fens: list[str] (optional; if omitted, uses [fen])
      - prefix_uci: list[str] (optional moves played before start)
    """
    model_a.eval()
    if model_b is not None:
        model_b.eval()
    same_model = model_b is None
    maia_elo_base = to_maia_elo(elo, DEFAULT_ELO_OFFSET)

    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator(device=device)
    torch_gen.manual_seed(seed)

    res_cfg = (
        tctrl.profile.get(
            "resignation",
            {
                "min_material_deficit": 3,
                "min_ply": 20,
                "wdl_win_prob_threshold": 0.08,
                "consecutive_moves": 2,
                "min_opponent_clock_ms": 15000,
            },
        )
        if tctrl is not None
        else None
    )

    tok_cache: dict[str, torch.Tensor] = {}

    def get_tok(board: chess.Board) -> torch.Tensor:
        return tokenize_board(board)

    def get_tok_fen(fen: str) -> torch.Tensor:
        t = tok_cache.get(fen)
        if t is None:
            t = tokenize_board(chess.Board(fen))
            if len(tok_cache) > 100000:
                tok_cache.clear()
            tok_cache[fen] = t
        return t

    games: list[dict] = []
    for idx, st in enumerate(initial_states):
        fen = st.get("fen", chess.STARTING_FEN)
        b = chess.Board(fen)
        hist_fens = st.get("history_fens") or [fen]
        hist = deque((get_tok_fen(hf) for hf in hist_fens[-cfg.history :]), maxlen=cfg.history)
        clone_is_w = bool(st["clone_is_white"])
        w_tc = tctrl if clone_is_w else (opp_tctrl if opp_tctrl is not None else tctrl)
        b_tc = (opp_tctrl if opp_tctrl is not None else tctrl) if clone_is_w else tctrl
        games.append(
            {
                "id": idx,
                "clone_is_white": clone_is_w,
                "start_ply": int(st.get("start_ply", b.ply())),
                "board": b,
                "hist": hist,
                "uci_moves": list(st.get("prefix_uci", [])),
                "rollout_moves": [],
                "result": None,
                "termination": None,
                # Timed-mode fields
                "last_to_sq": None,
                "clks_ms": [180000.0, 180000.0],
                "prev_thinks": [[], []],  # history of own think times (sec) per side
                "t_state": [
                    w_tc.init_game_state() if (timed and w_tc is not None) else None,
                    b_tc.init_game_state() if (timed and b_tc is not None) else None,
                ],
                "low_wdl_streak": [0, 0],
                "think_times_clone": [],
                "think_times_opp": [],
                "premoves_clone": 0,
                "premoves_opp": 0,
                "illegal_sampled_moves": 0,
                "total_sampled_moves": 0,
            }
        )

    t0 = time.perf_counter()
    for step in range(max_plies):
        active = [g for g in games if g["result"] is None]
        if not active:
            break

        # Check terminal board states first
        still_active = []
        for g in active:
            b: chess.Board = g["board"]
            if b.is_game_over(claim_draw=True):
                res, term = _board_result_and_term(b)
                g["result"] = res
                g["termination"] = term
            else:
                still_active.append(g)
        if not still_active:
            break

        # Partition active games by which model is to move
        if same_model:
            groups = [(model_a, still_active)]
        else:
            grp_a = [g for g in still_active if (g["board"].turn == chess.WHITE) == g["clone_is_white"]]
            grp_b = [g for g in still_active if (g["board"].turn == chess.WHITE) != g["clone_is_white"]]
            groups = [(model_a, grp_a), (model_b, grp_b)]

        for mdl, grp in groups:
            if not grp:
                continue
            for b_start in range(0, len(grp), batch_size):
                chunk = grp[b_start : b_start + batch_size]
                tok_list = []
                mask_list = []
                se_list = []
                oe_list = []
                temp_list = []

                for g in chunk:
                    b = g["board"]
                    tok_list.append(get_historical_tokens(g["hist"], cfg, 0.0, 0.0, 0.0, 0.0))
                    mask_list.append(get_legal_moves_mask(b, move_to_idx))
                    is_clone_turn = (b.turn == chess.WHITE) == g["clone_is_white"]
                    active_tctrl = tctrl if is_clone_turn else (opp_tctrl if opp_tctrl is not None else tctrl)
                    if timed and active_tctrl is not None:
                        turn_idx = 0 if b.turn == chess.WHITE else 1
                        clk_ms = int(round(g["clks_ms"][turn_idx]))
                        eff_elo, eff_temp = active_tctrl.scale_for_time_trouble(elo, temperature, clk_ms, enabled=True)
                        se_list.append(to_maia_elo(eff_elo, DEFAULT_ELO_OFFSET))
                        oe_list.append(maia_elo_base)
                        temp_list.append(eff_temp)
                    else:
                        se_list.append(maia_elo_base)
                        oe_list.append(maia_elo_base)
                        temp_list.append(temperature)

                toks_t = torch.stack(tok_list, dim=0).to(device, non_blocking=True)
                masks_t = torch.stack(mask_list, dim=0).to(device, non_blocking=True)
                se_t = torch.tensor(se_list, dtype=torch.long, device=device)
                oe_t = torch.tensor(oe_list, dtype=torch.long, device=device)

                logits_move, logits_val = forward_maia3_fast(mdl, toks_t, se_t, oe_t, need_value=timed)
                masked = logits_move.float().masked_fill(~masks_t, float("-inf"))
                temp_arg: float | torch.Tensor = (
                    torch.tensor(temp_list, dtype=torch.float32, device=device) if timed else temperature
                )
                chosen_idxs = _sample_batch_gpu(masked, temp_arg, top_p, generator=torch_gen).cpu().numpy()

                if timed and tctrl is not None and logits_val is not None:
                    probs_all = torch.softmax(masked, dim=-1)
                    top2 = torch.topk(probs_all, k=2, dim=-1).values
                    p1_np = top2[:, 0].cpu().numpy()
                    gap_np = torch.clamp(top2[:, 0] - top2[:, 1], min=0.0).cpu().numpy()
                    log_p = torch.where(probs_all > 1e-12, torch.log(probs_all.clamp_min(1e-12)), torch.zeros_like(probs_all))
                    ent_np = (-(probs_all * log_p).sum(dim=-1)).cpu().numpy()
                    win_np = torch.softmax(logits_val.float(), dim=-1)[:, 2].cpu().numpy()
                else:
                    p1_np = gap_np = ent_np = win_np = None

                for i, g in enumerate(chunk):
                    b = g["board"]
                    turn_idx = 0 if b.turn == chess.WHITE else 1
                    opp_idx = 1 - turn_idx
                    is_clone_turn = (b.turn == chess.WHITE) == g["clone_is_white"]

                    if timed and tctrl is not None and res_cfg is not None and win_np is not None:
                        self_mat = sum(PIECE_VALUES[p.piece_type] for p in b.piece_map().values() if p.color == b.turn)
                        opp_mat = sum(PIECE_VALUES[p.piece_type] for p in b.piece_map().values() if p.color != b.turn)
                        deficit = opp_mat - self_mat
                        cur_ply = b.ply()
                        is_lost = (
                            cur_ply > int(res_cfg["min_ply"])
                            and g["clks_ms"][opp_idx] >= float(res_cfg["min_opponent_clock_ms"])
                            and deficit >= int(res_cfg["min_material_deficit"])
                            and float(win_np[i]) < float(res_cfg["wdl_win_prob_threshold"])
                        )
                        g["low_wdl_streak"][turn_idx] = g["low_wdl_streak"][turn_idx] + 1 if is_lost else 0
                        if g["low_wdl_streak"][turn_idx] >= int(res_cfg["consecutive_moves"]):
                            g["result"] = "0-1" if b.turn == chess.WHITE else "1-0"
                            g["termination"] = "resignation"
                            continue

                    mv_uci = all_moves[int(chosen_idxs[i])]
                    if b.turn == chess.BLACK:
                        mv_uci = mirror_move(mv_uci)
                    mv = chess.Move.from_uci(mv_uci)
                    g["total_sampled_moves"] += 1
                    if mv not in b.legal_moves:
                        g["illegal_sampled_moves"] += 1
                        mv = next(iter(b.legal_moves))

                    active_tctrl = tctrl if is_clone_turn else (opp_tctrl if opp_tctrl is not None else tctrl)
                    if timed and active_tctrl is not None and ent_np is not None and p1_np is not None and gap_np is not None and win_np is not None:
                        clk_ms = g["clks_ms"][turn_idx]
                        opp_clk_ms = g["clks_ms"][opp_idx]
                        is_cap = b.is_capture(mv)
                        is_recap = bool(is_cap and g["last_to_sq"] is not None and mv.to_square == g["last_to_sq"])
                        total_mat = sum(PIECE_VALUES[p.piece_type] for p in b.piece_map().values())
                        own_hist = g["prev_thinks"][turn_idx]
                        opp_hist = g["prev_thinks"][opp_idx]
                        feat = build_think_features(
                            policy_entropy=float(ent_np[i]),
                            top1_prob=float(p1_np[i]),
                            prob_gap=float(gap_np[i]),
                            wdl_win_prob=float(win_np[i]),
                            num_legal_moves=b.legal_moves.count(),
                            ply=b.ply(),
                            in_check=b.is_check(),
                            is_capture=is_cap,
                            is_recapture=is_recap,
                            gives_check=b.gives_check(mv),
                            is_promotion=mv.promotion is not None,
                            total_material=total_mat,
                            self_clk_sec=clk_ms / 1000.0,
                            oppo_clk_sec=opp_clk_ms / 1000.0,
                            base_sec=180.0,
                            inc_sec=0.0,
                            self_prev_think_sec=own_hist[-1] if own_hist else 0.0,
                            oppo_prev_think_sec=opp_hist[-1] if opp_hist else 0.0,
                            self_think_history=own_hist,
                        )
                        think_ms, is_pm = active_tctrl.sample_think_ms(
                            feat, b.ply(), clk_ms, rng, state=g["t_state"][turn_idx]
                        )
                        if clk_ms - think_ms <= 0.0:
                            g["clks_ms"][turn_idx] = 0.0
                            g["result"] = "0-1" if b.turn == chess.WHITE else "1-0"
                            g["termination"] = "timeout"
                            continue
                        g["clks_ms"][turn_idx] -= think_ms
                        think_sec = think_ms / 1000.0
                        own_hist.append(think_sec)
                        if is_clone_turn:
                            g["think_times_clone"].append(think_sec)
                            g["premoves_clone"] += int(is_pm)
                        else:
                            g["think_times_opp"].append(think_sec)
                            g["premoves_opp"] += int(is_pm)

                    g["uci_moves"].append(mv.uci())
                    g["rollout_moves"].append(mv.uci())
                    g["last_to_sq"] = mv.to_square
                    b.push(mv)
                    g["hist"].append(get_tok(b))

        if (step + 1) % 40 == 0:
            done_n = sum(1 for g in games if g["result"] is not None)
            print(f"  [rollout] ply {step + 1}/{max_plies}: {done_n}/{len(games)} finished ({time.perf_counter() - t0:.1f}s)", flush=True)

    for g in games:
        if g["result"] is None:
            g["result"] = "1/2-1/2"
            g["termination"] = "max_plies_draw"

    out = []
    for g in games:
        res = g["result"]
        if res == "1/2-1/2":
            clone_score = 0.5
        elif (res == "1-0") == g["clone_is_white"]:
            clone_score = 1.0
        else:
            clone_score = 0.0
        out.append(
            {
                "id": g["id"],
                "clone_is_white": g["clone_is_white"],
                "start_ply": g["start_ply"],
                "start_fen": initial_states[g["id"]].get("fen", chess.STARTING_FEN),
                "uci_moves": g["uci_moves"],
                "rollout_moves": g["rollout_moves"],
                "plies": g["start_ply"] + len(g["rollout_moves"]),
                "result": res,
                "clone_score": clone_score,
                "termination": g["termination"],
                "think_times_clone": g["think_times_clone"] if timed else None,
                "think_times_opp": g["think_times_opp"] if timed else None,
                "premoves_clone": g["premoves_clone"] if timed else None,
                "premoves_opp": g["premoves_opp"] if timed else None,
                "illegal_sampled_moves": g["illegal_sampled_moves"],
                "total_sampled_moves": g["total_sampled_moves"],
            }
        )
    total_illegal = sum(g["illegal_sampled_moves"] for g in out)
    total_sampled = sum(g["total_sampled_moves"] for g in out)
    if total_sampled > 0 and (total_illegal / total_sampled) > max_illegal_rate:
        raise RuntimeError(
            f"Illegal sampled move rate exceeded {max_illegal_rate * 100:.2f}%: "
            f"{total_illegal}/{total_sampled} ({100.0 * total_illegal / total_sampled:.3f}%)"
        )
    return out


def summarize_rollouts(games: list[dict]) -> dict:
    """Compute match score, termination mix, game length, and 2.Nc3 / 1...g6 opening compliance."""
    scores = np.array([g["clone_score"] for g in games], dtype=np.float64)
    w_scores = np.array([g["clone_score"] for g in games if g["clone_is_white"]], dtype=np.float64)
    b_scores = np.array([g["clone_score"] for g in games if not g["clone_is_white"]], dtype=np.float64)
    plies = np.array([g["plies"] for g in games], dtype=np.float64)
    term_counts = Counter(g["termination"] for g in games)

    # Startpos opening checks (only meaningful when start_ply == 0)
    w_e4 = []
    w_nc3_after_e4 = []
    b_g6_after_e4 = []
    b_g6_after_d4 = []
    b_g6_after_e4_d4 = []

    for g in games:
        if g["start_ply"] != 0:
            continue
        mvs = g["uci_moves"]
        if g["clone_is_white"] and len(mvs) >= 1:
            is_e4 = mvs[0] == "e2e4"
            w_e4.append(1.0 if is_e4 else 0.0)
            if is_e4 and len(mvs) >= 3:
                w_nc3_after_e4.append(1.0 if mvs[2] == "b1c3" else 0.0)
        elif (not g["clone_is_white"]) and len(mvs) >= 2:
            if mvs[0] == "e2e4":
                is_g6 = 1.0 if mvs[1] == "g7g6" else 0.0
                b_g6_after_e4.append(is_g6)
                b_g6_after_e4_d4.append(is_g6)
            elif mvs[0] == "d2d4":
                is_g6 = 1.0 if mvs[1] == "g7g6" else 0.0
                b_g6_after_d4.append(is_g6)
                b_g6_after_e4_d4.append(is_g6)

    def _rate(arr_list: list[float]) -> dict:
        if not arr_list:
            return {"n": 0, "pct": 0.0, "ci95": [0.0, 0.0]}
        a = np.asarray(arr_list, dtype=np.float64)
        return {"n": len(a), "pct": round(float(100.0 * a.mean()), 2), "ci95": _bootstrap_rate_ci(a)}

    total_illegal = sum(int(g.get("illegal_sampled_moves", 0)) for g in games)
    total_sampled = sum(int(g.get("total_sampled_moves", 0)) for g in games)
    illegal_pct = round(100.0 * total_illegal / max(1, total_sampled), 4) if total_sampled > 0 else 0.0

    timed_stats = None
    if games and games[0]["think_times_clone"] is not None:
        clone_flags = sum(1 for g in games if g["termination"] == "timeout" and g["clone_score"] == 0.0)
        opp_flags = sum(1 for g in games if g["termination"] == "timeout" and g["clone_score"] == 1.0)
        clone_resigns = sum(1 for g in games if g["termination"] == "resignation" and g["clone_score"] == 0.0)
        opp_resigns = sum(1 for g in games if g["termination"] == "resignation" and g["clone_score"] == 1.0)
        all_thinks = [t for g in games for t in (g["think_times_clone"] or [])]
        all_opp_thinks = [t for g in games for t in (g.get("think_times_opp") or [])]
        total_pm = sum(int(g["premoves_clone"] or 0) for g in games)
        total_opp_pm = sum(int(g.get("premoves_opp") or 0) for g in games)
        timed_stats = {
            "clone_flag_loss_pct": round(100.0 * clone_flags / len(games), 2),
            "clone_flag_win_pct": round(100.0 * opp_flags / len(games), 2),
            "any_timeout_pct": round(100.0 * term_counts.get("timeout", 0) / len(games), 2),
            "resignation_pct": round(100.0 * term_counts.get("resignation", 0) / len(games), 2),
            "clone_resign_loss_pct": round(100.0 * clone_resigns / len(games), 2),
            "opp_resign_loss_pct": round(100.0 * opp_resigns / len(games), 2),
            "clone_premove_pct": round(100.0 * total_pm / max(1, len(all_thinks)), 2),
            "opp_premove_pct": round(100.0 * total_opp_pm / max(1, len(all_opp_thinks)), 2),
            "clone_median_think_sec": round(float(np.median(all_thinks)), 2) if all_thinks else 0.0,
            "opp_median_think_sec": round(float(np.median(all_opp_thinks)), 2) if all_opp_thinks else 0.0,
        }

    return {
        "n_games": len(games),
        "match_score_pct": round(float(100.0 * scores.mean()), 2),
        "match_score_ci95": _bootstrap_rate_ci(scores),
        "white_score_pct": round(float(100.0 * w_scores.mean()), 2) if len(w_scores) else 0.0,
        "black_score_pct": round(float(100.0 * b_scores.mean()), 2) if len(b_scores) else 0.0,
        "wins": int((scores == 1.0).sum()),
        "draws": int((scores == 0.5).sum()),
        "losses": int((scores == 0.0).sum()),
        "median_plies": round(float(np.median(plies)), 1),
        "mean_plies": round(float(plies.mean()), 1),
        "illegal_sampled_moves": total_illegal,
        "total_sampled_moves": total_sampled,
        "illegal_sampled_pct": illegal_pct,
        "terminations": dict(term_counts),
        "openings": {
            "white_1e4": _rate(w_e4),
            "white_2Nc3_after_1e4": _rate(w_nc3_after_e4),
            "black_1g6_after_1e4": _rate(b_g6_after_e4),
            "black_1g6_after_1d4": _rate(b_g6_after_d4),
            "black_1g6_after_1e4_or_1d4": _rate(b_g6_after_e4_d4),
        },
        "timed": timed_stats,
    }


def load_move11_starts(test_jsonl: Path, num_games: int = 1000) -> list[dict]:
    """Extract unique ply-20 (White move 11) / ply-21 (Black move 11) start states from test.jsonl."""
    by_game: dict[int, dict] = {}
    with test_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = int(r["game_idx"])
            ply = int(r["ply"])
            if gid not in by_game and ply in (20, 21):
                by_game[gid] = {
                    "clone_is_white": r["color"] == "white",
                    "fen": r["fen"],
                    "history_fens": r["history_fens"],
                    "start_ply": ply,
                    "source_game_idx": gid,
                }
    unique_starts = [by_game[k] for k in sorted(by_game)]
    if not unique_starts:
        raise ValueError(f"No ply-20/21 positions found in {test_jsonl}")
    starts = [dict(unique_starts[i % len(unique_starts)]) for i in range(num_games)]
    return starts


def main() -> None:
    parser = argparse.ArgumentParser(description="Batched GPU rollout evaluator & temperature fitter.")
    parser.add_argument("--mode", choices=["temp_fit", "startpos", "control", "move11", "timed"], required=True)
    parser.add_argument("--model", type=str, default="maia3-5m", help="Clone model alias (e.g. maia3-5m, maia3-79m).")
    parser.add_argument("--opponent-model", type=str, default="maia3-5m", help="Opponent model alias (default maia3-5m).")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Clone checkpoint (None = generic base).")
    parser.add_argument("--opponent-checkpoint", type=Path, default=None, help="Opponent checkpoint (None = generic maia3-5m).")
    parser.add_argument("--val-cache", type=Path, default=Path("data/encoded_cache/val_packed.npz"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--think-model", type=Path, default=Path("artifacts/think_time_model.pt"))
    parser.add_argument("--opp-think-model", type=Path, default=None, help="Optional opponent think-time model for --mode timed (pooled opponents).")
    parser.add_argument("--profile", type=Path, default=Path("artifacts/player_profile.json"))
    parser.add_argument("--opp-profile", type=Path, default=None, help="Optional opponent profile JSON for --mode timed.")
    parser.add_argument("--num-games", type=int, default=1000)
    parser.add_argument("--elo", type=int, default=1600)
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-plies", type=int, default=240)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--games-out", type=Path, default=None, help="Optional JSONL to save full rolled-out games for style_fingerprint.")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.mode == "temp_fit":
        assert args.checkpoint is not None, "--checkpoint required for temp_fit"
        res = fit_temperature_on_val(
            args.checkpoint,
            args.val_cache,
            model_alias=args.model,
            device=device,
            batch_size=args.batch_size,
            shipped_temp=args.temperature,
            shipped_top_p=args.top_p,
            local_files_only=args.local_files_only,
        )
        res["run_config"] = build_run_config(
            data_files={"val_cache": args.val_cache},
            seed=args.seed,
            init_checkpoint=args.checkpoint,
            extra={"mode": "temp_fit", "shipped_temp": args.temperature, "shipped_top_p": args.top_p},
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2), flush=True)
        return

    all_moves = get_all_possible_moves()
    move_to_idx = {m: i for i, m in enumerate(all_moves)}

    if args.mode == "control":
        model_a, cfg = load_maia3_model(args.model, None, device, local_files_only=args.local_files_only)
        model_b = None
    else:
        model_a, cfg = load_maia3_model(args.model, args.checkpoint, device, local_files_only=args.local_files_only)
        model_b, _ = load_maia3_model(args.opponent_model, args.opponent_checkpoint, device, local_files_only=args.local_files_only)

    if args.mode == "move11":
        starts = load_move11_starts(args.test_jsonl, num_games=args.num_games)
    else:
        starts = [{"clone_is_white": (i % 2 == 0)} for i in range(args.num_games)]

    tctrl = TimingAssets(args.think_model, args.profile) if args.mode == "timed" else None
    opp_tctrl = (
        TimingAssets(args.opp_think_model, args.opp_profile)
        if args.mode == "timed" and args.opp_think_model is not None
        else None
    )
    t0 = time.perf_counter()
    games = run_batched_games(
        model_a,
        model_b,
        cfg,
        all_moves,
        move_to_idx,
        initial_states=starts,
        device=device,
        elo=args.elo,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size,
        max_plies=args.max_plies,
        seed=args.seed,
        timed=(args.mode == "timed"),
        tctrl=tctrl,
        opp_tctrl=opp_tctrl,
    )
    elapsed = round(time.perf_counter() - t0, 1)
    summary = {
        "mode": args.mode,
        "checkpoint": relativize_path_str(args.checkpoint) if args.checkpoint else "generic_maia3_5m",
        "opponent": relativize_path_str(args.opponent_checkpoint) if args.opponent_checkpoint else "generic_maia3_5m",
        "think_model": relativize_path_str(args.think_model) if args.mode == "timed" else None,
        "opp_think_model": relativize_path_str(args.opp_think_model) if (args.mode == "timed" and args.opp_think_model) else None,
        "elo": args.elo,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
        "wall_sec": elapsed,
        **summarize_rollouts(games),
        "run_config": build_run_config(
            data_files={"test_jsonl": args.test_jsonl if args.mode == "move11" else None},
            seed=args.seed,
            init_checkpoint=args.checkpoint if args.checkpoint else "generic_maia3_5m",
            extra={
                "mode": args.mode,
                "num_games": args.num_games,
                "elo": args.elo,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "think_model": args.think_model if args.mode == "timed" else None,
                "opp_think_model": args.opp_think_model if args.mode == "timed" else None,
            },
        ),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if args.games_out is not None:
        args.games_out.parent.mkdir(parents=True, exist_ok=True)
        with args.games_out.open("w", encoding="utf-8") as f:
            for g in games:
                f.write(json.dumps(g) + "\n")

    print(
        f"[{args.mode}] {len(games)} games in {elapsed:.1f}s | score={summary['match_score_pct']:.2f}% {summary['match_score_ci95']} | "
        f"2.Nc3={summary['openings']['white_2Nc3_after_1e4']['pct']:.1f}% | 1...g6={summary['openings']['black_1g6_after_1e4_or_1d4']['pct']:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
