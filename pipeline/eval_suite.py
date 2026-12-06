#!/usr/bin/env python3
"""Unified Round 6 Step 3 / Round 9 Step 8 evaluator across all training arms with paired game-level bootstrap CIs."""

from __future__ import annotations

import argparse
import importlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import chess
import numpy as np
import torch
import torch.nn as nn
from maia3.utils import get_all_possible_moves

from pipeline.common import DEFAULT_ELO_OFFSET, MAX_MAIA_ELO, build_run_config, relativize_path_str

_ft = importlib.import_module("pipeline.03_finetune_maia3")
PackedBatchLoader = _ft.PackedBatchLoader
PackedMaia3Dataset = _ft.PackedMaia3Dataset
forward_maia3_fast = _ft.forward_maia3_fast
load_jsonl = _ft.load_jsonl
unpack_batch_tensors = _ft.unpack_batch_tensors

MOVE_BUCKETS = [
    ("1-5", 1, 5),
    ("6-10", 6, 10),
    ("11-15", 11, 15),
    ("16-20", 16, 20),
    ("21-30", 21, 30),
    ("31-40", 31, 40),
    ("41+", 41, 9999),
]

THINK_TIME_BUCKETS: list[tuple[str, float, float]] = [
    ("<=0.2s", -1e9, 0.2),
    ("0.2-1s", 0.2, 1.0),
    ("1-3s", 1.0, 3.0),
    ("3-8s", 3.0, 8.0),
    (">8s", 8.0, 1e9),
]

OWN_CLOCK_BUCKETS: list[tuple[str, float, float]] = [
    (">60s", 60.0, 1e9),
    ("30-60s", 30.0, 60.0),
    ("15-30s", 15.0, 30.0),
    ("5-15s", 5.0, 15.0),
    ("<5s", -1e9, 5.0),
]

NON_PAWN_MATERIAL = {"N": 3, "B": 3, "R": 5, "Q": 9}
ENDGAME_NPM_THRESHOLD = 13
SEEN_MIN_TRAIN_COUNT = 5

SLICE_DEFINITIONS: dict[str, str] = {
    "scope": "All standard slices are restricted to headline test positions (excluding White moves 1-10 of non-2.Nc3 games).",
    "phase": (
        "opening = moves 1-10 (ply < 20); "
        f"endgame = moves 11+ with no queens on board OR both sides' non-pawn material <= {ENDGAME_NPM_THRESHOLD} (N=3, B=3, R=5, Q=9); "
        "middlegame = all remaining moves 11+."
    ),
    "think_time": "Player think time on clock-valid moves (is_clock_valid=True): <=0.2s, (0.2,1]s, (1,3]s, (3,8]s, >8s.",
    "own_clock": "Player remaining clock on clock-valid moves (is_clock_valid=True): >60s, (30,60]s, (15,30]s, (5,15]s, <=5s.",
    "color": "Player side to move on headline positions: white, black.",
    "familiarity": (
        f"Canonical 4-field FEN (piece placement + turn + castling + en passant) occurrence count in train_jsonl: "
        f"seen_ge5 (>= {SEEN_MIN_TRAIN_COUNT} occurrences in train) vs. novel_lt5 (< {SEEN_MIN_TRAIN_COUNT} occurrences in train)."
    ),
}


def canonical_position_key(fen: str) -> str:
    """Return 4-field canonical FEN (ignores halfmove/fullmove clocks) for seen-vs-novel lookup."""
    parts = fen.split()
    return " ".join(parts[:4]) if len(parts) >= 4 else fen


def classify_phase(fen: str, move_num: int) -> str:
    """Classify position into opening / middlegame / endgame using material rules."""
    if move_num <= 10:
        return "opening"
    placement = fen.split()[0]
    w_npm = 0
    b_npm = 0
    has_queen = False
    for ch in placement:
        if ch == "Q" or ch == "q":
            has_queen = True
        up = ch.upper()
        val = NON_PAWN_MATERIAL.get(up)
        if val is not None:
            if ch.isupper():
                w_npm += val
            else:
                b_npm += val
    if (not has_queen) or (w_npm <= ENDGAME_NPM_THRESHOLD and b_npm <= ENDGAME_NPM_THRESHOLD):
        return "endgame"
    return "middlegame"


def count_train_positions(train_jsonl: Path | None) -> Counter[str] | None:
    """Count canonical 4-field FEN occurrences across train_jsonl."""
    if train_jsonl is None or not train_jsonl.exists():
        return None
    counts: Counter[str] = Counter()
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            fen = row.get("fen")
            if fen:
                counts[canonical_position_key(fen)] += 1
    return counts


def annotate_test_rows(
    test_rows: list[dict],
    *,
    train_pos_counts: Counter[str] | dict[str, int] | None = None,
) -> list[dict]:
    """Identify White move-2 SAN, headline mask, material phase, clock/think metadata, and train familiarity."""
    white_m2: dict[int, str | None] = {}
    for r in test_rows:
        if r["color"] == "white" and int(r["ply"]) == 2:
            b = chess.Board(r["fen"])
            mv = chess.Move.from_uci(r["move_uci"])
            white_m2[int(r["game_idx"])] = b.san(mv).rstrip("+#")

    meta = []
    for r in test_rows:
        gidx = int(r["game_idx"])
        ply = int(r["ply"])
        move_num = ply // 2 + 1
        color = r["color"]
        wm2 = white_m2.get(gidx)
        is_off_rep_w1_10 = color == "white" and move_num <= 10 and wm2 != "Nc3"
        fen = r["fen"]
        train_cnt = (
            int(train_pos_counts.get(canonical_position_key(fen), 0))
            if train_pos_counts is not None
            else None
        )
        meta.append(
            {
                "game_idx": gidx,
                "ply": ply,
                "move_num": move_num,
                "color": color,
                "white_move2_san": wm2,
                "in_headline": not is_off_rep_w1_10,
                "phase": classify_phase(fen, move_num),
                "is_clock_valid": bool(r.get("is_clock_valid", False)),
                "think_time_sec": float(r["think_time_sec"]) if r.get("think_time_sec") is not None else None,
                "self_clk_sec": float(r["self_clk_sec"]) if r.get("self_clk_sec") is not None else None,
                "train_seen_count": train_cnt,
            }
        )
    return meta


@torch.no_grad()
def predict_per_row(
    model: nn.Module,
    test_ds: PackedMaia3Dataset,
    device: str,
    *,
    batch_size: int = 512,
    elo_offset: int = DEFAULT_ELO_OFFSET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return per-row (nll, top1_hit, top3_hit, wdl_win_prob) arrays in FP32 over test_ds."""
    model.eval()
    unpack_dims = (test_ds.token_dim, test_ds.bit_dim, test_ds.mask_dim)
    loader = PackedBatchLoader(test_ds, batch_size=batch_size, shuffle=False)
    ce = nn.CrossEntropyLoss(reduction="none")

    nlls, t1s, t3s, win_ps = [], [], [], []
    for tok_in, mask_in, mv_idxs, raw_se, raw_oe, _ in loader:
        se = torch.clamp(raw_se + int(elo_offset), 0, MAX_MAIA_ELO).to(device, non_blocking=True)
        oe = torch.clamp(raw_oe + int(elo_offset), 0, MAX_MAIA_ELO).to(device, non_blocking=True)
        tok_in = tok_in.to(device, non_blocking=True)
        mask_in = mask_in.to(device, non_blocking=True)
        tokens, masks = unpack_batch_tensors(tok_in, mask_in, *unpack_dims)
        mv_idxs = mv_idxs.to(device, non_blocking=True)
        logits_move, logits_val = forward_maia3_fast(model, tokens, se, oe, need_value=True)
        assert logits_val is not None
        masked = logits_move.float().masked_fill(~masks, -1e9)
        nll = ce(masked, mv_idxs)
        preds3 = masked.topk(3, dim=-1).indices
        t1 = (preds3[:, 0] == mv_idxs).to(torch.float32)
        t3 = (preds3 == mv_idxs.unsqueeze(1)).any(dim=1).to(torch.float32)
        win_p = torch.softmax(logits_val.float(), dim=-1)[:, 2]
        nlls.append(nll.cpu().numpy())
        t1s.append(t1.cpu().numpy())
        t3s.append(t3.cpu().numpy())
        win_ps.append(win_p.cpu().numpy())

    return np.concatenate(nlls), np.concatenate(t1s), np.concatenate(t3s), np.concatenate(win_ps)


def compute_wdl_drift(
    win_p: np.ndarray,
    gen_win_p: np.ndarray,
    mask: np.ndarray,
    *,
    resign_threshold: float = 0.03,
) -> dict[str, float]:
    """Measure WDL win-probability drift vs base Maia-3 (monitors ThinkTimeMLP & resignation stability)."""
    n = int(mask.sum())
    if n == 0:
        return {
            "n": 0,
            "mean_abs_diff": 0.0,
            "p95_abs_diff": 0.0,
            "max_abs_diff": 0.0,
            "pearson_r": 1.0,
            "arm_lt03_pct": 0.0,
            "generic_lt03_pct": 0.0,
            "lt03_disagree_pct": 0.0,
        }
    a = win_p[mask].astype(np.float64)
    g = gen_win_p[mask].astype(np.float64)
    diff = np.abs(a - g)
    a_std = float(np.std(a))
    g_std = float(np.std(g))
    if a_std > 1e-12 and g_std > 1e-12:
        r = float(np.corrcoef(a, g)[0, 1])
    else:
        r = 1.0 if float(diff.max()) < 1e-9 else 0.0
    a_low = a < resign_threshold
    g_low = g < resign_threshold
    return {
        "n": n,
        "mean_abs_diff": round(float(diff.mean()), 5),
        "p95_abs_diff": round(float(np.percentile(diff, 95)), 5),
        "max_abs_diff": round(float(diff.max()), 5),
        "pearson_r": round(r, 6),
        "arm_lt03_pct": round(float(100.0 * a_low.mean()), 2),
        "generic_lt03_pct": round(float(100.0 * g_low.mean()), 2),
        "lt03_disagree_pct": round(float(100.0 * (a_low != g_low).mean()), 2),
    }


def _agg_mask(nll: np.ndarray, t1: np.ndarray, t3: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "nll": 0.0, "top1": 0.0, "top3": 0.0}
    return {
        "n": n,
        "nll": round(float(nll[mask].mean()), 4),
        "top1": round(float(100.0 * t1[mask].mean()), 2),
        "top3": round(float(100.0 * t3[mask].mean()), 2),
    }


def _bootstrap_game_ci(
    game_ids: np.ndarray,
    mask: np.ndarray,
    nll: np.ndarray,
    t1: np.ndarray,
    t3: np.ndarray,
    gen_nll: np.ndarray,
    gen_t1: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap over games for (top1, top3, nll) and paired gains over baseline."""
    g_map: dict[int, list[int]] = defaultdict(list)
    for idx in np.flatnonzero(mask):
        g_map[int(game_ids[idx])].append(int(idx))

    groups = list(g_map.values())
    n_games = len(groups)
    if n_games == 0:
        return {
            "n_games": 0,
            "top1_ci95": [0.0, 0.0],
            "top3_ci95": [0.0, 0.0],
            "nll_ci95": [0.0, 0.0],
            "gain_top1": 0.0,
            "gain_top1_ci95": [0.0, 0.0],
            "gain_nll": 0.0,
            "gain_nll_ci95": [0.0, 0.0],
        }

    g_counts = np.array([len(g) for g in groups], dtype=np.float64)
    g_nll = np.array([float(nll[g].sum()) for g in groups], dtype=np.float64)
    g_t1 = np.array([float(t1[g].sum()) for g in groups], dtype=np.float64)
    g_t3 = np.array([float(t3[g].sum()) for g in groups], dtype=np.float64)
    g_gnll = np.array([float(gen_nll[g].sum()) for g in groups], dtype=np.float64)
    g_gt1 = np.array([float(gen_t1[g].sum()) for g in groups], dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n_games, size=(n_boot, n_games))
    denom = g_counts[idx_mat].sum(axis=1)
    boot_nll = g_nll[idx_mat].sum(axis=1) / denom
    boot_t1 = 100.0 * g_t1[idx_mat].sum(axis=1) / denom
    boot_t3 = 100.0 * g_t3[idx_mat].sum(axis=1) / denom
    boot_d_t1 = 100.0 * (g_t1[idx_mat].sum(axis=1) - g_gt1[idx_mat].sum(axis=1)) / denom
    boot_d_nll = (g_nll[idx_mat].sum(axis=1) - g_gnll[idx_mat].sum(axis=1)) / denom

    def ci(arr: np.ndarray, digits: int) -> list[float]:
        return [round(float(np.percentile(arr, 2.5)), digits), round(float(np.percentile(arr, 97.5)), digits)]

    return {
        "n_games": n_games,
        "top1_ci95": ci(boot_t1, 2),
        "top3_ci95": ci(boot_t3, 2),
        "nll_ci95": ci(boot_nll, 4),
        "gain_top1": round(float(100.0 * (t1[mask].mean() - gen_t1[mask].mean())), 2),
        "gain_top1_ci95": ci(boot_d_t1, 2),
        "gain_nll": round(float(nll[mask].mean() - gen_nll[mask].mean()), 4),
        "gain_nll_ci95": ci(boot_d_nll, 4),
    }


def build_standard_slice_masks(meta: list[dict]) -> dict[str, list[tuple[str, np.ndarray]]]:
    """Return ordered (slice_name, boolean_mask) pairs for all 5 Round 9 Step 8 slice groups."""
    in_hl = np.array([m["in_headline"] for m in meta], dtype=bool)
    phases = np.array([m["phase"] for m in meta])
    colors = np.array([m["color"] for m in meta])
    clk_valid = np.array([m["is_clock_valid"] for m in meta], dtype=bool)
    thinks = np.array([m["think_time_sec"] if m["think_time_sec"] is not None else np.nan for m in meta], dtype=np.float64)
    clks = np.array([m["self_clk_sec"] if m["self_clk_sec"] is not None else np.nan for m in meta], dtype=np.float64)

    groups: dict[str, list[tuple[str, np.ndarray]]] = {
        "phase": [
            ("opening", in_hl & (phases == "opening")),
            ("middlegame", in_hl & (phases == "middlegame")),
            ("endgame", in_hl & (phases == "endgame")),
        ],
        "think_time": [
            (label, in_hl & clk_valid & np.isfinite(thinks) & (thinks > lo) & (thinks <= hi))
            for label, lo, hi in THINK_TIME_BUCKETS
        ],
        "own_clock": [
            (label, in_hl & clk_valid & np.isfinite(clks) & (clks > lo) & (clks <= hi))
            for label, lo, hi in OWN_CLOCK_BUCKETS
        ],
        "color": [
            ("white", in_hl & (colors == "white")),
            ("black", in_hl & (colors == "black")),
        ],
    }

    has_fam = any(m["train_seen_count"] is not None for m in meta)
    if has_fam:
        cnts = np.array([m["train_seen_count"] if m["train_seen_count"] is not None else -1 for m in meta], dtype=np.int32)
        groups["familiarity"] = [
            ("seen_ge5", in_hl & (cnts >= SEEN_MIN_TRAIN_COUNT)),
            ("novel_lt5", in_hl & (cnts >= 0) & (cnts < SEEN_MIN_TRAIN_COUNT)),
        ]
    return groups


def compute_standard_slices(
    meta: list[dict],
    nll: np.ndarray,
    t1: np.ndarray,
    t3: np.ndarray,
    gen_nll: np.ndarray,
    gen_t1: np.ndarray,
    gen_t3: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute arm & generic metrics with game-clustered 95% CIs across all Round 9 Step 8 standard slices."""
    game_ids = np.array([m["game_idx"] for m in meta], dtype=np.int32)
    mask_groups = build_standard_slice_masks(meta)
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for gname, pairs in mask_groups.items():
        g_out: dict[str, dict[str, Any]] = {}
        for sname, m in pairs:
            arm_m = _agg_mask(nll, t1, t3, m)
            gen_m = _agg_mask(gen_nll, gen_t1, gen_t3, m)
            arm_ci = _bootstrap_game_ci(game_ids, m, nll, t1, t3, gen_nll, gen_t1, n_boot=n_boot, seed=seed)
            gen_ci = _bootstrap_game_ci(game_ids, m, gen_nll, gen_t1, gen_t3, gen_nll, gen_t1, n_boot=n_boot, seed=seed)
            g_out[sname] = {
                "n": arm_m["n"],
                "n_games": arm_ci["n_games"],
                "arm_top1": arm_m["top1"],
                "arm_top1_ci95": arm_ci["top1_ci95"],
                "arm_nll": arm_m["nll"],
                "arm_nll_ci95": arm_ci["nll_ci95"],
                "generic_top1": gen_m["top1"],
                "generic_top1_ci95": gen_ci["top1_ci95"],
                "generic_nll": gen_m["nll"],
                "generic_nll_ci95": gen_ci["nll_ci95"],
                "gain_top1": arm_ci["gain_top1"],
                "gain_top1_ci95": arm_ci["gain_top1_ci95"],
                "gain_nll": arm_ci["gain_nll"],
                "gain_nll_ci95": arm_ci["gain_nll_ci95"],
            }
        out[gname] = g_out
    return out


def evaluate_arm_report(
    *,
    arm_name: str,
    checkpoint_path: Path | None,
    test_jsonl: Path,
    test_cache: Path,
    generic_cache: Path,
    out_json: Path,
    preds_out: Path | None = None,
    eval_split: str = "test",
    model_alias: str = "maia3-5m",
    device: str = "cpu",
    batch_size: int = 512,
    local_files_only: bool = False,
    train_jsonl: Path | None = Path("data/train.jsonl"),
    train_pos_counts: Counter[str] | dict[str, int] | None = None,
    from_preds: Path | None = None,
    preserve_train_info: bool = True,
) -> dict:
    from importlib import import_module

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ft = import_module("pipeline.03_finetune_maia3")
    all_moves = get_all_possible_moves()
    move_to_idx = {m: i for i, m in enumerate(all_moves)}

    test_rows = load_jsonl(test_jsonl)
    pos_counts = train_pos_counts if train_pos_counts is not None else count_train_positions(train_jsonl)
    meta = annotate_test_rows(test_rows, train_pos_counts=pos_counts)

    test_ds = None
    if not generic_cache.exists() or (from_preds is None and checkpoint_path is not None):
        test_ds = (
            PackedMaia3Dataset.load(test_cache)
            if test_cache.exists()
            else PackedMaia3Dataset.from_jsonl(
                test_jsonl,
                ft.load_maia3_model("maia3-5m", None, "cpu", local_files_only=local_files_only)[1],
                move_to_idx,
                "test",
            )
        )
        assert len(meta) == len(test_ds), f"Row count mismatch: meta={len(meta)} ds={len(test_ds)}"

    if generic_cache.exists():
        with np.load(generic_cache) as z:
            gen_nll, gen_t1, gen_t3 = z["nll"], z["t1"], z["t3"]
            gen_win_p = z["win_p"] if "win_p" in z.files else None
    else:
        assert test_ds is not None
        gen_model, _ = ft.load_maia3_model("maia3-5m", None, device, local_files_only=local_files_only)
        gen_nll, gen_t1, gen_t3, gen_win_p = predict_per_row(gen_model, test_ds, device, batch_size=batch_size)
        generic_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(generic_cache, nll=gen_nll, t1=gen_t1, t3=gen_t3, win_p=gen_win_p)

    if from_preds is not None and from_preds.exists():
        with np.load(from_preds) as zp:
            nll, t1, t3 = zp["nll"], zp["t1"], zp["t3"]
            win_p = zp["win_p"] if "win_p" in zp.files else None
    elif checkpoint_path is None:
        nll, t1, t3, win_p = gen_nll, gen_t1, gen_t3, gen_win_p
    else:
        assert test_ds is not None
        model, _ = ft.load_maia3_model(model_alias, checkpoint_path, device, local_files_only=local_files_only)
        nll, t1, t3, win_p = predict_per_row(model, test_ds, device, batch_size=batch_size)

    assert len(meta) == len(nll) == len(gen_nll)

    game_ids = np.array([m["game_idx"] for m in meta], dtype=np.int32)
    move_nums = np.array([m["move_num"] for m in meta], dtype=np.int32)
    colors = np.array([m["color"] for m in meta])
    in_headline = np.array([m["in_headline"] for m in meta], dtype=bool)
    all_mask = np.ones(len(meta), dtype=bool)
    wm2_nc3 = np.array([m["white_move2_san"] == "Nc3" for m in meta], dtype=bool)

    headline = _agg_mask(nll, t1, t3, in_headline)
    headline_gen = _agg_mask(gen_nll, gen_t1, gen_t3, in_headline)
    all_moves_m = _agg_mask(nll, t1, t3, all_mask)
    all_moves_gen = _agg_mask(gen_nll, gen_t1, gen_t3, all_mask)

    move_table = []
    for label, lo, hi in MOVE_BUCKETS:
        m = in_headline & (move_nums >= lo) & (move_nums <= hi)
        a_s = _agg_mask(nll, t1, t3, m)
        g_s = _agg_mask(gen_nll, gen_t1, gen_t3, m)
        move_table.append(
            {
                "bucket": label,
                "n": a_s["n"],
                "arm_top1": a_s["top1"],
                "generic_top1": g_s["top1"],
                "delta_top1": round(a_s["top1"] - g_s["top1"], 2),
                "arm_nll": a_s["nll"],
                "generic_nll": g_s["nll"],
                "delta_nll": round(a_s["nll"] - g_s["nll"], 4),
            }
        )

    m11_mask = in_headline & (move_nums >= 11)
    m11_arm = _agg_mask(nll, t1, t3, m11_mask)
    m11_gen = _agg_mask(gen_nll, gen_t1, gen_t3, m11_mask)
    m11_ci = _bootstrap_game_ci(game_ids, m11_mask, nll, t1, t3, gen_nll, gen_t1)

    w_nc3_1_10_mask = (colors == "white") & (move_nums <= 10) & wm2_nc3
    b_1_10_mask = (colors == "black") & (move_nums <= 10)
    w_nc3_games = len({int(game_ids[i]) for i in np.flatnonzero(w_nc3_1_10_mask)})
    b_games = len({int(game_ids[i]) for i in np.flatnonzero(b_1_10_mask)})

    wdl_drift = (
        compute_wdl_drift(win_p, gen_win_p, in_headline)
        if (win_p is not None and gen_win_p is not None)
        else None
    )

    standard_slices = compute_standard_slices(meta, nll, t1, t3, gen_nll, gen_t1, gen_t3)

    prior_train_info = None
    prior_run_config = None
    if preserve_train_info and out_json.exists():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
            prior_train_info = prev.get("train_info")
            prior_run_config = prev.get("run_config")
        except Exception:
            pass

    eval_run_config = build_run_config(
        data_files={
            "train_jsonl": train_jsonl if (train_jsonl is not None and train_jsonl.exists()) else None,
            "test_jsonl": test_jsonl,
            "test_cache": test_cache if test_cache.exists() else None,
        },
        seed=42,
        init_checkpoint=checkpoint_path if checkpoint_path else "generic_maia3_5m",
        extra={"arm": arm_name, "elo_offset": DEFAULT_ELO_OFFSET},
    )

    report: dict[str, Any] = {
        "arm": arm_name,
        "eval_split": eval_split,
        "checkpoint": relativize_path_str(checkpoint_path) if checkpoint_path else "generic_maia3_5m",
        "headline": headline,
        "headline_generic": headline_gen,
        "headline_ci": _bootstrap_game_ci(game_ids, in_headline, nll, t1, t3, gen_nll, gen_t1),
        "all_moves": all_moves_m,
        "all_moves_generic": all_moves_gen,
        "moves_11_plus": m11_arm,
        "moves_11_plus_generic": m11_gen,
        "moves_11_plus_ci": m11_ci,
        "per_move_table": move_table,
        "opening_slices": {
            "white_nc3_moves_1_10": {"n_games": w_nc3_games, **_agg_mask(nll, t1, t3, w_nc3_1_10_mask)},
            "white_nc3_moves_1_10_generic": _agg_mask(gen_nll, gen_t1, gen_t3, w_nc3_1_10_mask),
            "black_moves_1_10": {"n_games": b_games, **_agg_mask(nll, t1, t3, b_1_10_mask)},
            "black_moves_1_10_generic": _agg_mask(gen_nll, gen_t1, gen_t3, b_1_10_mask),
        },
        "slice_definitions": SLICE_DEFINITIONS,
        "standard_slices": standard_slices,
        "wdl_drift": wdl_drift,
        "eval_run_config": eval_run_config,
    }
    if prior_run_config is not None:
        report["run_config"] = prior_run_config
    if prior_train_info is not None:
        report["train_info"] = prior_train_info

    out_json.parent.mkdir(parents=True, exist_ok=True)
    preds_path = preds_out if preds_out is not None else (out_json.parent / f"preds_{arm_name}.npz")
    preds_path.parent.mkdir(parents=True, exist_ok=True)
    preds_arrays: dict[str, np.ndarray] = {"nll": nll, "t1": t1, "t3": t3}
    if win_p is not None:
        preds_arrays["win_p"] = win_p
    np.savez(preds_path, **preds_arrays)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    wdl_str = (
        f" | wdl_drift={wdl_drift['mean_abs_diff']:.4f} (lt03_disagree={wdl_drift['lt03_disagree_pct']:.2f}%)"
        if wdl_drift is not None
        else ""
    )
    fam = standard_slices.get("familiarity", {})
    nov_str = (
        f" | novel_lt5={fam['novel_lt5']['arm_top1']:.2f}% ({fam['novel_lt5']['gain_top1']:+.2f}pp)"
        if "novel_lt5" in fam
        else ""
    )
    print(
        f"[{arm_name}] headline: n={headline['n']:,} top1={headline['top1']:.2f}% "
        f"(95% CI {report['headline_ci']['top1_ci95']}) | nll={headline['nll']:.4f} | "
        f"gain vs generic: {report['headline_ci']['gain_top1']:+.2f}pp {report['headline_ci']['gain_top1_ci95']} | "
        f"moves11+ gain: {m11_ci['gain_top1']:+.2f}pp {m11_ci['gain_top1_ci95']}{nov_str}{wdl_str}",
        flush=True,
    )
    return report


def compare_arms(
    preds_a: Path,
    preds_b: Path,
    test_jsonl: Path,
    *,
    train_jsonl: Path | None = Path("data/train.jsonl"),
    train_pos_counts: Counter[str] | dict[str, int] | None = None,
    eval_split: str = "test",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired game-level bootstrap comparison of arm A minus arm B on headline, moves 11+, and all standard slices."""
    with np.load(preds_a) as za, np.load(preds_b) as zb:
        nll_a, t1_a, t3_a = za["nll"], za["t1"], za["t3"]
        nll_b, t1_b = zb["nll"], zb["t1"]
    test_rows = load_jsonl(test_jsonl)
    pos_counts = train_pos_counts if train_pos_counts is not None else count_train_positions(train_jsonl)
    meta = annotate_test_rows(test_rows, train_pos_counts=pos_counts)
    assert len(meta) == len(nll_a) == len(nll_b)

    game_ids = np.array([m["game_idx"] for m in meta], dtype=np.int32)
    move_nums = np.array([m["move_num"] for m in meta], dtype=np.int32)
    in_headline = np.array([m["in_headline"] for m in meta], dtype=bool)
    m11_mask = in_headline & (move_nums >= 11)

    hl = _bootstrap_game_ci(game_ids, in_headline, nll_a, t1_a, t3_a, nll_b, t1_b, n_boot=n_boot, seed=seed)
    m11 = _bootstrap_game_ci(game_ids, m11_mask, nll_a, t1_a, t3_a, nll_b, t1_b, n_boot=n_boot, seed=seed)

    mask_groups = build_standard_slice_masks(meta)
    paired_slices: dict[str, dict[str, dict[str, Any]]] = {}
    for gname, pairs in mask_groups.items():
        g_out: dict[str, dict[str, Any]] = {}
        for sname, m in pairs:
            sc = _bootstrap_game_ci(game_ids, m, nll_a, t1_a, t3_a, nll_b, t1_b, n_boot=n_boot, seed=seed)
            g_out[sname] = {
                "n": int(m.sum()),
                "n_games": sc["n_games"],
                "diff_top1": sc["gain_top1"],
                "diff_top1_ci95": sc["gain_top1_ci95"],
                "diff_nll": sc["gain_nll"],
                "diff_nll_ci95": sc["gain_nll_ci95"],
            }
        paired_slices[gname] = g_out

    return {
        "arm_a": preds_a.stem.removeprefix("val_preds_").removeprefix("preds_"),
        "arm_b": preds_b.stem.removeprefix("val_preds_").removeprefix("preds_"),
        "eval_split": eval_split,
        "headline": {
            "diff_top1": hl["gain_top1"],
            "diff_top1_ci95": hl["gain_top1_ci95"],
            "diff_nll": hl["gain_nll"],
            "diff_nll_ci95": hl["gain_nll_ci95"],
        },
        "moves_11_plus": {
            "diff_top1": m11["gain_top1"],
            "diff_top1_ci95": m11["gain_top1_ci95"],
            "diff_nll": m11["gain_nll"],
            "diff_nll_ci95": m11["gain_nll_ci95"],
        },
        "standard_slices": paired_slices,
    }


def _resolve_preds_path(spec: str, artifacts_dir: Path) -> Path:
    p = Path(spec)
    if p.exists():
        return p
    return artifacts_dir / f"preds_{spec}.npz"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round 6 Step 3 / Round 9 Step 8 unified test evaluation or paired comparison.")
    parser.add_argument("--arm", type=str, default=None)
    parser.add_argument("--model", type=str, default="maia3-5m", help="Maia-3 model alias for loading --checkpoint (e.g. maia3-5m, maia3-23m, maia3-79m).")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--from-preds", type=Path, default=None, help="Reuse cached preds_<arm>.npz to recompute slices without model forward pass.")
    parser.add_argument("--compare", nargs=2, metavar=("ARM_A", "ARM_B"), default=None, help="Paired bootstrap comparison (A minus B) using arm names or preds_*.npz paths.")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Dataset split to evaluate (use 'val' for candidate selection, 'test' only for locked final reporting).")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=None)
    parser.add_argument("--test-cache", type=Path, default=None)
    parser.add_argument("--generic-cache", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--preds-out", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--no-preserve-train-info", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    split_jsonl = args.test_jsonl or (Path("data/val.jsonl") if args.split == "val" else Path("data/test.jsonl"))
    split_cache = args.test_cache or (Path("data/encoded_cache/val_packed.npz") if args.split == "val" else Path("data/encoded_cache/test_packed.npz"))
    split_generic = args.generic_cache or (Path("data/encoded_cache/generic_val_preds.npz") if args.split == "val" else Path("data/encoded_cache/generic_test_preds.npz"))

    if args.compare is not None:
        prefix = "val_preds_" if args.split == "val" else "preds_"
        pa = Path(args.compare[0]) if Path(args.compare[0]).exists() else (args.artifacts_dir / f"{prefix}{args.compare[0]}.npz")
        pb = Path(args.compare[1]) if Path(args.compare[1]).exists() else (args.artifacts_dir / f"{prefix}{args.compare[1]}.npz")
        res = compare_arms(pa, pb, split_jsonl, train_jsonl=args.train_jsonl, eval_split=args.split)
        text = json.dumps(res, indent=2) + "\n"
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(text, encoding="utf-8")
        print(text, end="", flush=True)
        return

    if not args.arm:
        parser.error("either --arm or --compare must be specified")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    default_out = (args.artifacts_dir / f"val_eval_{args.arm}.json") if args.split == "val" else (args.artifacts_dir / f"eval_{args.arm}.json")
    default_preds = (args.artifacts_dir / f"val_preds_{args.arm}.npz") if args.split == "val" else (args.artifacts_dir / f"preds_{args.arm}.npz")
    out_json = args.out_json or default_out
    preds_out = args.preds_out or default_preds
    evaluate_arm_report(
        arm_name=args.arm,
        checkpoint_path=args.checkpoint,
        test_jsonl=split_jsonl,
        test_cache=split_cache,
        generic_cache=split_generic,
        out_json=out_json,
        preds_out=preds_out,
        eval_split=args.split,
        model_alias=args.model,
        device=device,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
        train_jsonl=args.train_jsonl,
        from_preds=args.from_preds,
        preserve_train_info=not args.no_preserve_train_info,
    )


if __name__ == "__main__":
    main()
