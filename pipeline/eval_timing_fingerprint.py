#!/usr/bin/env python3
"""Healey-inspired Timing Fingerprinter Turing Test (evaluation-only).

Trains a sequence classifier strictly on per-move think-time sequences (no moves, no board)
to distinguish the player's real 3+0 games from their Chess.com opponents' 3+0 games on a
strict chronological split (matching data/eda_summary.json), then scores the clone's
timed 3+0 rollouts from pipeline/eval_rollouts.py --mode timed.

Both real and simulated think times are quantized to 0.1s Chess.com clock ticks so the
classifier cannot exploit floating-point precision differences.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import chess.pgn
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from pipeline.common import build_run_config, relativize_path_str

from pipeline.clocks import compute_think_time, parse_time_control

MAX_MOVES = 80
FEAT_DIM = 7


def _parse_utc_iso(headers: chess.pgn.Headers) -> str:
    d = headers.get("UTCDate") or headers.get("Date") or "2020.01.01"
    t = headers.get("UTCTime") or headers.get("StartTime") or "00:00:00"
    try:
        dt = datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return "2020-01-01T00:00:00Z"


def encode_timing_sequence(
    thinks_sec: list[float],
    *,
    is_white: bool,
    base_sec: float = 180.0,
    max_moves: int = MAX_MOVES,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert a side's think-time sequence (quantized to 0.1s ticks) into ([T, 7], [T] mask)."""
    arr = np.zeros((max_moves, FEAT_DIM), dtype=np.float32)
    mask = np.zeros((max_moves,), dtype=np.float32)
    clk = float(base_sec)
    prev_log = 0.0
    n = min(len(thinks_sec), max_moves)

    for i in range(n):
        # Quantize to 0.1s Chess.com clock resolution to prevent float-precision shortcuts
        t = round(max(0.0, float(thinks_sec[i])), 1)
        clk = max(0.0, clk - t)
        log_t = math.log(max(0.05, t) + 0.05)
        d_log = (log_t - prev_log) if i > 0 else 0.0
        prev_log = log_t

        arr[i, 0] = log_t
        arr[i, 1] = min(t, 30.0) / 10.0
        arr[i, 2] = clk / max(1.0, base_sec)
        arr[i, 3] = 1.0 if t <= 0.15 else 0.0  # premove / instant 0.0-0.1s tick
        arr[i, 4] = d_log
        arr[i, 5] = float(i) / 60.0
        arr[i, 6] = 1.0 if is_white else 0.0
        mask[i] = 1.0

    return arr, mask


def _extract_pgn_timing_chunk(args: tuple[list[str], str, int]) -> list[dict]:
    texts, player_lower, min_moves = args
    out: list[dict] = []
    for txt in texts:
        g = chess.pgn.read_game(io.StringIO(txt))
        if g is None:
            continue
        h = g.headers
        w = h.get("White", "").lower()
        b = h.get("Black", "").lower()
        if player_lower not in (w, b):
            continue
        base_sec, inc_sec = parse_time_control(h.get("TimeControl", ""))
        if base_sec != 180 or inc_sec != 0:
            continue

        player_is_white = w == player_lower
        date_utc = _parse_utc_iso(h)
        prev_clk = {True: 180.0, False: 180.0}  # True = White, False = Black
        thinks = {True: [], False: []}
        turn_white = True
        valid_game = True

        node = g
        while node.variations:
            node = node.variation(0)
            clk = node.clock()
            if clk is None:
                valid_game = False
                break
            dt, _, ok = compute_think_time(prev_clk[turn_white], clk, base_sec, inc_sec)
            if not ok or dt is None:
                valid_game = False
                break
            thinks[turn_white].append(float(dt))
            prev_clk[turn_white] = clk
            turn_white = not turn_white

        if not valid_game:
            continue
        if len(thinks[True]) < min_moves or len(thinks[False]) < min_moves:
            continue

        out.append(
            {
                "date_utc": date_utc,
                "player_is_white": player_is_white,
                "player_thinks": thinks[player_is_white],
                "opp_thinks": thinks[not player_is_white],
            }
        )
    return out


def load_real_timing_games(
    pgn_path: Path,
    player_name: str,
    *,
    min_moves: int = 12,
    workers: int | None = None,
) -> list[dict]:
    player_lower = player_name.strip().lower()
    if not player_lower:
        raise ValueError("Player username is required (--player or CHESS_PLAYER)")
    txt = pgn_path.read_text(encoding="utf-8", errors="replace")
    raw_games = ["[Event " + t for t in re.split(r"(?:^|\n)\[Event ", txt) if t.strip()]
    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    if workers <= 1 or len(raw_games) < 400:
        return _extract_pgn_timing_chunk((raw_games, player_lower, min_moves))
    chunk_size = max(100, (len(raw_games) + workers * 2 - 1) // (workers * 2))
    chunks = [(raw_games[i : i + chunk_size], player_lower, min_moves) for i in range(0, len(raw_games), chunk_size)]
    out: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_extract_pgn_timing_chunk, chunks):
            out.extend(part)
    return out


def build_sequence_dataset(
    games: list[dict],
    *,
    max_moves: int = MAX_MOVES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emit (X [2N, T, F], mask [2N, T], y [2N]) with player=1 and opponent=0."""
    xs, ms, ys = [], [], []
    for g in games:
        x_p, m_p = encode_timing_sequence(g["player_thinks"], is_white=g["player_is_white"], max_moves=max_moves)
        x_o, m_o = encode_timing_sequence(g["opp_thinks"], is_white=(not g["player_is_white"]), max_moves=max_moves)
        xs.extend([x_p, x_o])
        ms.extend([m_p, m_o])
        ys.extend([1.0, 0.0])
    return np.stack(xs, axis=0), np.stack(ms, axis=0), np.asarray(ys, dtype=np.float32)


def build_rollout_sequences(
    rollout_jsonl: Path,
    *,
    min_moves: int = 12,
    max_moves: int = MAX_MOVES,
) -> tuple[np.ndarray, np.ndarray, list[list[float]]]:
    """Encode clone's timed 3+0 rollout sequences from eval_rollouts.py --mode timed."""
    xs, ms, raw_seqs = [], [], []
    with rollout_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            g = json.loads(line)
            thinks = g.get("think_times_clone")
            if not thinks or len(thinks) < min_moves:
                continue
            x, m = encode_timing_sequence(thinks, is_white=bool(g["clone_is_white"]), max_moves=max_moves)
            xs.append(x)
            ms.append(m)
            raw_seqs.append([round(max(0.0, float(t)), 1) for t in thinks])
    if not xs:
        raise ValueError(f"No timed games with >= {min_moves} moves in {rollout_jsonl}")
    return np.stack(xs, axis=0), np.stack(ms, axis=0), raw_seqs


class TimingFingerprintNet(nn.Module):
    """Compact 1D-CNN + BiGRU + masked attention pooling classifier over move-timing sequences."""

    def __init__(self, in_dim: int = FEAT_DIM, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_dim, hidden, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(0.2),
            nn.Linear(hidden * 2, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F], mask: [B, T]
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        m = mask.unsqueeze(-1)
        scores = self.attn(h).squeeze(-1).masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        attn_pool = (h * w).sum(dim=1)
        mean_pool = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        feat = torch.cat([attn_pool, mean_pool], dim=-1)
        return self.head(feat).squeeze(-1)


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without external sklearn dependency."""
    pos = y_score[y_true > 0.5]
    neg = y_score[y_true <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_scores = y_score[order]
    n = len(sorted_scores)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos_ranks = float(ranks[y_true > 0.5].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _rhythm_summary(seqs: list[list[float]], *, n_boot: int = 1000, seed: int = 42) -> dict:
    all_t = [t for s in seqs for t in s]
    arr = np.asarray(all_t, dtype=np.float64)
    # Within-game lag-1 and lag-2 autocorrelation of log(think + 0.05)
    ac1_list, ac2_list = [], []
    per_game_med, per_game_p75, per_game_p90, per_game_pm = [], [], [], []
    for s in seqs:
        sa = np.asarray(s, dtype=np.float64)
        per_game_med.append(float(np.median(sa)))
        per_game_p75.append(float(np.percentile(sa, 75)))
        per_game_p90.append(float(np.percentile(sa, 90)))
        per_game_pm.append(float(100.0 * (sa <= 0.15).mean()))
        if len(s) < 10:
            continue
        lt = np.log(np.maximum(0.05, sa) + 0.05)
        if np.std(lt) < 1e-6:
            continue
        c1 = np.corrcoef(lt[:-1], lt[1:])[0, 1]
        c2 = np.corrcoef(lt[:-2], lt[2:])[0, 1]
        if np.isfinite(c1):
            ac1_list.append(float(c1))
        if np.isfinite(c2):
            ac2_list.append(float(c2))

    # Game-clustered bootstrap CIs for marginal quantiles, premove rate, and lag-1/2 autocorr
    rng = np.random.default_rng(seed)
    n_g = len(seqs)
    ci_med = ci_p75 = ci_p90 = ci_pm = [0.0, 0.0]
    ci_ac1 = ci_ac2 = [0.0, 0.0]
    if n_g > 1:
        b_med, b_p75, b_p90, b_pm = [], [], [], []
        g_arrays = [np.asarray(s, dtype=np.float64) for s in seqs]
        g_pm_counts = np.array([int((a <= 0.15).sum()) for a in g_arrays], dtype=np.float64)
        g_lens = np.array([len(a) for a in g_arrays], dtype=np.float64)
        idx_pm = rng.integers(0, n_g, size=(n_boot, n_g))
        pm_boot = 100.0 * g_pm_counts[idx_pm].sum(axis=1) / np.maximum(1.0, g_lens[idx_pm].sum(axis=1))
        ci_pm = [round(float(np.percentile(pm_boot, 2.5)), 2), round(float(np.percentile(pm_boot, 97.5)), 2)]

        # 400 game-clustered resamples for exact pooled quantiles (fast and unbiased)
        n_qboot = min(400, n_boot)
        for _ in range(n_qboot):
            pick = rng.integers(0, n_g, size=n_g)
            cat = np.concatenate([g_arrays[k] for k in pick])
            q50, q75, q90 = np.percentile(cat, [50, 75, 90])
            b_med.append(float(q50))
            b_p75.append(float(q75))
            b_p90.append(float(q90))
        ci_med = [round(float(np.percentile(b_med, 2.5)), 2), round(float(np.percentile(b_med, 97.5)), 2)]
        ci_p75 = [round(float(np.percentile(b_p75, 2.5)), 2), round(float(np.percentile(b_p75, 97.5)), 2)]
        ci_p90 = [round(float(np.percentile(b_p90, 2.5)), 2), round(float(np.percentile(b_p90, 97.5)), 2)]

    if len(ac1_list) > 1:
        a1 = np.asarray(ac1_list, dtype=np.float64)
        idx1 = rng.integers(0, len(a1), size=(n_boot, len(a1)))
        m1 = a1[idx1].mean(axis=1)
        ci_ac1 = [round(float(np.percentile(m1, 2.5)), 4), round(float(np.percentile(m1, 97.5)), 4)]
    if len(ac2_list) > 1:
        a2 = np.asarray(ac2_list, dtype=np.float64)
        idx2 = rng.integers(0, len(a2), size=(n_boot, len(a2)))
        m2 = a2[idx2].mean(axis=1)
        ci_ac2 = [round(float(np.percentile(m2, 2.5)), 4), round(float(np.percentile(m2, 97.5)), 4)]

    return {
        "n_games": len(seqs),
        "n_moves": len(all_t),
        "median_sec": round(float(np.median(arr)), 2),
        "median_sec_ci95": ci_med,
        "p25_sec": round(float(np.percentile(arr, 25)), 2),
        "p75_sec": round(float(np.percentile(arr, 75)), 2),
        "p75_sec_ci95": ci_p75,
        "p90_sec": round(float(np.percentile(arr, 90)), 2),
        "p90_sec_ci95": ci_p90,
        "instant_le0_15s_pct": round(float(100.0 * (arr <= 0.15).mean()), 2),
        "instant_le0_15s_ci95": ci_pm,
        "fast_lt1s_pct": round(float(100.0 * (arr < 1.0).mean()), 2),
        "long_ge10s_pct": round(float(100.0 * (arr >= 10.0).mean()), 2),
        "lag1_log_autocorr": round(float(np.mean(ac1_list)), 4) if ac1_list else 0.0,
        "lag1_log_autocorr_ci95": ci_ac1,
        "lag2_log_autocorr": round(float(np.mean(ac2_list)), 4) if ac2_list else 0.0,
        "lag2_log_autocorr_ci95": ci_ac2,
    }


def _bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> list[float]:
    """Stratified bootstrap 95% CI for ROC-AUC."""
    pos_idx = np.flatnonzero(y_true > 0.5)
    neg_idx = np.flatnonzero(y_true <= 0.5)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        auc = compute_roc_auc(y_true, y_score)
        return [round(auc, 4), round(auc, 4)]
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=np.float64)
    y_boot = np.concatenate([np.ones(len(pos_idx), dtype=np.float32), np.zeros(len(neg_idx), dtype=np.float32)])
    for b in range(n_boot):
        p_pick = pos_idx[rng.integers(0, len(pos_idx), size=len(pos_idx))]
        n_pick = neg_idx[rng.integers(0, len(neg_idx), size=len(neg_idx))]
        s_boot = np.concatenate([y_score[p_pick], y_score[n_pick]])
        aucs[b] = compute_roc_auc(y_boot, s_boot)
    return [round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)]


def _shuffle_sequences(
    raw_seqs: list[list[float]],
    is_white_flags: list[bool],
    *,
    seed: int,
    max_moves: int = MAX_MOVES,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    shuf_xs, shuf_ms = [], []
    for seq, is_w in zip(raw_seqs, is_white_flags):
        s_copy = list(seq)
        rng.shuffle(s_copy)
        sx, sm = encode_timing_sequence(s_copy, is_white=is_w, max_moves=max_moves)
        shuf_xs.append(sx)
        shuf_ms.append(sm)
    return np.stack(shuf_xs, axis=0), np.stack(shuf_ms, axis=0)


def _train_binary_classifier(
    X_tr: np.ndarray,
    M_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    M_va: np.ndarray,
    y_va: np.ndarray,
    *,
    device: str,
    epochs: int = 20,
    batch_size: int = 256,
    seed: int = 42,
    tag: str = "clf",
) -> tuple[TimingFingerprintNet, np.ndarray, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    valid_tr = M_tr > 0.5
    mean = X_tr[valid_tr].mean(axis=0).astype(np.float32)
    std = X_tr[valid_tr].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std)

    X_tr_n = ((X_tr - mean) / std) * M_tr[:, :, None]
    X_va_n = ((X_va - mean) / std) * M_va[:, :, None]

    model = TimingFingerprintNet(in_dim=FEAT_DIM, hidden=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n_pos = float((y_tr > 0.5).sum())
    n_neg = float((y_tr <= 0.5).sum())
    pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_n), torch.from_numpy(M_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )

    best_auc = -1.0
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, mb, yb in loader:
            xb, mb, yb = xb.to(device), mb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb, mb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        va_probs = predict_probs(model, X_va_n, M_va, device)
        va_auc = compute_roc_auc(y_va, va_probs)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            va_acc = float(100.0 * ((va_probs >= 0.5) == (y_va > 0.5)).mean())
            print(f"  [{tag}] Epoch {ep:2d}/{epochs} | val_auc={va_auc:.4f} | val_acc={va_acc:.2f}%", flush=True)

    assert best_state is not None
    model.load_state_dict(best_state)
    return model, mean, std, float(best_auc)


def _bootstrap_mean_ci(vals: np.ndarray, *, n_boot: int = 2000, seed: int = 42, scale: float = 1.0) -> list[float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    m = scale * vals[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


@torch.no_grad()
def predict_probs(model: TimingFingerprintNet, X: np.ndarray, M: np.ndarray, device: str, batch_size: int = 256) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size]).to(device)
        mb = torch.from_numpy(M[i : i + batch_size]).to(device)
        p = torch.sigmoid(model(xb, mb)).cpu().numpy()
        probs.append(p)
    return np.concatenate(probs, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train timing fingerprinter and run clone Turing test.")
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--eda-json", type=Path, default=Path("data/eda_summary.json"))
    parser.add_argument("--player", type=str, default=os.environ.get("CHESS_PLAYER", ""))
    parser.add_argument("--clone-timed-jsonl", type=Path, required=True)
    parser.add_argument("--min-moves", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=Path("artifacts/timing_fingerprint_report.json"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    eda = json.loads(args.eda_json.read_text(encoding="utf-8"))
    min_val_date = eda["min_val_date"]
    min_test_date = eda["min_test_date"]

    print(f"Extracting 3+0 timing sequences from {args.pgn}...", flush=True)
    games = load_real_timing_games(args.pgn, args.player, min_moves=args.min_moves)
    train_g = [g for g in games if g["date_utc"] < min_val_date]
    val_g = [g for g in games if min_val_date <= g["date_utc"] < min_test_date]
    test_g = [g for g in games if g["date_utc"] >= min_test_date]
    print(f"3+0 games (>= {args.min_moves} moves/side): train={len(train_g)}, val={len(val_g)}, test={len(test_g)}", flush=True)

    X_tr, M_tr, y_tr = build_sequence_dataset(train_g)
    X_va, M_va, y_va = build_sequence_dataset(val_g)
    X_te, M_te, y_te = build_sequence_dataset(test_g)

    # 1. Context model: Real Player vs Real Opponents
    model, mean, std, best_auc = _train_binary_classifier(
        X_tr, M_tr, y_tr, X_va, M_va, y_va,
        device=device, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, tag="player-vs-opp",
    )

    def _norm(X: np.ndarray, M: np.ndarray, mu: np.ndarray = mean, sd: np.ndarray = std) -> np.ndarray:
        return ((X - mu) / sd) * M[:, :, None]

    X_te_n = _norm(X_te, M_te)
    te_probs = predict_probs(model, X_te_n, M_te, device)
    te_auc = compute_roc_auc(y_te, te_probs)
    te_auc_ci = _bootstrap_auc_ci(y_te, te_probs, seed=args.seed)
    te_acc = float(100.0 * ((te_probs >= 0.5) == (y_te > 0.5)).mean())
    p_real = te_probs[y_te > 0.5]
    p_opp = te_probs[y_te <= 0.5]

    # Shuffled-order control on REAL player test games (Round 9 Step 4)
    real_te_seqs = [[round(max(0.0, float(t)), 1) for t in g["player_thinks"]] for g in test_g]
    real_te_white = [bool(g["player_is_white"]) for g in test_g]
    X_rshuf, M_rshuf = _shuffle_sequences(real_te_seqs, real_te_white, seed=args.seed + 77)
    p_real_shuf = predict_probs(model, _norm(X_rshuf, M_rshuf), M_rshuf, device)

    # Score clone's timed 3+0 rollout games + within-game shuffled control
    X_cl, M_cl, cl_seqs = build_rollout_sequences(args.clone_timed_jsonl, min_moves=args.min_moves)
    cl_white = [bool(X_cl[i, 0, 6] > 0.5) for i in range(len(cl_seqs))]
    p_clone = predict_probs(model, _norm(X_cl, M_cl), M_cl, device)

    X_cshuf, M_cshuf = _shuffle_sequences(cl_seqs, cl_white, seed=args.seed + 99)
    p_clone_shuf = predict_probs(model, _norm(X_cshuf, M_cshuf), M_cshuf, device)

    denom = float(p_real.mean() - p_opp.mean())
    turing_closeness = float((p_clone.mean() - p_opp.mean()) / denom) if abs(denom) > 1e-6 else 0.0

    # 2. Direct Player (1) vs Clone (0) Discriminator (Round 9 Step 4: Turing test that can fail)
    # Hold out player games strictly by date (train_g / val_g / test_g) and clone games strictly by game index/seed (60/20/20)
    n_cl = len(X_cl)
    cl_tr_end = int(0.60 * n_cl)
    cl_va_end = int(0.80 * n_cl)

    Xp_tr, Mp_tr = X_tr[y_tr > 0.5], M_tr[y_tr > 0.5]
    Xp_va, Mp_va = X_va[y_va > 0.5], M_va[y_va > 0.5]
    Xp_te, Mp_te = X_te[y_te > 0.5], M_te[y_te > 0.5]

    X_pvc_tr = np.concatenate([Xp_tr, X_cl[:cl_tr_end]], axis=0)
    M_pvc_tr = np.concatenate([Mp_tr, M_cl[:cl_tr_end]], axis=0)
    y_pvc_tr = np.concatenate([np.ones(len(Xp_tr), dtype=np.float32), np.zeros(cl_tr_end, dtype=np.float32)])

    X_pvc_va = np.concatenate([Xp_va, X_cl[cl_tr_end:cl_va_end]], axis=0)
    M_pvc_va = np.concatenate([Mp_va, M_cl[cl_tr_end:cl_va_end]], axis=0)
    y_pvc_va = np.concatenate([np.ones(len(Xp_va), dtype=np.float32), np.zeros(cl_va_end - cl_tr_end, dtype=np.float32)])

    X_pvc_te = np.concatenate([Xp_te, X_cl[cl_va_end:]], axis=0)
    M_pvc_te = np.concatenate([Mp_te, M_cl[cl_va_end:]], axis=0)
    y_pvc_te = np.concatenate([np.ones(len(Xp_te), dtype=np.float32), np.zeros(n_cl - cl_va_end, dtype=np.float32)])

    pvc_model, pvc_mu, pvc_sd, pvc_val_auc = _train_binary_classifier(
        X_pvc_tr, M_pvc_tr, y_pvc_tr, X_pvc_va, M_pvc_va, y_pvc_va,
        device=device, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed + 1, tag="player-vs-clone",
    )
    pvc_te_probs = predict_probs(pvc_model, _norm(X_pvc_te, M_pvc_te, pvc_mu, pvc_sd), M_pvc_te, device)
    pvc_te_auc = compute_roc_auc(y_pvc_te, pvc_te_probs)
    pvc_te_auc_ci = _bootstrap_auc_ci(y_pvc_te, pvc_te_probs, seed=args.seed + 1)
    pvc_te_acc = float(100.0 * ((pvc_te_probs >= 0.5) == (y_pvc_te > 0.5)).mean())
    pvc_p_real = pvc_te_probs[y_pvc_te > 0.5]
    pvc_p_clone = pvc_te_probs[y_pvc_te <= 0.5]

    # Shuffled-order controls on test splits under Player-vs-Clone discriminator
    X_cl_te_shuf, M_cl_te_shuf = _shuffle_sequences(cl_seqs[cl_va_end:], cl_white[cl_va_end:], seed=args.seed + 111)
    pvc_p_real_shuf = predict_probs(pvc_model, _norm(X_rshuf, M_rshuf, pvc_mu, pvc_sd), M_rshuf, device)
    pvc_p_clone_shuf = predict_probs(pvc_model, _norm(X_cl_te_shuf, M_cl_te_shuf, pvc_mu, pvc_sd), M_cl_te_shuf, device)
    pvc_shuf_auc = compute_roc_auc(
        np.concatenate([np.ones(len(pvc_p_real_shuf), dtype=np.float32), np.zeros(len(pvc_p_clone_shuf), dtype=np.float32)]),
        np.concatenate([pvc_p_real_shuf, pvc_p_clone_shuf]),
    )

    report = {
        "clone_timed_jsonl": relativize_path_str(args.clone_timed_jsonl),
        "run_config": build_run_config(
            data_files={"pgn": args.pgn, "eda_json": args.eda_json, "clone_timed_jsonl": args.clone_timed_jsonl},
            seed=args.seed,
            weight_decay=1e-3,
            lr_schedule="cosine_annealing",
            epochs=args.epochs,
            extra={"batch_size": args.batch_size},
        ),
        "split_counts": {
            "player_train_games": len(train_g),
            "player_val_games": len(val_g),
            "player_test_games": len(test_g),
            "clone_train_games": cl_tr_end,
            "clone_val_games": cl_va_end - cl_tr_end,
            "clone_test_games": n_cl - cl_va_end,
        },
        "player_vs_clone_discriminator": {
            "val_best_auc": round(pvc_val_auc, 4),
            "test_roc_auc": round(float(pvc_te_auc), 4),
            "test_roc_auc_ci95": pvc_te_auc_ci,
            "test_accuracy_pct": round(pvc_te_acc, 2),
            "real_player_mean_prob": round(float(pvc_p_real.mean()), 4),
            "real_player_mean_prob_ci95": _bootstrap_mean_ci(pvc_p_real),
            "clone_mean_prob": round(float(pvc_p_clone.mean()), 4),
            "clone_mean_prob_ci95": _bootstrap_mean_ci(pvc_p_clone),
            "real_player_shuffled_mean_prob": round(float(pvc_p_real_shuf.mean()), 4),
            "clone_shuffled_mean_prob": round(float(pvc_p_clone_shuf.mean()), 4),
            "shuffled_vs_shuffled_roc_auc": round(float(pvc_shuf_auc), 4),
        },
        "val_best_auc": round(float(best_auc), 4),
        "held_out_test": {
            "roc_auc": round(float(te_auc), 4),
            "roc_auc_ci95": te_auc_ci,
            "accuracy_pct": round(te_acc, 2),
            "real_player_mean_prob": round(float(p_real.mean()), 4),
            "real_player_mean_prob_ci95": _bootstrap_mean_ci(p_real),
            "real_player_pass_rate_pct": round(float(100.0 * (p_real >= 0.5).mean()), 2),
            "real_player_pass_rate_ci95": _bootstrap_mean_ci((p_real >= 0.5).astype(np.float64), scale=100.0),
            "real_player_shuffled_mean_prob": round(float(p_real_shuf.mean()), 4),
            "real_player_shuffled_pass_rate_pct": round(float(100.0 * (p_real_shuf >= 0.5).mean()), 2),
            "real_opponent_mean_prob": round(float(p_opp.mean()), 4),
            "real_opponent_mean_prob_ci95": _bootstrap_mean_ci(p_opp),
            "real_opponent_false_pos_pct": round(float(100.0 * (p_opp >= 0.5).mean()), 2),
            "real_opponent_false_pos_ci95": _bootstrap_mean_ci((p_opp >= 0.5).astype(np.float64), scale=100.0),
        },
        "clone_turing_test": {
            "n_games": int(len(p_clone)),
            "clone_mean_prob": round(float(p_clone.mean()), 4),
            "clone_mean_prob_ci95": _bootstrap_mean_ci(p_clone),
            "clone_pass_rate_pct": round(float(100.0 * (p_clone >= 0.5).mean()), 2),
            "clone_pass_rate_ci95": _bootstrap_mean_ci((p_clone >= 0.5).astype(np.float64), scale=100.0),
            "turing_closeness_vs_opp_to_player": round(turing_closeness, 3),
            "clone_shuffled_mean_prob": round(float(p_clone_shuf.mean()), 4),
            "clone_shuffled_pass_rate_pct": round(float(100.0 * (p_clone_shuf >= 0.5).mean()), 2),
        },
        "rhythm_distributions": {
            "real_player_test": _rhythm_summary(real_te_seqs, seed=args.seed),
            "real_opponents_test": _rhythm_summary(
                [[round(max(0.0, float(t)), 1) for t in g["opp_thinks"]] for g in test_g], seed=args.seed + 10
            ),
            "clone_timed_rollout": _rhythm_summary(cl_seqs, seed=args.seed + 20),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
