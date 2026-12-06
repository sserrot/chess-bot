#!/usr/bin/env python3
"""Phase 4: Extract Maia-3 policy signals + causal rhythm features and train a Log-Normal Mixture + premove MLP."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch
import torch.nn as nn
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, seed_everything
from torch.utils.data import DataLoader, TensorDataset

from pipeline.common import DEFAULT_ELO_OFFSET, build_run_config, to_maia_elo
from pipeline.export_helpers import ThinkTimeGRU
from pipeline.features import FEATURE_NAMES, build_think_features, compute_regime_features

_ft = importlib.import_module("pipeline.03_finetune_maia3")
forward_maia3_fast = _ft.forward_maia3_fast

LOG_EPS = 0.05
OWN_HISTORY_FEATURES = (
    "self_prev_think_sec",
    "self_prev2_think_sec",
    "self_prev3_think_sec",
    "self_prev4_think_sec",
    "self_think_ema5_sec",
    "self_fast_streak",
    "self_long_think_count",
    "log_self_prev_think",
    "prev_was_premove",
    "prev_was_deep",
    "moves_since_deep",
)


class ThinkTimeMLP(nn.Module):
    """Predicts a K-component Log-Normal Mixture (mix_logits, mu, log_sigma) and a premove logit."""

    def __init__(self, in_dim: int, num_components: int = 3):
        super().__init__()
        self.num_components = int(num_components)
        out_dim = 3 if self.num_components == 1 else (3 * self.num_components + 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(x)
        k = self.num_components
        if k == 1:
            mix_logits = torch.zeros((out.size(0), 1), device=out.device, dtype=out.dtype)
            mus = out[:, 0:1]
            log_sigmas = torch.clamp(out[:, 1:2], -2.5, 1.5)
            premove_logit = out[:, 2]
            return mix_logits, mus, log_sigmas, premove_logit
        mix_logits = out[:, :k]
        mus = out[:, k : 2 * k]
        log_sigmas = torch.clamp(out[:, 2 * k : 3 * k], -2.5, 1.5)
        premove_logit = out[:, 3 * k]
        return mix_logits, mus, log_sigmas, premove_logit


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_maia3(model_alias: str, checkpoint_path: Path | None, device: str) -> tuple[MAIA3Model, SimpleNamespace]:
    spec = resolve_model_spec(model_alias)
    cfg = SimpleNamespace()
    apply_model_config(cfg, spec)
    use_base = checkpoint_path is None or str(checkpoint_path).lower() in ("none", "generic") or not checkpoint_path.exists()
    ckpt_file = resolve_checkpoint_path(spec, local_files_only=True) if use_base else str(checkpoint_path)
    print(f"Loading Maia-3 weights from {'base generic ' + model_alias if use_base else ckpt_file}", flush=True)
    model = MAIA3Model(cfg).to(device)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in sd.items()}, strict=True)
    model.eval()
    return model, cfg


def _attach_think_histories(jsonl_path: Path, max_rows: int | None = None) -> list[dict]:
    """Stream JSONL in chronological game order, attaching causal own think-time histories."""
    buf: deque[dict] | list[dict] = deque(maxlen=max_rows) if (max_rows is not None and max_rows > 0) else []
    cur_gid: int | None = None
    own_hist: list[float] = []

    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = int(r["game_idx"])
            if gid != cur_gid:
                cur_gid = gid
                own_hist = []
            valid = bool(r.get("is_clock_valid")) and r.get("think_time_sec") is not None
            if valid:
                r["_self_think_history"] = list(own_hist)
                buf.append(r)
                own_hist.append(float(r["think_time_sec"]))
    return list(buf)


@torch.no_grad()
def extract_features_from_jsonl(
    jsonl_path: Path,
    model: MAIA3Model,
    cfg: SimpleNamespace,
    move_to_idx: dict[str, int],
    device: str,
    batch_size: int = 512,
    max_rows: int | None = None,
) -> dict[str, np.ndarray]:
    rows = _attach_think_histories(jsonl_path, max_rows=max_rows)

    board_tok_cache: dict[str, torch.Tensor] = {}

    def get_tok(fen: str) -> torch.Tensor:
        t = board_tok_cache.get(fen)
        if t is None:
            t = tokenize_board(chess.Board(fen))
            if len(board_tok_cache) > 250000:
                board_tok_cache.clear()
            board_tok_cache[fen] = t
        return t

    features_list: list[list[float]] = []
    thinks: list[float] = []
    premoves: list[float] = []
    weights: list[float] = []
    plies: list[int] = []
    game_idxs: list[int] = []

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        tok_batch = []
        mask_batch = []
        self_elos = []
        oppo_elos = []

        for r in chunk:
            hist_deque: deque[torch.Tensor] = deque(maxlen=cfg.history)
            for h_fen in r["history_fens"][-cfg.history :]:
                hist_deque.append(get_tok(h_fen))
            tok_batch.append(get_historical_tokens(hist_deque, cfg, 0.0, 0.0, 0.0, 0.0))
            mask_batch.append(get_legal_moves_mask(chess.Board(r["fen"]), move_to_idx))
            self_elos.append(to_maia_elo(r["self_elo"], DEFAULT_ELO_OFFSET))
            oppo_elos.append(to_maia_elo(r["oppo_elo"], DEFAULT_ELO_OFFSET))

        toks_t = torch.stack(tok_batch, dim=0).to(device, non_blocking=True)
        masks_t = torch.stack(mask_batch, dim=0).to(device, non_blocking=True)
        se_t = torch.tensor(self_elos, dtype=torch.long, device=device)
        oe_t = torch.tensor(oppo_elos, dtype=torch.long, device=device)

        logits_move, logits_val = forward_maia3_fast(model, toks_t, se_t, oe_t, need_value=True)
        assert logits_val is not None
        masked = logits_move.float().masked_fill(~masks_t, -1e9)
        probs = torch.softmax(masked, dim=-1)
        top2 = torch.topk(probs, k=2, dim=-1).values
        p1 = top2[:, 0]
        p2 = top2[:, 1]
        gap = torch.clamp(p1 - p2, min=0.0)
        log_p = torch.where(probs > 1e-12, torch.log(probs.clamp_min(1e-12)), torch.zeros_like(probs))
        ent = -(probs * log_p).sum(dim=-1)
        win_p = torch.softmax(logits_val.float(), dim=-1)[:, 2]

        ent_np = ent.cpu().numpy()
        p1_np = p1.cpu().numpy()
        gap_np = gap.cpu().numpy()
        win_np = win_p.cpu().numpy()

        for i, r in enumerate(chunk):
            feat = build_think_features(
                policy_entropy=float(ent_np[i]),
                top1_prob=float(p1_np[i]),
                prob_gap=float(gap_np[i]),
                wdl_win_prob=float(win_np[i]),
                num_legal_moves=int(r["num_legal_moves"]),
                ply=int(r["ply"]),
                in_check=bool(r["in_check"]),
                is_capture=bool(r["is_capture"]),
                is_recapture=bool(r["is_recapture"]),
                gives_check=bool(r["gives_check"]),
                is_promotion=bool(r["is_promotion"]),
                total_material=int(r["total_material"]),
                self_clk_sec=float(r["self_clk_sec"]),
                oppo_clk_sec=float(r["oppo_clk_sec"]),
                base_sec=float(r["base_sec"]),
                inc_sec=float(r["inc_sec"]),
                self_prev_think_sec=float(r["self_prev_think_sec"]),
                oppo_prev_think_sec=float(r["oppo_prev_think_sec"]),
                self_think_history=r["_self_think_history"],
            )
            features_list.append(feat)
            thinks.append(float(r["think_time_sec"]))
            premoves.append(1.0 if r["is_premove"] else 0.0)
            weights.append(float(r.get("recency_weight", 1.0)))
            plies.append(int(r["ply"]))
            game_idxs.append(int(r["game_idx"]))

        if (start // batch_size) % 40 == 0 or start + batch_size >= len(rows):
            print(f"  extracted {min(start + batch_size, len(rows)):,}/{len(rows):,} from {jsonl_path.name}", flush=True)

    return {
        "X": np.asarray(features_list, dtype=np.float32),
        "think": np.asarray(thinks, dtype=np.float32),
        "premove": np.asarray(premoves, dtype=np.float32),
        "weight": np.asarray(weights, dtype=np.float32),
        "ply": np.asarray(plies, dtype=np.int32),
        "game_idx": np.asarray(game_idxs, dtype=np.int64),
    }


def ensure_v3_features(
    data: dict[str, np.ndarray],
    jsonl_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, np.ndarray]:
    """Upgrade a cached 26-feat v2 dict in-place to 32-feat v3 with aligned `game_idx`."""
    need_extra = data["X"].shape[1] < len(FEATURE_NAMES)
    need_gid = "game_idx" not in data
    if not need_extra and not need_gid:
        return data
    rows = _attach_think_histories(jsonl_path, max_rows=max_rows)
    if len(rows) != len(data["X"]):
        raise ValueError(
            f"Cached feature length ({len(data['X'])}) != {jsonl_path.name} rows ({len(rows)}); pass --reextract."
        )
    out = dict(data)
    if need_gid:
        out["game_idx"] = np.asarray([int(r["game_idx"]) for r in rows], dtype=np.int64)
    if need_extra:
        extra = np.zeros((len(rows), 6), dtype=np.float32)
        for i, r in enumerate(rows):
            extra[i] = compute_regime_features(
                r["_self_think_history"], float(r["oppo_prev_think_sec"]), int(r["ply"])
            )
        out["X"] = np.concatenate([data["X"][:, :26].astype(np.float32), extra], axis=1)
    return out


def pack_games_for_gru(X_norm: np.ndarray, data: dict[str, np.ndarray]) -> list[dict]:
    """Group contiguous chronological rows by `game_idx` for masked sequence BPTT."""
    gids = data["game_idx"]
    games: list[dict] = []
    n = len(gids)
    i = 0
    while i < n:
        j = i + 1
        gid = int(gids[i])
        while j < n and int(gids[j]) == gid:
            j += 1
        games.append(
            {
                "gid": gid,
                "X": X_norm[i:j],
                "think": data["think"][i:j],
                "premove": data["premove"][i:j],
                "weight": data["weight"][i:j],
                "slice": (i, j),
            }
        )
        i = j
    return games


def _collate_gru_games(batch: list[dict], device: str):
    bsz = len(batch)
    max_t = max(len(g["X"]) for g in batch)
    fdim = batch[0]["X"].shape[1]
    X = np.zeros((bsz, max_t, fdim), dtype=np.float32)
    y_log = np.zeros((bsz, max_t), dtype=np.float32)
    pm = np.zeros((bsz, max_t), dtype=np.float32)
    w = np.zeros((bsz, max_t), dtype=np.float32)
    mask = np.zeros((bsz, max_t), dtype=np.bool_)
    for i, g in enumerate(batch):
        t = len(g["X"])
        X[i, :t] = g["X"]
        y_log[i, :t] = np.log(g["think"] + LOG_EPS)
        pm[i, :t] = g["premove"]
        w[i, :t] = g["weight"]
        mask[i, :t] = True
    return (
        torch.from_numpy(X).to(device),
        torch.from_numpy(y_log).to(device),
        torch.from_numpy(pm).to(device),
        torch.from_numpy(w).to(device),
        torch.from_numpy(mask).to(device),
    )


@torch.no_grad()
def predict_gru_all(
    model: ThinkTimeGRU,
    X_norm: np.ndarray,
    data: dict[str, np.ndarray],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal per-game ThinkTimeGRU over every row, returning aligned CPU tensors."""
    model.eval()
    games = pack_games_for_gru(X_norm, data)
    n_total = len(X_norm)
    k = model.num_components
    all_mix = np.zeros((n_total, k), dtype=np.float32)
    all_mu = np.zeros((n_total, k), dtype=np.float32)
    all_ls = np.zeros((n_total, k), dtype=np.float32)
    all_pm = np.zeros((n_total,), dtype=np.float32)

    for start in range(0, len(games), 128):
        batch = games[start : start + 128]
        xb, _, _, _, _ = _collate_gru_games(batch, device)
        ml, mu, ls, pm_l, _ = model(xb)
        ml_np = ml.cpu().numpy()
        mu_np = mu.cpu().numpy()
        ls_np = ls.cpu().numpy()
        pm_np = pm_l.cpu().numpy()
        for bi, g in enumerate(batch):
            s0, s1 = g["slice"]
            t = s1 - s0
            all_mix[s0:s1] = ml_np[bi, :t]
            all_mu[s0:s1] = mu_np[bi, :t]
            all_ls[s0:s1] = ls_np[bi, :t]
            all_pm[s0:s1] = pm_np[bi, :t]
    return (
        torch.from_numpy(all_mix),
        torch.from_numpy(all_mu),
        torch.from_numpy(all_ls),
        torch.from_numpy(all_pm),
    )


def _metrics_from_outputs(
    mix_logits: torch.Tensor,
    mus: torch.Tensor,
    log_sigmas: torch.Tensor,
    pm_logit: torch.Tensor,
    data: dict[str, np.ndarray],
) -> dict[str, float]:
    non_pm = data["premove"] < 0.5
    actual = data["think"][non_pm]
    y_val = torch.from_numpy(np.log(actual + LOG_EPS).astype(np.float32))
    nll = float(mixture_nll_vec(mix_logits[non_pm], mus[non_pm], log_sigmas[non_pm], y_val).mean().item())
    pm_bce = float(
        nn.functional.binary_cross_entropy_with_logits(
            pm_logit, torch.from_numpy(data["premove"].astype(np.float32))
        ).item()
    )

    pi_np = torch.softmax(mix_logits, dim=-1).numpy()
    mus_np = mus.numpy()
    pm_prob = torch.sigmoid(pm_logit).numpy()

    mu_mix = (pi_np * mus_np).sum(axis=-1)
    pred_sec = np.maximum(0.0, np.exp(mu_mix[non_pm]) - LOG_EPS)
    mae = float(np.mean(np.abs(pred_sec - actual)))

    all_pred = np.where(pm_prob >= 0.5, 0.05, np.maximum(0.0, np.exp(mu_mix) - LOG_EPS))
    overall_mae = float(np.mean(np.abs(all_pred - data["think"])))
    return {"nll": nll, "pm_bce": pm_bce, "mae": mae, "overall_mae": overall_mae}


def _gates_from_outputs(
    mix_logits: torch.Tensor,
    mus: torch.Tensor,
    log_sigmas: torch.Tensor,
    pm_logit: torch.Tensor,
    data: dict[str, np.ndarray],
    *,
    sigma_clip: float = 2.0,
    allow_move1_premove: bool = False,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    pi_np = torch.softmax(mix_logits, dim=-1).numpy()
    mus_np = mus.numpy()
    sig_np = np.exp(log_sigmas.numpy())
    pm_prob = torch.sigmoid(pm_logit).numpy()

    rng = np.random.default_rng(seed)
    n = len(pm_prob)
    u_pm = rng.random(n)
    u_comp = rng.random(n)
    cdf = np.cumsum(pi_np, axis=-1)
    comp_idx = np.clip((u_comp[:, None] > cdf).sum(axis=-1), 0, pi_np.shape[1] - 1)
    rows_idx = np.arange(n)
    chosen_mu = mus_np[rows_idx, comp_idx]
    chosen_sig = sig_np[rows_idx, comp_idx]
    z = np.clip(
        chosen_mu + chosen_sig * rng.standard_normal(n),
        chosen_mu - sigma_clip * chosen_sig,
        chosen_mu + sigma_clip * chosen_sig,
    )
    can_pm = np.ones(n, dtype=bool) if allow_move1_premove else (data["ply"] >= 2)
    raw_sec = np.where(
        can_pm & (u_pm < pm_prob),
        rng.integers(80, 151, size=n) / 1000.0,
        np.maximum(0.1, np.exp(z) - LOG_EPS),
    )

    X_raw = data["X"]
    idx_ent = FEATURE_NAMES.index("policy_entropy")
    idx_p1 = FEATURE_NAMES.index("top1_prob")
    idx_ply = FEATURE_NAMES.index("ply")
    idx_recap = FEATURE_NAMES.index("is_recapture")
    idx_clk = FEATURE_NAMES.index("self_clk_sec")

    clk_sec = X_raw[:, idx_clk]
    max_cap_sec = np.maximum(0.15, 0.35 * np.maximum(0.0, clk_sec))
    sampled_sec = np.where(clk_sec < 2.5, np.maximum(0.1, raw_sec), np.maximum(0.1, np.minimum(max_cap_sec, raw_sec)))

    mu_mix = (pi_np * mus_np).sum(axis=-1)
    det_pred = np.where(pm_prob > 0.5, 0.05, np.maximum(0.0, np.exp(mu_mix) - LOG_EPS))

    masks = {
        "recaptures": (X_raw[:, idx_recap] > 0.5) & (X_raw[:, idx_p1] > 0.6) & (clk_sec > 30.0),
        "complex_middlegame": (X_raw[:, idx_ent] > 1.8) & (X_raw[:, idx_ply] >= 20) & (X_raw[:, idx_ply] <= 60) & (clk_sec > 60.0),
        "low_clock_lt10s": clk_sec < 10.0,
        "sub1s_actual": data["think"] < 1.0,
    }
    out: dict[str, dict[str, float]] = {}
    for name, m in masks.items():
        if int(m.sum()) == 0:
            out[name] = {"n": 0, "actual_med": 0.0, "det_med": 0.0, "sampled_med": 0.0, "raw_sampled_med": 0.0}
        else:
            out[name] = {
                "n": int(m.sum()),
                "actual_med": round(float(np.median(data["think"][m])), 2),
                "det_med": round(float(np.median(det_pred[m])), 2),
                "sampled_med": round(float(np.median(sampled_sec[m])), 2),
                "raw_sampled_med": round(float(np.median(raw_sec[m])), 2),
            }
    return out


def train_think_gru(
    X_train: np.ndarray,
    train_data: dict[str, np.ndarray],
    X_val: np.ndarray,
    val_data: dict[str, np.ndarray],
    *,
    hidden_dim: int = 64,
    num_components: int = 3,
    epochs: int = 30,
    game_batch_size: int = 64,
    lr: float = 1.5e-3,
    seed: int = 42,
    history_dropout: float = 0.0,
    device: str = "cpu",
) -> tuple[ThinkTimeGRU, dict[str, float]]:
    seed_everything(seed)
    train_games = pack_games_for_gru(X_train, train_data)
    hist_idxs = [FEATURE_NAMES.index(n) for n in OWN_HISTORY_FEATURES if FEATURE_NAMES.index(n) < X_train.shape[1]]
    hist_t = torch.tensor(hist_idxs, dtype=torch.long, device=device) if hist_idxs else None

    model = ThinkTimeGRU(X_train.shape[1], hidden_dim=hidden_dim, num_components=num_components, dropout=0.15).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    rng = np.random.default_rng(seed)

    best_score = float("inf")
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_games))
        for start in range(0, len(order), game_batch_size):
            batch = [train_games[i] for i in order[start : start + game_batch_size]]
            xb, yb, pmb, wb, mask = _collate_gru_games(batch, device)
            if hist_t is not None and history_dropout > 0.0:
                xb = xb.clone()
                dmask = (torch.rand(xb.shape[:2], device=device) < float(history_dropout)).unsqueeze(-1)
                xb[:, :, hist_t] = xb[:, :, hist_t].masked_fill(dmask, 0.0)
            opt.zero_grad(set_to_none=True)
            ml, mu, ls, pm_l, _ = model(xb)
            w_valid = wb * mask.float()
            pm_loss = (bce(pm_l, pmb) * w_valid).sum() / w_valid.sum().clamp_min(1e-6)
            non_pm = mask & (pmb < 0.5)
            if non_pm.any():
                nll_v = mixture_nll_vec(ml[non_pm], mu[non_pm], ls[non_pm], yb[non_pm])
                w_sub = wb[non_pm]
                nll_loss = (nll_v * w_sub).sum() / w_sub.sum().clamp_min(1e-6)
            else:
                nll_loss = torch.tensor(0.0, device=device)
            loss = nll_loss + 0.5 * pm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        ml_v, mu_v, ls_v, pm_v = predict_gru_all(model, X_val, val_data, device)
        metrics = _metrics_from_outputs(ml_v, mu_v, ls_v, pm_v, val_data)
        score = metrics["nll"] + 0.5 * metrics["pm_bce"]
        if score < best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [GRU H={hidden_dim} K={num_components}] Epoch {epoch:2d}/{epochs} | "
                f"val_nll={metrics['nll']:.4f} | pm_bce={metrics['pm_bce']:.4f} | val_mae={metrics['mae']:.2f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    model_cpu = model.to("cpu").eval()
    ml_v, mu_v, ls_v, pm_v = predict_gru_all(model_cpu, X_val, val_data, "cpu")
    return model_cpu, _metrics_from_outputs(ml_v, mu_v, ls_v, pm_v, val_data)


def compute_ply_baseline(train_data: dict[str, np.ndarray], val_data: dict[str, np.ndarray]) -> dict[str, float]:
    """Compute per-ply median baseline MAE and Gaussian NLL on log(think + eps) for non-premove moves."""
    by_ply: dict[int, list[float]] = defaultdict(list)
    non_pm = train_data["premove"] < 0.5
    for p, t in zip(train_data["ply"][non_pm], train_data["think"][non_pm]):
        by_ply[int(p)].append(float(t))
    global_med = float(np.median(train_data["think"][non_pm]))
    ply_med = {p: float(np.median(vs)) for p, vs in by_ply.items()}
    train_logs = np.log(train_data["think"][non_pm] + LOG_EPS)
    global_log_std = float(np.std(train_logs))

    val_non_pm = val_data["premove"] < 0.5
    preds = np.array([ply_med.get(int(p), global_med) for p in val_data["ply"][val_non_pm]], dtype=np.float32)
    actual = val_data["think"][val_non_pm]
    mae = float(np.mean(np.abs(preds - actual)))

    y_val = np.log(actual + LOG_EPS)
    mu_base = np.log(preds + LOG_EPS)
    nll = float(np.mean(0.5 * (2.0 * math.log(max(1e-4, global_log_std)) + ((y_val - mu_base) / max(1e-4, global_log_std)) ** 2)))
    return {"mae": mae, "nll": nll}


def mixture_nll_vec(
    mix_logits: torch.Tensor,
    mus: torch.Tensor,
    log_sigmas: torch.Tensor,
    y_log: torch.Tensor,
) -> torch.Tensor:
    """Exact Gaussian mixture NLL on log(think + eps), matching K=1 NLL identically when K=1."""
    log_pi = torch.log_softmax(mix_logits, dim=-1)
    sigma = torch.exp(log_sigmas)
    comp_nll = 0.5 * (2.0 * log_sigmas + ((y_log.unsqueeze(-1) - mus) / sigma) ** 2)
    return -torch.logsumexp(log_pi - comp_nll, dim=-1)


@torch.no_grad()
def evaluate_mlp(
    mlp: ThinkTimeMLP,
    X_norm: np.ndarray,
    val_data: dict[str, np.ndarray],
) -> dict[str, float]:
    mlp.eval()
    mix_logits, mus, log_sigmas, pm_logit = mlp(torch.from_numpy(X_norm))
    non_pm = val_data["premove"] < 0.5
    actual = val_data["think"][non_pm]
    y_val = torch.from_numpy(np.log(actual + LOG_EPS).astype(np.float32))
    nll = float(mixture_nll_vec(mix_logits[non_pm], mus[non_pm], log_sigmas[non_pm], y_val).mean().item())

    pi_np = torch.softmax(mix_logits, dim=-1).numpy()
    mus_np = mus.numpy()
    pm_prob = torch.sigmoid(pm_logit).numpy()

    # Geometric-mean median estimate of mixture
    mu_mix = (pi_np * mus_np).sum(axis=-1)
    pred_sec = np.maximum(0.0, np.exp(mu_mix[non_pm]) - LOG_EPS)
    mae = float(np.mean(np.abs(pred_sec - actual)))

    all_pred = np.where(pm_prob >= 0.5, 0.05, np.maximum(0.0, np.exp(mu_mix) - LOG_EPS))
    overall_mae = float(np.mean(np.abs(all_pred - val_data["think"])))
    return {"nll": nll, "mae": mae, "overall_mae": overall_mae}


@torch.no_grad()
def evaluate_gate_medians(
    mlp: ThinkTimeMLP,
    X_norm: np.ndarray,
    data: dict[str, np.ndarray],
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute actual vs deterministic vs runtime-faithful sampled medians for Phase 4 sanity slices."""
    mlp.eval()
    mix_logits, mus, log_sigmas, pm_logit = mlp(torch.from_numpy(X_norm))
    pi_np = torch.softmax(mix_logits, dim=-1).numpy()
    mus_np = mus.numpy()
    sig_np = np.exp(log_sigmas.numpy())
    pm_prob = torch.sigmoid(pm_logit).numpy()

    # Runtime-faithful stochastic sampling matching frontend/src/engine/timing.ts (including 0.35*clk guardrail)
    rng = np.random.default_rng(seed)
    n = len(pm_prob)
    u_pm = rng.random(n)
    u_comp = rng.random(n)
    cdf = np.cumsum(pi_np, axis=-1)
    comp_idx = np.clip((u_comp[:, None] > cdf).sum(axis=-1), 0, pi_np.shape[1] - 1)
    rows_idx = np.arange(n)
    chosen_mu = mus_np[rows_idx, comp_idx]
    chosen_sig = sig_np[rows_idx, comp_idx]
    z = np.clip(chosen_mu + chosen_sig * rng.standard_normal(n), chosen_mu - 2.0 * chosen_sig, chosen_mu + 2.0 * chosen_sig)
    raw_sec = np.where(
        (data["ply"] >= 2) & (u_pm < pm_prob),
        rng.integers(80, 151, size=n) / 1000.0,
        np.maximum(0.1, np.exp(z) - LOG_EPS),
    )

    X_raw = data["X"]
    idx_ent = FEATURE_NAMES.index("policy_entropy")
    idx_p1 = FEATURE_NAMES.index("top1_prob")
    idx_ply = FEATURE_NAMES.index("ply")
    idx_recap = FEATURE_NAMES.index("is_recapture")
    idx_clk = FEATURE_NAMES.index("self_clk_sec")

    clk_sec = X_raw[:, idx_clk]
    max_cap_sec = np.maximum(0.15, 0.35 * np.maximum(0.0, clk_sec))
    sampled_sec = np.where(clk_sec < 2.5, np.maximum(0.1, raw_sec), np.maximum(0.1, np.minimum(max_cap_sec, raw_sec)))

    mu_mix = (pi_np * mus_np).sum(axis=-1)
    det_pred = np.where(pm_prob > 0.5, 0.05, np.maximum(0.0, np.exp(mu_mix) - LOG_EPS))

    masks = {
        "recaptures": (X_raw[:, idx_recap] > 0.5) & (X_raw[:, idx_p1] > 0.6) & (clk_sec > 30.0),
        "complex_middlegame": (X_raw[:, idx_ent] > 1.8) & (X_raw[:, idx_ply] >= 20) & (X_raw[:, idx_ply] <= 60) & (clk_sec > 60.0),
        "low_clock_lt10s": clk_sec < 10.0,
        "sub1s_actual": data["think"] < 1.0,
    }
    out: dict[str, dict[str, float]] = {}
    for name, m in masks.items():
        if int(m.sum()) == 0:
            out[name] = {"n": 0, "actual_med": 0.0, "det_med": 0.0, "sampled_med": 0.0, "raw_sampled_med": 0.0}
        else:
            out[name] = {
                "n": int(m.sum()),
                "actual_med": round(float(np.median(data["think"][m])), 2),
                "det_med": round(float(np.median(det_pred[m])), 2),
                "sampled_med": round(float(np.median(sampled_sec[m])), 2),
                "raw_sampled_med": round(float(np.median(raw_sec[m])), 2),
            }
    return out


@torch.no_grad()
def calibrate_premove_bias(
    mlp: ThinkTimeMLP,
    X_val: np.ndarray,
    val_data: dict[str, np.ndarray],
) -> dict[str, float]:
    """Shift final premove-head bias on val (ply >= 2) so mean predicted premove prob matches actual val rate."""
    mlp.eval()
    mask = val_data["ply"] >= 2
    if not np.any(mask):
        return {"delta": 0.0, "val_actual_pm_pct": 0.0, "val_pred_before_pct": 0.0, "val_pred_after_pct": 0.0}
    _, _, _, pm_logit = mlp(torch.from_numpy(X_val[mask]))
    target = float(val_data["premove"][mask].mean())
    before = float(torch.sigmoid(pm_logit).mean().item())
    lo, hi = -4.0, 4.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if float(torch.sigmoid(pm_logit + mid).mean().item()) < target:
            lo = mid
        else:
            hi = mid
    delta = 0.5 * (lo + hi)
    final_linear = mlp.net[-1]
    assert isinstance(final_linear, nn.Linear) and final_linear.bias is not None
    final_linear.bias[-1].add_(delta)
    after = float(torch.sigmoid(pm_logit + delta).mean().item())
    return {
        "delta": round(float(delta), 5),
        "val_actual_pm_pct": round(100.0 * target, 3),
        "val_pred_before_pct": round(100.0 * before, 3),
        "val_pred_after_pct": round(100.0 * after, 3),
    }


def train_think_mlp(
    X_train: np.ndarray,
    train_data: dict[str, np.ndarray],
    X_val: np.ndarray,
    val_data: dict[str, np.ndarray],
    *,
    num_components: int = 3,
    epochs: int = 25,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
    history_noise_std: float = 0.0,
    history_dropout: float = 0.0,
) -> tuple[ThinkTimeMLP, dict[str, float]]:
    seed_everything(seed)
    ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(np.log(train_data["think"] + LOG_EPS).astype(np.float32)),
        torch.from_numpy(train_data["premove"].astype(np.float32)),
        torch.from_numpy(train_data["weight"].astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    hist_idxs = [FEATURE_NAMES.index(n) for n in OWN_HISTORY_FEATURES if FEATURE_NAMES.index(n) < X_train.shape[1]]
    hist_idx_t = torch.tensor(hist_idxs, dtype=torch.long) if hist_idxs else None

    mlp = ThinkTimeMLP(X_train.shape[1], num_components=num_components)
    opt = torch.optim.AdamW(mlp.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_nll = float("inf")
    best_state = copy.deepcopy(mlp.state_dict())

    for epoch in range(1, epochs + 1):
        mlp.train()
        for xb, yb_log, pm_b, wb in loader:
            if hist_idx_t is not None and (history_noise_std > 0.0 or history_dropout > 0.0):
                xb = xb.clone()
                if history_noise_std > 0.0:
                    noise = torch.randn((xb.size(0), len(hist_idxs)), dtype=xb.dtype) * float(history_noise_std)
                    xb[:, hist_idx_t] = xb[:, hist_idx_t] + noise
                if history_dropout > 0.0:
                    drop_mask = torch.rand((xb.size(0), 1), dtype=xb.dtype) < float(history_dropout)
                    xb[:, hist_idx_t] = xb[:, hist_idx_t].masked_fill(drop_mask, 0.0)
            opt.zero_grad(set_to_none=True)
            mix_logits, mus, log_sigmas, pm_logit = mlp(xb)
            pm_loss = (bce(pm_logit, pm_b) * wb).sum() / wb.sum().clamp_min(1e-6)

            non_pm_mask = pm_b < 0.5
            if non_pm_mask.any():
                nll_vec = mixture_nll_vec(mix_logits[non_pm_mask], mus[non_pm_mask], log_sigmas[non_pm_mask], yb_log[non_pm_mask])
                w_sub = wb[non_pm_mask]
                nll_loss = (nll_vec * w_sub).sum() / w_sub.sum().clamp_min(1e-6)
            else:
                nll_loss = torch.tensor(0.0)

            loss = nll_loss + 0.5 * pm_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            opt.step()

        metrics = evaluate_mlp(mlp, X_val, val_data)
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            best_state = copy.deepcopy(mlp.state_dict())
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  [K={num_components}] Epoch {epoch:2d}/{epochs} | val_nll={metrics['nll']:.4f} | val_mae={metrics['mae']:.2f}s | all_mae={metrics['overall_mae']:.2f}s", flush=True)

    mlp.load_state_dict(best_state)
    return mlp, evaluate_mlp(mlp, X_val, val_data)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Maia-3 personal think-time Log-Normal Mixture MLP.")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--model", type=str, default="maia3-5m")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/maia3_5m_personal.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/think_time_model.pt"))
    parser.add_argument("--report-json", type=Path, default=Path("artifacts/think_time_report.json"))
    parser.add_argument("--arch", choices=["mlp", "gru"], default="mlp", help="Model architecture: legacy stateless MLP or sequential Causal GRU (v3).")
    parser.add_argument("--hidden-dim", type=int, default=64, help="Hidden size when --arch gru.")
    parser.add_argument("--num-components", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=1024, help="Row batch size for MLP (or game batch size when <=256 with --arch gru).")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-train-rows", type=int, default=120000)
    parser.add_argument("--history-noise-std", type=float, default=0.0, help="Scheduled-sampling Gaussian jitter std on standardized own-history features during training.")
    parser.add_argument("--history-dropout", type=float, default=0.0, help="Probability of zeroing own-history features per sample during training to curb exposure bias.")
    parser.add_argument("--sigma-clip", type=float, default=None, help="Sampling z-score clip (default: 2.5 for gru, 2.0 for mlp).")
    parser.add_argument("--allow-move1-premove", action="store_true", help="Allow instant move-1 plays (ply < 2) during sampling; auto-enabled for --arch gru.")
    parser.add_argument("--calibrate-premove-bias", action="store_true", help="Shift premove-head bias on val (ply >= 2) to match actual val premove rate.")
    parser.add_argument("--skip-test-eval", action="store_true", help="Do not touch data/test.jsonl during candidate selection.")
    parser.add_argument("--reextract", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="Log think-time metrics to local MLflow SQLite store.")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///artifacts/mlflow.db")
    args = parser.parse_args()

    sigma_clip = float(args.sigma_clip) if args.sigma_clip is not None else (2.5 if args.arch == "gru" else 2.0)
    allow_move1_pm = bool(args.allow_move1_premove or args.arch == "gru")
    target_feat_dim = len(FEATURE_NAMES) if args.arch == "gru" else 26

    seed_everything(42)
    device = pick_device()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"Using device={device} for arch={args.arch} ({target_feat_dim} features, K={args.num_components})", flush=True)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    train_cache = args.cache_dir / "think_features_train_v2.npz"
    val_cache = args.cache_dir / "think_features_val_v2.npz"
    test_cache = args.cache_dir / "think_features_test_v2.npz"

    if not args.reextract and train_cache.exists() and val_cache.exists() and (args.skip_test_eval or not args.test_jsonl.exists() or test_cache.exists()):
        with np.load(train_cache) as z:
            train_data = {k: z[k] for k in z.files}
        with np.load(val_cache) as z:
            val_data = {k: z[k] for k in z.files}
        test_data = None
        if not args.skip_test_eval and test_cache.exists():
            with np.load(test_cache) as z:
                test_data = {k: z[k] for k in z.files}
        print(f"Loaded cached features: train={len(train_data['X']):,}, val={len(val_data['X']):,}", flush=True)
    else:
        maia_model, cfg = load_maia3(args.model, args.checkpoint, device)
        move_to_idx = {m: i for i, m in enumerate(get_all_possible_moves())}
        train_data = extract_features_from_jsonl(args.train_jsonl, maia_model, cfg, move_to_idx, device, max_rows=args.max_train_rows)
        val_data = extract_features_from_jsonl(args.val_jsonl, maia_model, cfg, move_to_idx, device)
        np.savez_compressed(train_cache, **train_data)
        np.savez_compressed(val_cache, **val_data)
        test_data = None
        if not args.skip_test_eval and args.test_jsonl.exists():
            test_data = extract_features_from_jsonl(args.test_jsonl, maia_model, cfg, move_to_idx, device)
            np.savez_compressed(test_cache, **test_data)

    if args.arch == "gru":
        train_data = ensure_v3_features(train_data, args.train_jsonl, max_rows=args.max_train_rows)
        val_data = ensure_v3_features(val_data, args.val_jsonl)
        if test_data is not None:
            test_data = ensure_v3_features(test_data, args.test_jsonl)
    else:
        train_data = {**train_data, "X": train_data["X"][:, :target_feat_dim]}
        val_data = {**val_data, "X": val_data["X"][:, :target_feat_dim]}
        if test_data is not None:
            test_data = {**test_data, "X": test_data["X"][:, :target_feat_dim]}

    mean = train_data["X"].mean(axis=0)
    std = np.where(train_data["X"].std(axis=0) < 1e-6, 1.0, train_data["X"].std(axis=0))
    X_train = (train_data["X"] - mean) / std
    X_val = (val_data["X"] - mean) / std
    X_test = (test_data["X"] - mean) / std if test_data is not None else None

    base_stats = compute_ply_baseline(train_data, val_data)
    print(f"Per-ply median baseline -> val_nll={base_stats['nll']:.4f} | val_mae={base_stats['mae']:.2f}s", flush=True)

    ablation: dict[str, dict] = {}
    pm_cal = None
    if args.arch == "gru":
        game_bsz = args.batch_size if args.batch_size <= 256 else 64
        trained_model, final_metrics = train_think_gru(
            X_train,
            train_data,
            X_val,
            val_data,
            hidden_dim=args.hidden_dim,
            num_components=args.num_components,
            epochs=args.epochs,
            game_batch_size=game_bsz,
            lr=args.lr,
            history_dropout=args.history_dropout,
            device=device,
        )
        print(
            f"Final ThinkTimeGRU ({target_feat_dim} feat, H={args.hidden_dim}, K={args.num_components}) -> "
            f"val_nll={final_metrics['nll']:.4f} (baseline: {base_stats['nll']:.4f}) | val_mae={final_metrics['mae']:.2f}s",
            flush=True,
        )
        ml_v, mu_v, ls_v, pm_v = predict_gru_all(trained_model, X_val, val_data, "cpu")
        val_gates = _gates_from_outputs(
            ml_v, mu_v, ls_v, pm_v, val_data, sigma_clip=sigma_clip, allow_move1_premove=allow_move1_pm
        )
        test_metrics = None
        test_base = None
        test_gates = None
        if test_data is not None and X_test is not None:
            test_base = compute_ply_baseline(train_data, test_data)
            ml_t, mu_t, ls_t, pm_t = predict_gru_all(trained_model, X_test, test_data, "cpu")
            test_metrics = _metrics_from_outputs(ml_t, mu_t, ls_t, pm_t, test_data)
            test_gates = _gates_from_outputs(
                ml_t, mu_t, ls_t, pm_t, test_data, sigma_clip=sigma_clip, allow_move1_premove=allow_move1_pm
            )
            print(
                f"UNTOUCHED TEST ThinkTimeGRU -> test_nll={test_metrics['nll']:.4f} (baseline: {test_base['nll']:.4f}) | "
                f"test_mae={test_metrics['mae']:.2f}s (baseline {test_base['mae']:.2f}s)",
                flush=True,
            )
            for k, v in test_gates.items():
                print(
                    f"  Test {k:>18s} (n={v['n']:4d}): actual={v['actual_med']:.2f}s | det={v['det_med']:.2f}s | "
                    f"sampled={v['sampled_med']:.2f}s (uncapped={v['raw_sampled_med']:.2f}s)",
                    flush=True,
                )
        model_version = 3
    else:
        # Ablation comparison: train legacy 20-feat K=1 vs 26-feat K=num_components on val/test
        mlp_k1, k1_val = train_think_mlp(X_train[:, :20], train_data, X_val[:, :20], val_data, num_components=1, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
        ablation["legacy_20feat_k1_val"] = k1_val
        if test_data is not None and X_test is not None:
            ablation["legacy_20feat_k1_test"] = evaluate_mlp(mlp_k1, X_test[:, :20], test_data)
            ablation["legacy_20feat_k1_test_gates"] = evaluate_gate_medians(mlp_k1, X_test[:, :20], test_data)

        trained_model, final_metrics = train_think_mlp(
            X_train,
            train_data,
            X_val,
            val_data,
            num_components=args.num_components,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            history_noise_std=args.history_noise_std,
            history_dropout=args.history_dropout,
        )
        if args.calibrate_premove_bias:
            pm_cal = calibrate_premove_bias(trained_model, X_val, val_data)
            final_metrics = evaluate_mlp(trained_model, X_val, val_data)
            print(
                f"Calibrated premove bias on val: delta={pm_cal['delta']:+.4f} "
                f"({pm_cal['val_pred_before_pct']:.2f}% -> {pm_cal['val_pred_after_pct']:.2f}%, target {pm_cal['val_actual_pm_pct']:.2f}%)",
                flush=True,
            )
        print(f"Final ThinkTimeMLP (26 feat, K={args.num_components}) -> val_nll={final_metrics['nll']:.4f} (K=1 20f: {k1_val['nll']:.4f}, baseline: {base_stats['nll']:.4f}) | val_mae={final_metrics['mae']:.2f}s", flush=True)

        val_gates = evaluate_gate_medians(trained_model, X_val, val_data)
        test_metrics = None
        test_base = None
        test_gates = None
        if test_data is not None and X_test is not None:
            test_base = compute_ply_baseline(train_data, test_data)
            test_metrics = evaluate_mlp(trained_model, X_test, test_data)
            test_gates = evaluate_gate_medians(trained_model, X_test, test_data)
            print(
                f"UNTOUCHED TEST ThinkTimeMLP -> test_nll={test_metrics['nll']:.4f} (K=1 20f: {ablation['legacy_20feat_k1_test']['nll']:.4f}, baseline: {test_base['nll']:.4f}) | "
                f"test_mae={test_metrics['mae']:.2f}s (baseline {test_base['mae']:.2f}s)",
                flush=True,
            )
            for k, v in test_gates.items():
                print(f"  Test {k:>18s} (n={v['n']:4d}): actual={v['actual_med']:.2f}s | det={v['det_med']:.2f}s | sampled={v['sampled_med']:.2f}s (uncapped={v['raw_sampled_med']:.2f}s)", flush=True)
        model_version = 2

    feat_names_used = list(FEATURE_NAMES[:target_feat_dim])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": model_version,
            "arch": args.arch,
            "hidden_dim": args.hidden_dim if args.arch == "gru" else 0,
            "num_components": args.num_components,
            "sigma_clip": sigma_clip,
            "allow_move1_premove": allow_move1_pm,
            "state_dict": trained_model.state_dict(),
            "feature_names": feat_names_used,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "log_eps": LOG_EPS,
            "val_metrics": final_metrics,
            "baseline_metrics": base_stats,
            "val_gates": val_gates,
            "test_metrics": test_metrics,
            "test_baseline_metrics": test_base,
            "test_gates": test_gates,
            "ablation": ablation,
        },
        args.output,
    )
    report = {
        "version": model_version,
        "arch": args.arch,
        "hidden_dim": args.hidden_dim if args.arch == "gru" else 0,
        "num_components": args.num_components,
        "num_features": target_feat_dim,
        "sigma_clip": sigma_clip,
        "allow_move1_premove": allow_move1_pm,
        "val_metrics": final_metrics,
        "baseline_metrics": base_stats,
        "val_gates": val_gates,
        "test_metrics": test_metrics,
        "test_baseline_metrics": test_base,
        "test_gates": test_gates,
        "ablation": ablation,
        "premove_bias_calibration": pm_cal,
        "run_config": build_run_config(
            data_files={
                "train_jsonl": args.train_jsonl,
                "val_jsonl": args.val_jsonl,
                "test_jsonl": None if args.skip_test_eval else args.test_jsonl,
            },
            seed=42,
            weight_decay=2e-4 if args.arch == "gru" else 1e-4,
            lr_schedule="cosine_annealing" if args.arch == "gru" else "constant_adamw",
            epochs=args.epochs,
            init_checkpoint=str(args.checkpoint),
            extra={
                "arch": args.arch,
                "hidden_dim": args.hidden_dim if args.arch == "gru" else None,
                "num_components": args.num_components,
                "batch_size": (args.batch_size if args.batch_size <= 256 else 64) if args.arch == "gru" else args.batch_size,
                "lr": args.lr,
                "history_noise_std": args.history_noise_std,
                "history_dropout": args.history_dropout,
                "sigma_clip": sigma_clip,
                "allow_move1_premove": allow_move1_pm,
                "calibrate_premove_bias": bool(args.calibrate_premove_bias),
            },
        ),
    }
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    args.report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.mlflow:
        from pipeline.mlflow_sync import OptionalMlflowLogger

        run_label = args.output.stem
        with OptionalMlflowLogger(
            enabled=True,
            experiment="chess-timing-and-cadence",
            run_name=run_label,
            tracking_uri=args.mlflow_uri,
            tags={"registry_run_id": run_label, "kind": "think_time", "source": "live_train"},
        ) as ml_log:
            ml_log.log_params(report["run_config"])
            ml_log.log_metrics(final_metrics, prefix="val")
            ml_log.log_metrics(val_gates, prefix="val.gates")
            if test_metrics is not None:
                ml_log.log_metrics(test_metrics, prefix="test")
            if test_gates is not None:
                ml_log.log_metrics(test_gates, prefix="test.gates")
    print(f"Saved think-time model to {args.output} and report to {args.report_json}", flush=True)


if __name__ == "__main__":
    main()
