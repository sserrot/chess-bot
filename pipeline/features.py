"""Shared think-time feature builder used identically by training and runtime inference."""

from __future__ import annotations

import math

FEATURE_NAMES = [
    "policy_entropy",
    "top1_prob",
    "prob_gap",
    "wdl_win_prob",
    "num_legal_moves",
    "ply",
    "in_check",
    "is_capture",
    "is_recapture",
    "gives_check",
    "is_promotion",
    "total_material",
    "self_clk_sec",
    "oppo_clk_sec",
    "clk_ratio",
    "clk_diff",
    "base_sec",
    "inc_sec",
    "self_prev_think_sec",
    "oppo_prev_think_sec",
    # Causal rhythm / cadence features from prior own moves in the current game
    "self_prev2_think_sec",
    "self_prev3_think_sec",
    "self_prev4_think_sec",
    "self_think_ema5_sec",
    "self_fast_streak",
    "self_long_think_count",
    # Causal log-space & regime-transition features for sequential ThinkTimeGRU (v3)
    "log_self_prev_think",
    "log_oppo_prev_think",
    "prev_was_premove",
    "prev_was_deep",
    "moves_since_deep",
    "is_opening_move1",
]

LOG_THINK_EPS = 0.05


def compute_rhythm_features(self_think_history: list[float] | None) -> tuple[float, float, float, float, float, float]:
    """Compute 6 causal pacing/rhythm features from own prior think times (oldest -> newest)."""
    if not self_think_history:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    n = len(self_think_history)
    prev2 = float(self_think_history[-2]) if n >= 2 else 0.0
    prev3 = float(self_think_history[-3]) if n >= 3 else 0.0
    prev4 = float(self_think_history[-4]) if n >= 4 else 0.0
    tail5 = self_think_history[-5:]
    mean5 = float(sum(tail5) / len(tail5))
    fast_streak = 0
    for t in reversed(self_think_history):
        if t < 1.0:
            fast_streak += 1
            if fast_streak >= 10:
                break
        else:
            break
    long_count = min(10, sum(1 for t in self_think_history if t >= 10.0))
    return prev2, prev3, prev4, mean5, float(fast_streak), float(long_count)


def compute_regime_features(
    self_think_history: list[float] | None,
    oppo_prev_think_sec: float,
    ply: int,
) -> tuple[float, float, float, float, float, float]:
    """Compute 6 causal log-space & regime-transition features matching ThinkTimeGRU (v3)."""
    if self_think_history:
        sp = float(self_think_history[-1])
        log_self_prev = math.log(max(0.0, sp) + LOG_THINK_EPS)
        prev_was_pm = 1.0 if sp <= 0.15 else 0.0
        prev_was_deep = 1.0 if sp >= 8.0 else 0.0
        moves_since_deep = 10.0
        for back, t in enumerate(reversed(self_think_history), 1):
            if t >= 8.0:
                moves_since_deep = float(min(10, back))
                break
    else:
        log_self_prev = 0.0
        prev_was_pm = 0.0
        prev_was_deep = 0.0
        moves_since_deep = 10.0
    log_oppo_prev = math.log(max(0.0, float(oppo_prev_think_sec)) + LOG_THINK_EPS) if int(ply) >= 1 else 0.0
    is_opening_move1 = 1.0 if int(ply) < 2 else 0.0
    return log_self_prev, log_oppo_prev, prev_was_pm, prev_was_deep, moves_since_deep, is_opening_move1


def build_think_features(
    *,
    policy_entropy: float,
    top1_prob: float,
    prob_gap: float,
    wdl_win_prob: float,
    num_legal_moves: int,
    ply: int,
    in_check: bool,
    is_capture: bool,
    is_recapture: bool,
    gives_check: bool,
    is_promotion: bool,
    total_material: int,
    self_clk_sec: float,
    oppo_clk_sec: float,
    base_sec: float,
    inc_sec: float,
    self_prev_think_sec: float,
    oppo_prev_think_sec: float,
    self_think_history: list[float] | None = None,
) -> list[float]:
    """Return ordered 32-element float feature vector matching FEATURE_NAMES."""
    clk_ratio = float(self_clk_sec) / max(1.0, float(base_sec))
    clk_diff = float(self_clk_sec) - float(oppo_clk_sec)
    hist = self_think_history
    if hist is None and self_prev_think_sec > 0.0:
        hist = [float(self_prev_think_sec)]
    prev2, prev3, prev4, mean5, fast_streak, long_count = compute_rhythm_features(hist)
    log_sp, log_op, prev_pm, prev_deep, moves_since_deep, is_m1 = compute_regime_features(
        hist, oppo_prev_think_sec, ply
    )
    return [
        float(policy_entropy),
        float(top1_prob),
        float(prob_gap),
        float(wdl_win_prob),
        float(num_legal_moves),
        float(ply),
        1.0 if in_check else 0.0,
        1.0 if is_capture else 0.0,
        1.0 if is_recapture else 0.0,
        1.0 if gives_check else 0.0,
        1.0 if is_promotion else 0.0,
        float(total_material),
        float(self_clk_sec),
        float(oppo_clk_sec),
        clk_ratio,
        clk_diff,
        float(base_sec),
        float(inc_sec),
        float(self_prev_think_sec),
        float(oppo_prev_think_sec),
        prev2,
        prev3,
        prev4,
        mean5,
        fast_streak,
        long_count,
        log_sp,
        log_op,
        prev_pm,
        prev_deep,
        moves_since_deep,
        is_m1,
    ]


def policy_signals_from_masked_logits(
    masked_logits: "torch.Tensor",
    value_logits: "torch.Tensor",
) -> tuple[float, float, float, float]:
    """Compute (entropy, top1_prob, p1_minus_p2_gap, wdl_win_prob) for a single position."""
    import torch

    probs = torch.softmax(masked_logits.float(), dim=-1)
    top2 = torch.topk(probs, k=min(2, probs.numel())).values
    top1 = float(top2[0].item())
    top2_val = float(top2[1].item()) if top2.numel() > 1 else 0.0
    gap = max(0.0, top1 - top2_val)

    pos_probs = probs[probs > 1e-12]
    entropy = float(-(pos_probs * torch.log(pos_probs)).sum().item()) if pos_probs.numel() > 0 else 0.0
    wdl_probs = torch.softmax(value_logits.float(), dim=-1)
    # In maia3/uci.py: value logits order is [loss, draw, win]
    win_prob = float(wdl_probs[2].item())
    if not math.isfinite(entropy):
        entropy = 0.0
    return entropy, top1, gap, win_prob
