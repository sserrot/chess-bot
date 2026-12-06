"""Shared clock parsing and think-time math used by both analytics and Maia-3 pipelines."""

from __future__ import annotations


def parse_time_control(tc: str) -> tuple[float, float]:
    """Parse Chess.com TimeControl ('180' or '180+2') into (base_sec, inc_sec)."""
    tc = (tc or "").strip()
    if not tc or tc == "-":
        return 180.0, 0.0
    if "+" in tc:
        base_s, inc_s = tc.split("+", 1)
        return float(base_s), float(inc_s)
    return float(tc), 0.0


def format_time_control(base_sec: float, inc_sec: float) -> str:
    """Format (base_sec, inc_sec) as standard blitz string e.g. '3+0' or '3+2'."""
    b = int(round(base_sec))
    inc = int(round(inc_sec))
    if b % 60 == 0:
        return f"{b // 60}+{inc}"
    return f"{b}s+{inc}"


def compute_think_time(
    prev_clk: float,
    curr_clk: float | None,
    base_sec: float,
    inc_sec: float,
) -> tuple[float | None, bool, bool]:
    """Compute elapsed think time in seconds, is_premove, and is_clock_valid.

    Verified against Chess.com PGN exports: increment is applied starting on move 1.
    """
    if curr_clk is None:
        return None, False, False
    raw = prev_clk - curr_clk + inc_sec
    if raw < -0.5 or raw > base_sec + inc_sec + 1.0:
        return None, False, False
    think = max(0.0, raw)
    is_premove = think <= 0.15
    return round(think, 3), is_premove, True
