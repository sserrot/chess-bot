"""Canonical termination normalization from PubAPI result codes and PGN headers."""

from __future__ import annotations

CANONICAL_TERMINATIONS = {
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
}

PUBAPI_RESULT_MAP = {
    "checkmated": "checkmate",
    "resigned": "resignation",
    "timeout": "timeout",
    "abandoned": "abandoned",
    "stalemate": "stalemate",
    "repetition": "repetition",
    "insufficient": "insufficient",
    "timevsinsufficient": "timeout_vs_insufficient",
    "50move": "50move",
    "agreed": "agreed",
}


def normalize_pubapi_termination(self_result: str | None, oppo_result: str | None) -> tuple[str, str] | None:
    """Return (outcome, canonical_termination) from Chess.com PubAPI white/black result strings."""
    if not self_result or not oppo_result:
        return None
    s = self_result.strip().lower()
    o = oppo_result.strip().lower()

    if s == "win":
        return "win", PUBAPI_RESULT_MAP.get(o, "other")
    if o == "win":
        return "loss", PUBAPI_RESULT_MAP.get(s, "other")
    if s in PUBAPI_RESULT_MAP:
        return "draw", PUBAPI_RESULT_MAP[s]
    if o in PUBAPI_RESULT_MAP:
        return "draw", PUBAPI_RESULT_MAP[o]
    return None


def normalize_pgn_termination(term_header: str, outcome: str) -> str:
    """Fallback normalization from English PGN [Termination] header."""
    t = (term_header or "").strip().lower()
    if "timeout vs insufficient" in t or "time vs insufficient" in t:
        return "timeout_vs_insufficient"
    if "checkmate" in t:
        return "checkmate"
    if "resignation" in t or "resigned" in t:
        return "resignation"
    if "won on time" in t or "timeout" in t:
        return "timeout"
    if "abandoned" in t or "double forfeit" in t:
        return "abandoned"
    if "stalemate" in t:
        return "stalemate"
    if "repetition" in t:
        return "repetition"
    if "insufficient material" in t:
        return "insufficient"
    if "50-move" in t or "50 move" in t:
        return "50move"
    if "agreement" in t:
        return "agreed"
    return "other"


def resolve_outcome_and_termination(
    pgn_result: str,
    player_is_white: bool,
    term_header: str,
    pubapi_white_result: str | None = None,
    pubapi_black_result: str | None = None,
) -> tuple[str, str]:
    """Normalize outcome ('win'|'loss'|'draw') and canonical termination using PubAPI first, PGN fallback."""
    if pubapi_white_result and pubapi_black_result:
        s_res = pubapi_white_result if player_is_white else pubapi_black_result
        o_res = pubapi_black_result if player_is_white else pubapi_white_result
        mapped = normalize_pubapi_termination(s_res, o_res)
        if mapped is not None:
            return mapped

    if pgn_result == "1-0":
        outcome = "win" if player_is_white else "loss"
    elif pgn_result == "0-1":
        outcome = "win" if not player_is_white else "loss"
    else:
        outcome = "draw"

    return outcome, normalize_pgn_termination(term_header, outcome)
