"""Unit tests for Phase 1 analytics parsers: termination, openings, clocks, and sessionization."""

from pipeline.clocks import compute_think_time, format_time_control, parse_time_control
from analytics.parsers.openings import parse_opening_slug
from analytics.parsers.termination import (
    normalize_pgn_termination,
    normalize_pubapi_termination,
    resolve_outcome_and_termination,
)


def test_pubapi_terminations():
    assert normalize_pubapi_termination("win", "resigned") == ("win", "resignation")
    assert normalize_pubapi_termination("checkmated", "win") == ("loss", "checkmate")
    assert normalize_pubapi_termination("timeout", "win") == ("loss", "timeout")
    assert normalize_pubapi_termination("win", "abandoned") == ("win", "abandoned")
    assert normalize_pubapi_termination("stalemate", "stalemate") == ("draw", "stalemate")
    assert normalize_pubapi_termination("repetition", "repetition") == ("draw", "repetition")
    assert normalize_pubapi_termination("insufficient", "insufficient") == ("draw", "insufficient")
    assert normalize_pubapi_termination("timevsinsufficient", "timevsinsufficient") == ("draw", "timeout_vs_insufficient")
    assert normalize_pubapi_termination("50move", "50move") == ("draw", "50move")
    assert normalize_pubapi_termination("agreed", "agreed") == ("draw", "agreed")


def test_pgn_termination_fallbacks():
    assert resolve_outcome_and_termination("1-0", True, "PlayerA won by resignation") == ("win", "resignation")
    assert resolve_outcome_and_termination("0-1", True, "Foo won on time") == ("loss", "timeout")
    assert resolve_outcome_and_termination("0-1", False, "PlayerA won by checkmate") == ("win", "checkmate")
    assert resolve_outcome_and_termination("1-0", True, "PlayerA won - game abandoned") == ("win", "abandoned")
    assert resolve_outcome_and_termination("1/2-1/2", True, "Game drawn by timeout vs insufficient material") == (
        "draw",
        "timeout_vs_insufficient",
    )
    assert normalize_pgn_termination("Game drawn by 50-move rule", "draw") == "50move"


def test_opening_slug_parsing():
    fam, var = parse_opening_slug(
        "B07",
        "https://www.chess.com/openings/Pirc-Defense-Modern-Defense-Geller-System-2...g6",
    )
    assert fam == "Pirc Defense"
    assert "Pirc Defense Modern Defense Geller System" in var

    fam2, var2 = parse_opening_slug(
        "C47",
        "https://www.chess.com/openings/Four-Knights-Game-Scotch-Variation-4...exd4",
    )
    assert fam2 == "Four Knights Game"
    assert "C47:" in var2


def test_clock_math():
    assert parse_time_control("180") == (180.0, 0.0)
    assert parse_time_control("180+2") == (180.0, 2.0)
    assert format_time_control(180, 0) == "3+0"
    assert format_time_control(180, 2) == "3+2"

    assert compute_think_time(180.0, 180.0, 180.0, 0.0) == (0.0, True, True)
    assert compute_think_time(300.0, 305.0, 300.0, 5.0) == (0.0, True, True)
    assert compute_think_time(300.0, 297.4, 300.0, 5.0) == (7.6, False, True)
    assert compute_think_time(100.0, None, 180.0, 0.0) == (None, False, False)
