"""Unit tests for Phase 2 clock math and dataset splitting."""

import importlib.util
from pathlib import Path


def _load_mod():
    spec = importlib.util.spec_from_file_location("prep", Path("pipeline/02_prepare_dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_parse_time_control():
    mod = _load_mod()
    assert mod.parse_time_control("180") == (180.0, 0.0)
    assert mod.parse_time_control("180+2") == (180.0, 2.0)
    assert mod.parse_time_control("300+5") == (300.0, 5.0)


def test_compute_think_time_no_increment():
    mod = _load_mod()
    think, premove, valid = mod.compute_think_time(180.0, 180.0, 180.0, 0.0)
    assert (think, premove, valid) == (0.0, True, True)

    think, premove, valid = mod.compute_think_time(179.2, 174.0, 180.0, 0.0)
    assert (think, premove, valid) == (5.2, False, True)


def test_compute_think_time_with_increment():
    mod = _load_mod()
    # Real Chess.com 300+5 sample: White move 1 -> clk 305.0 (0s think + 5s inc)
    think, premove, valid = mod.compute_think_time(300.0, 305.0, 300.0, 5.0)
    assert (think, premove, valid) == (0.0, True, True)

    # Black move 1 -> clk 297.4 (300 - 7.6 + 5)
    think, premove, valid = mod.compute_think_time(300.0, 297.4, 300.0, 5.0)
    assert (think, premove, valid) == (7.6, False, True)


def test_compute_think_time_invalid_cases():
    mod = _load_mod()
    assert mod.compute_think_time(180.0, None, 180.0, 0.0) == (None, False, False)
    assert mod.compute_think_time(100.0, 120.0, 180.0, 0.0) == (None, False, False)
