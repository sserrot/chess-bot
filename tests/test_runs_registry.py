"""Tests for pipeline/runs_registry.py determinism, hygiene, and README-to-runs.json consistency (Round 9 Step 8e)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pipeline.runs_registry import (
    VALID_STATUSES,
    render_runs_markdown,
    write_registry,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
RUNS_JSON = REPO_ROOT / "results" / "runs.json"
RUNS_MD = REPO_ROOT / "results" / "RUNS.md"
README_MD = REPO_ROOT / "README.md"


def _collect_numeric_tokens(obj: Any, out: set[str]) -> None:
    """Recursively collect canonical string representations of every numeric value in a JSON object."""
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        out.add(str(obj))
        for digits in (0, 1, 2, 3, 4):
            s = f"{v:.{digits}f}"
            out.add(s)
            out.add(f"{abs(v):.{digits}f}")
            out.add(f"{v:+.{digits}f}")
            # Also allow comma-grouped ints
            if digits == 0 and abs(v) >= 1000:
                out.add(f"{int(round(v)):,}")
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_numeric_tokens(val, out)
    elif isinstance(obj, list):
        for val in obj:
            _collect_numeric_tokens(val, out)


def test_runs_registry_is_deterministic_on_synthetic_artifacts(tmp_path: Path):
    art = tmp_path / "artifacts"
    art.mkdir()
    sample_eval = {
        "arm": "head_nc3",
        "checkpoint": "artifacts/maia3_head_nc3_best.pt",
        "headline": {"n": 100, "nll": 1.14, "top1": 62.26, "top3": 86.0},
        "headline_ci": {"top1_ci95": [61.58, 62.91], "gain_top1": 4.48, "gain_top1_ci95": [4.07, 4.88], "gain_nll": -0.1415},
        "all_moves": {"n": 110, "nll": 1.21, "top1": 61.22, "top3": 85.0},
        "moves_11_plus": {"n": 80, "nll": 1.25, "top1": 57.9, "top3": 84.0},
        "moves_11_plus_ci": {"gain_top1": 0.97, "gain_top1_ci95": [0.54, 1.38], "gain_nll": -0.03, "gain_nll_ci95": [-0.04, -0.02]},
        "opening_slices": {
            "white_nc3_moves_1_10": {"n_games": 10, "n": 20, "top1": 76.93, "nll": 0.7866},
            "black_moves_1_10": {"n_games": 10, "n": 20, "top1": 82.48, "nll": 0.5874},
        },
        "train_info": {
            "mode": "head",
            "trainable_params": 132096,
            "best_epoch": 3,
            "best_val": {"nll": 1.0777, "m11_nll": 1.2383},
            "epochs": [{"epoch": 1, "wall_sec": 22.1}],
        },
    }
    (art / "eval_head_nc3.json").write_text(json.dumps(sample_eval), encoding="utf-8")

    j1, m1 = tmp_path / "r1.json", tmp_path / "r1.md"
    j2, m2 = tmp_path / "r2.json", tmp_path / "r2.md"
    write_registry(artifacts_dir=art, test_jsonl=tmp_path / "missing.jsonl", out_json=j1, out_md=m1)
    write_registry(artifacts_dir=art, test_jsonl=tmp_path / "missing.jsonl", out_json=j2, out_md=m2)

    assert j1.read_text(encoding="utf-8") == j2.read_text(encoding="utf-8")
    assert m1.read_text(encoding="utf-8") == m2.read_text(encoding="utf-8")


def test_tracked_registry_matches_rendered_markdown_and_is_clean():
    assert RUNS_JSON.exists(), "results/runs.json must be tracked"
    assert RUNS_MD.exists(), "results/RUNS.md must be tracked"

    raw_json = RUNS_JSON.read_text(encoding="utf-8")
    raw_md = RUNS_MD.read_text(encoding="utf-8")
    reg = json.loads(raw_json)

    # Rendering RUNS.md from runs.json is deterministic and matches the tracked file byte-for-byte
    assert render_runs_markdown(reg) == raw_md

    # No personal/host absolute paths or accidental 'None' strings
    for label, txt in (("runs.json", raw_json), ("RUNS.md", raw_md)):
        for forbidden in ("C:\\Users", "C:/Users", "/Users/", "/home/"):
            assert forbidden not in txt, f"Forbidden host path {forbidden!r} found in {label}"
    assert "None" not in raw_md, "Unformatted None found in results/RUNS.md"

    # Required statuses & historical/skipped/rejected records are present
    ids = {r["id"]: r for r in reg["runs"]}
    for r in reg["runs"]:
        assert r["status"] in VALID_STATUSES
        assert r["reason"]

    for expected_id in (
        "generic",
        "head_nc3",
        "last2_nc3",
        "last4_nc3",
        "full_nc3",
        "full_nc3_base",
        "full_nc3_kl010_all",
        "release_kl010_all",
        "maia3_23m_browser_feasibility",
        "maia3_79m_browser_feasibility",
        "pre_rule_head",
        "pre_rule_full",
        "baseline_elo_sweep",
        "lora_round8_skip",
        "onnx_int8_quant_gate",
        "release_check_t035",
        "think_time_k1_20f",
        "think_time_heldout_k3",
        "think_time_kl010_heldout_k3",
        "think_time_opp_k3",
        "timing_discriminator_kl010_all",
        "resignation_legacy_rule",
        "resignation_refit_cand_c",
    ):
        assert expected_id in ids, f"Missing required run id {expected_id!r} in results/runs.json"


def test_readme_evaluation_numbers_match_runs_json():
    """Verify every headline metric in README.md's Evaluation Results section matches results/runs.json."""
    reg = json.loads(RUNS_JSON.read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in reg["runs"]}
    readme = README_MD.read_text(encoding="utf-8")

    # Extract Evaluation Results section
    m = re.search(r"## Evaluation Results.*?(?=\n## Fork for Yourself)", readme, flags=re.S)
    assert m is not None, "Could not locate Evaluation Results section in README.md"
    eval_section = m.group(0)

    # 1. Exact key checks tying README tables & bullets directly to results/runs.json records
    full = by_id["full_nc3_base"]
    champ = by_id["full_nc3_kl010_all"]
    head = by_id["head_nc3"]
    gen = by_id["generic"]
    assert f"{gen['test']['headline_top1']:.2f}%" in eval_section
    assert f"{gen['test']['headline_nll']:.4f}" in eval_section
    assert f"{head['test']['headline_top1']:.2f}%" in eval_section
    assert f"{head['test']['headline_nll']:.4f}" in eval_section
    assert f"{full['test']['headline_top1']:.2f}%" in eval_section
    assert f"{full['test']['headline_nll']:.4f}" in eval_section
    assert f"+{full['test']['moves_11_plus_gain_top1']:.2f}pp" in eval_section
    assert f"{champ['test']['headline_top1']:.2f}%" in eval_section
    assert f"{champ['test']['headline_nll']:.4f}" in eval_section
    assert f"+{champ['test']['moves_11_plus_gain_top1']:.2f}pp" in eval_section

    # Every row of the Per-Move-Number table in README matches both full_nc3_base and chosen full_nc3_kl010_all
    for row in full["test"]["per_move_table"]:
        assert f"{row['arm_top1']:.2f}%" in eval_section
        assert f"{row['generic_top1']:.2f}%" in eval_section
        assert f"{row['arm_nll']:.4f}" in eval_section
    for row in champ["test"]["per_move_table"]:
        assert f"{row['arm_top1']:.2f}%" in eval_section
        assert f"{row['arm_nll']:.4f}" in eval_section

    # 2. Broad numeric audit: every decimal metric across the entire Evaluation Results section (tables + bullets) appears in runs.json
    tokens: set[str] = set()
    _collect_numeric_tokens(reg, tokens)

    missing: list[str] = []
    for ln in eval_section.splitlines():
        for num in re.findall(r"(?<![a-zA-Z0-9_])[+-]?\d+\.\d+(?![a-zA-Z0-9_])", ln):
            # Skip scientific-notation mantissas (e.g. 7.16e-6) and literal version/ratio tokens like 0.00e+0
            if re.search(rf"{re.escape(num)}e[+-]?\d+", ln):
                continue
            if num not in tokens:
                missing.append(f"{num} in: {ln[:90]}")
    assert not missing, "README evaluation numbers missing from results/runs.json:\n" + "\n".join(missing)
