"""Unit & regression tests for fail-closed validation-only promotion gate in pipeline/benchmark_arm.py."""

from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.benchmark_arm import evaluate_promotion_gate, resolve_champion_artifacts


def _sample_inputs():
    champ_eval = {
        "eval_split": "val",
        "train_info": {"best_val": {"m11_nll": 1.1976, "nll": 1.0344}},
        "wdl_drift": {"mean_abs_diff": 0.0155},
    }
    cand_eval = {
        "eval_split": "val",
        "train_info": {"best_val": {"m11_nll": 1.1950, "nll": 1.0320}},
        "wdl_drift": {"mean_abs_diff": 0.0140},
    }
    paired_eval = {
        "eval_split": "val",
        "moves_11_plus": {"diff_nll": -0.0020, "diff_top1": 0.12},
        "standard_slices": {
            "phase": {
                "middlegame": {"diff_nll": -0.0025},
                "endgame": {"diff_nll": -0.0015},
            },
            "familiarity": {"novel_lt5": {"diff_nll": -0.0022}},
        },
    }
    cand_sp = {
        "match_score_pct": 49.40,
        "match_score_ci95": [47.30, 51.50],
        "openings": {
            "white_2Nc3_after_1e4": {"pct": 99.2},
            "black_1g6_after_1e4_or_1d4": {"pct": 96.4},
        },
    }
    cand_m11 = {"match_score_pct": 50.20, "match_score_ci95": [47.30, 53.00]}
    style_sp = {
        "summary_gates": {"all_gated_traits": {"median_abs_err_from_1": 0.250}},
        "paired_vs_arm_b": {"match_score": {"diff_pct": 1.42}},
    }
    style_m11 = {
        "summary_gates": {"all_gated_traits": {"median_abs_err_from_1": 0.090, "n_overshoot_gt_1_5": 0}},
        "paired_vs_arm_b": {"match_score": {"diff_pct": 0.50}},
    }
    champ_sp = {"match_score_pct": 47.98, "match_score_ci95": [46.02, 50.02]}
    champ_style_sp = {"summary_gates": {"all_gated_traits": {"median_abs_err_from_1": 0.302}}}
    return cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp


def test_promotion_gate_promotes_pareto_improvement():
    cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
    res = evaluate_promotion_gate(
        cand_eval=cand_eval,
        champ_eval=champ_eval,
        paired_eval=paired_eval,
        cand_startpos=cand_sp,
        cand_move11=cand_m11,
        cand_style_startpos=style_sp,
        cand_style_move11=style_m11,
        champ_startpos=champ_sp,
        champ_style_startpos=champ_style_sp,
    )
    assert res["verdict"] == "PROMOTE"
    assert res["missing_measurements"] == []
    assert res["failed_gates"] == []


def test_promotion_gate_rejects_strength_regression_like_lora():
    cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
    cand_sp["match_score_pct"] = 45.02
    cand_sp["match_score_ci95"] = [43.03, 46.92]
    style_sp["paired_vs_arm_b"]["match_score"]["diff_pct"] = -2.96
    res = evaluate_promotion_gate(
        cand_eval=cand_eval,
        champ_eval=champ_eval,
        paired_eval=paired_eval,
        cand_startpos=cand_sp,
        cand_move11=cand_m11,
        cand_style_startpos=style_sp,
        cand_style_move11=style_m11,
        champ_startpos=champ_sp,
        champ_style_startpos=champ_style_sp,
    )
    assert res["verdict"] == "REJECT"
    assert res["missing_measurements"] == []
    assert res["gates"]["strength_ok"] is False


def test_promotion_gate_rejects_no_improvement_over_champion():
    cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
    cand_eval["train_info"]["best_val"] = {"m11_nll": 1.1980, "nll": 1.0346}
    cand_sp["match_score_pct"] = 48.10
    style_sp["summary_gates"]["all_gated_traits"]["median_abs_err_from_1"] = 0.295
    res = evaluate_promotion_gate(
        cand_eval=cand_eval,
        champ_eval=champ_eval,
        paired_eval=paired_eval,
        cand_startpos=cand_sp,
        cand_move11=cand_m11,
        cand_style_startpos=style_sp,
        cand_style_move11=style_m11,
        champ_startpos=champ_sp,
        champ_style_startpos=champ_style_sp,
    )
    assert res["verdict"] == "REJECT"
    assert res["gates"]["any_improvement"] is False


def test_promotion_gate_returns_incomplete_when_mandatory_measurements_missing():
    # Regression test: removing WDL drift, standard slices, rollouts, style evals, or champion reference
    # must NEVER silently pass or return PROMOTE — every missing case must return INCOMPLETE.
    cases = [
        ("wdl_drift", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: c.pop("wdl_drift")),
        ("standard_slices", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: p.pop("standard_slices")),
        ("cand_startpos", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
        ("cand_move11", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
        ("cand_style_startpos", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
        ("cand_style_move11", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
        ("champ_startpos", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
        ("champ_style_startpos", lambda c, ch, p, sp, m11, ssp, sm11, chsp, chssp: None),
    ]
    for label, mutate in cases:
        cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
        mutate(cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp)
        res = evaluate_promotion_gate(
            cand_eval=cand_eval,
            champ_eval=champ_eval,
            paired_eval=paired_eval,
            cand_startpos=None if label == "cand_startpos" else cand_sp,
            cand_move11=None if label == "cand_move11" else cand_m11,
            cand_style_startpos=None if label == "cand_style_startpos" else style_sp,
            cand_style_move11=None if label == "cand_style_move11" else style_m11,
            champ_startpos=None if label == "champ_startpos" else champ_sp,
            champ_style_startpos=None if label == "champ_style_startpos" else champ_style_sp,
        )
        assert res["verdict"] == "INCOMPLETE", f"Expected INCOMPLETE when {label} is missing, got {res}"
        assert res["missing_measurements"], f"Expected non-empty missing_measurements for {label}"


def test_promotion_gate_uses_dynamic_champion_thresholds_not_hardcoded():
    cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
    # Suppose the active champion already has tight startpos style |c-1|=0.240; candidate at 0.300 (> 0.240+0.03)
    # must REJECT even though 0.300 would have passed against the old hardcoded 0.338 default.
    champ_style_sp["summary_gates"]["all_gated_traits"]["median_abs_err_from_1"] = 0.240
    style_sp["summary_gates"]["all_gated_traits"]["median_abs_err_from_1"] = 0.300
    res = evaluate_promotion_gate(
        cand_eval=cand_eval,
        champ_eval=champ_eval,
        paired_eval=paired_eval,
        cand_startpos=cand_sp,
        cand_move11=cand_m11,
        cand_style_startpos=style_sp,
        cand_style_move11=style_m11,
        champ_startpos=champ_sp,
        champ_style_startpos=champ_style_sp,
    )
    assert res["verdict"] == "REJECT"
    assert res["gates"]["style_ok"] is False
    assert res["champion_reference"]["startpos_abs_err_from_1"] == 0.240


def test_promotion_gate_refuses_locked_test_split():
    for field in ("cand_eval", "champ_eval", "paired_eval"):
        cand_eval, champ_eval, paired_eval, cand_sp, cand_m11, style_sp, style_m11, champ_sp, champ_style_sp = _sample_inputs()
        if field == "cand_eval":
            cand_eval["eval_split"] = "test"
        elif field == "champ_eval":
            champ_eval["eval_split"] = "test"
        else:
            paired_eval["eval_split"] = "test"
        with pytest.raises(ValueError, match="locked test set"):
            evaluate_promotion_gate(
                cand_eval=cand_eval,
                champ_eval=champ_eval,
                paired_eval=paired_eval,
                cand_startpos=cand_sp,
                cand_move11=cand_m11,
                cand_style_startpos=style_sp,
                cand_style_move11=style_m11,
                champ_startpos=champ_sp,
                champ_style_startpos=champ_style_sp,
            )


def test_resolve_champion_artifacts_uses_requested_champion(tmp_path: Path):
    art = resolve_champion_artifacts(tmp_path, "full_nc3_kl010_all")
    assert art["val_eval_json"] == tmp_path / "val_eval_full_nc3_kl010_all.json"
    assert art["startpos_jsonl"] == tmp_path / "rollout_full_nc3_kl010_all_startpos.jsonl"
    assert art["val_move11_jsonl"] == tmp_path / "rollout_full_nc3_kl010_all_val_move11.jsonl"
    assert art["style_val_startpos_json"] == tmp_path / "style_val_startpos_full_nc3_kl010_all_r9.json"

    # Legacy alias only applies to full_nc3_base when canonical file is absent
    legacy_sp = tmp_path / "rollout_full_startpos.jsonl"
    legacy_sp.write_text("", encoding="utf-8")
    art_base = resolve_champion_artifacts(tmp_path, "full_nc3_base")
    assert art_base["startpos_jsonl"] == legacy_sp
