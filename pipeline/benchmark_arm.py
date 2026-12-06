#!/usr/bin/env python3
"""Automated validation-only multi-axis benchmark harness and fail-closed promotion gate.

Three-stage evaluation isolation:
  - Stage 1 (Training):   Fit candidate on data/train.jsonl (selecting best epoch on val).
  - Stage 2 (Validation): This harness evaluates candidate vs. champion strictly on data/val.jsonl
                          (all 5 standard slices + WDL drift), startpos rollouts (compared against
                          train+val real games only), and val-seeded move-11 rollouts/style.
                          Returns PROMOTE, REJECT, or INCOMPLETE (fail-closed if any mandatory
                          measurement is missing). Never gates on locked data/test.jsonl.
  - Stage 3 (Locked Test): Only run independently AFTER validation PROMOTE (either via explicit
                          --eval-locked-test-on-promote or standalone pipeline/eval_suite.py).
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import traceback
from pathlib import Path
from typing import Any

import torch
from maia3.utils import get_all_possible_moves, seed_everything

from pipeline.common import build_run_config, relativize_path_str
from pipeline.eval_suite import compare_arms, count_train_positions, evaluate_arm_report
from pipeline.runs_registry import write_registry

_er = importlib.import_module("pipeline.eval_rollouts")
_sf = importlib.import_module("pipeline.style_fingerprint")
_ft = importlib.import_module("pipeline.03_finetune_maia3")

LEGACY_CHAMPION_ALIASES: dict[str, dict[str, str]] = {
    "full_nc3_base": {
        "startpos_json": "rollout_full_startpos.json",
        "startpos_jsonl": "rollout_full_startpos.jsonl",
        "style_startpos_json": "style_startpos_full_r9.json",
    }
}


def _as_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f == f else None  # reject NaN


def _as_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _get_nested(obj: Any, *keys: str) -> Any:
    cur = obj
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def resolve_champion_artifacts(artifacts_dir: Path, champion: str) -> dict[str, Path]:
    """Dynamically resolve all champion artifacts for a given arm name (no hardcoded champion metrics)."""
    legacy = LEGACY_CHAMPION_ALIASES.get(champion, {})

    def _pick(primary_name: str, alias_key: str | None = None) -> Path:
        p = artifacts_dir / primary_name
        if p.exists() or alias_key is None or alias_key not in legacy:
            return p
        alt = artifacts_dir / legacy[alias_key]
        return alt if alt.exists() else p

    return {
        "eval_json": artifacts_dir / f"eval_{champion}.json",
        "val_eval_json": artifacts_dir / f"val_eval_{champion}.json",
        "val_preds_npz": artifacts_dir / f"val_preds_{champion}.npz",
        "startpos_json": _pick(f"rollout_{champion}_startpos.json", "startpos_json"),
        "startpos_jsonl": _pick(f"rollout_{champion}_startpos.jsonl", "startpos_jsonl"),
        "val_move11_json": artifacts_dir / f"rollout_{champion}_val_move11.json",
        "val_move11_jsonl": artifacts_dir / f"rollout_{champion}_val_move11.jsonl",
        "style_val_startpos_json": artifacts_dir / f"style_val_startpos_{champion}_r9.json",
        "style_val_move11_json": artifacts_dir / f"style_val_move11_{champion}_r9.json",
    }


def _extract_val_nlls(eval_report: dict[str, Any] | None) -> tuple[float | None, float | None]:
    """Extract (val_m11_nll, val_nll) strictly from validation fields."""
    if not isinstance(eval_report, dict):
        return None, None
    best_val = _get_nested(eval_report, "train_info", "best_val")
    vm11 = _as_float(_get_nested(best_val, "m11_nll"))
    vnll = _as_float(_get_nested(best_val, "nll"))
    if eval_report.get("eval_split") == "val":
        if vm11 is None:
            vm11 = _as_float(_get_nested(eval_report, "moves_11_plus", "nll"))
        if vnll is None:
            vnll = _as_float(_get_nested(eval_report, "headline", "nll"))
    return vm11, vnll


def evaluate_promotion_gate(
    *,
    cand_eval: dict[str, Any] | None,
    champ_eval: dict[str, Any] | None,
    paired_eval: dict[str, Any] | None,
    cand_startpos: dict[str, Any] | None,
    cand_move11: dict[str, Any] | None,
    cand_style_startpos: dict[str, Any] | None,
    cand_style_move11: dict[str, Any] | None,
    champ_startpos: dict[str, Any] | None = None,
    champ_style_startpos: dict[str, Any] | None = None,
    champ_startpos_score: float | None = None,
    champ_style_startpos_dist: float | None = None,
) -> dict[str, Any]:
    """Fail-closed validation-only multi-axis promotion gate.

    Returns verdict in {"PROMOTE", "REJECT", "INCOMPLETE"}:
      - Raises ValueError if any eval/paired input comes from the locked "test" split.
      - Returns INCOMPLETE if any mandatory measurement is missing (never silently passes).
      - Returns PROMOTE only when all measurements are present and every gate clears.
    """
    for label, payload in (
        ("cand_eval", cand_eval),
        ("champ_eval", champ_eval),
        ("paired_eval", paired_eval),
    ):
        if isinstance(payload, dict) and payload.get("eval_split") == "test":
            raise ValueError(
                f"{label} uses eval_split='test'; promotion gating must use validation ('val') data to protect the locked test set."
            )

    missing: list[str] = []

    # 1. Validation headline & moves-11+ NLL
    c_vm11, c_vnll = _extract_val_nlls(cand_eval)
    ch_vm11, ch_vnll = _extract_val_nlls(champ_eval)
    if c_vm11 is None:
        missing.append("cand_eval.val_m11_nll")
    if ch_vm11 is None:
        missing.append("champ_eval.val_m11_nll")
    if c_vnll is None:
        missing.append("cand_eval.val_nll")
    if ch_vnll is None:
        missing.append("champ_eval.val_nll")

    val_m11_diff = round(c_vm11 - ch_vm11, 4) if (c_vm11 is not None and ch_vm11 is not None) else None
    val_nll_diff = round(c_vnll - ch_vnll, 4) if (c_vnll is not None and ch_vnll is not None) else None
    val_ok = bool(val_m11_diff is not None and val_m11_diff <= 0.0020)

    # 2. Validation slice non-regression (paired moves 11+, middlegame, endgame, novel <5)
    m11_nll_diff = _as_float(_get_nested(paired_eval, "moves_11_plus", "diff_nll"))
    mid_nll_diff = _as_float(_get_nested(paired_eval, "standard_slices", "phase", "middlegame", "diff_nll"))
    end_nll_diff = _as_float(_get_nested(paired_eval, "standard_slices", "phase", "endgame", "diff_nll"))
    nov_nll_diff = _as_float(_get_nested(paired_eval, "standard_slices", "familiarity", "novel_lt5", "diff_nll"))
    if m11_nll_diff is None:
        missing.append("paired_eval.moves_11_plus.diff_nll")
    if mid_nll_diff is None:
        missing.append("paired_eval.standard_slices.phase.middlegame.diff_nll")
    if end_nll_diff is None:
        missing.append("paired_eval.standard_slices.phase.endgame.diff_nll")
    if nov_nll_diff is None:
        missing.append("paired_eval.standard_slices.familiarity.novel_lt5.diff_nll")
    slices_no_regress = bool(
        m11_nll_diff is not None
        and mid_nll_diff is not None
        and end_nll_diff is not None
        and nov_nll_diff is not None
        and m11_nll_diff <= 0.0030
        and mid_nll_diff <= 0.0040
        and end_nll_diff <= 0.0040
        and nov_nll_diff <= 0.0040
    )

    # 3. WDL drift guardrail (mandatory; never defaults to 0.0)
    wdl_diff = _as_float(_get_nested(cand_eval, "wdl_drift", "mean_abs_diff"))
    if wdl_diff is None:
        missing.append("cand_eval.wdl_drift.mean_abs_diff")
    wdl_ok = bool(wdl_diff is not None and wdl_diff <= 0.050)

    # 4. Dynamic champion reference metrics (mandatory; no hardcoded numbers)
    resolved_champ_sp_score = (
        _as_float(champ_startpos_score)
        if champ_startpos_score is not None
        else _as_float(_get_nested(champ_startpos, "match_score_pct"))
    )
    resolved_champ_sp_dist = (
        _as_float(champ_style_startpos_dist)
        if champ_style_startpos_dist is not None
        else _as_float(_get_nested(champ_style_startpos, "summary_gates", "all_gated_traits", "median_abs_err_from_1"))
    )
    if resolved_champ_sp_score is None:
        missing.append("champ_startpos.match_score_pct")
    if resolved_champ_sp_dist is None:
        missing.append("champ_style_startpos.summary_gates.all_gated_traits.median_abs_err_from_1")

    # 5. Opening compliance + playing strength guardrails (fail-closed)
    nc3_pct = _as_float(_get_nested(cand_startpos, "openings", "white_2Nc3_after_1e4", "pct"))
    g6_pct = _as_float(_get_nested(cand_startpos, "openings", "black_1g6_after_1e4_or_1d4", "pct"))
    sp_score = _as_float(_get_nested(cand_startpos, "match_score_pct"))
    raw_sp_ci = _get_nested(cand_startpos, "match_score_ci95")
    sp_ci = (
        [_as_float(raw_sp_ci[0]), _as_float(raw_sp_ci[1])]
        if isinstance(raw_sp_ci, (list, tuple)) and len(raw_sp_ci) == 2
        else None
    )
    if sp_ci is not None and (sp_ci[0] is None or sp_ci[1] is None):
        sp_ci = None
    sp_paired_diff = _as_float(_get_nested(cand_style_startpos, "paired_vs_arm_b", "match_score", "diff_pct"))
    m11_score = _as_float(_get_nested(cand_move11, "match_score_pct"))
    m11_paired_diff = _as_float(_get_nested(cand_style_move11, "paired_vs_arm_b", "match_score", "diff_pct"))

    if nc3_pct is None:
        missing.append("cand_startpos.openings.white_2Nc3_after_1e4.pct")
    if g6_pct is None:
        missing.append("cand_startpos.openings.black_1g6_after_1e4_or_1d4.pct")
    if sp_score is None:
        missing.append("cand_startpos.match_score_pct")
    if sp_ci is None:
        missing.append("cand_startpos.match_score_ci95")
    if sp_paired_diff is None:
        missing.append("cand_style_startpos.paired_vs_arm_b.match_score.diff_pct")
    if m11_score is None:
        missing.append("cand_move11.match_score_pct")
    if m11_paired_diff is None:
        missing.append("cand_style_move11.paired_vs_arm_b.match_score.diff_pct")

    opening_ok = bool(nc3_pct is not None and g6_pct is not None and nc3_pct >= 85.0 and g6_pct >= 85.0)
    strength_ok = bool(
        sp_score is not None
        and sp_ci is not None
        and sp_ci[0] >= 46.0
        and sp_ci[1] <= 54.0
        and sp_paired_diff is not None
        and sp_paired_diff >= -0.5
        and m11_score is not None
        and m11_paired_diff is not None
        and m11_paired_diff >= -1.5
    )

    # 6. Two-sided style guardrail (fail-closed)
    sp_dist = _as_float(_get_nested(cand_style_startpos, "summary_gates", "all_gated_traits", "median_abs_err_from_1"))
    m11_dist = _as_float(_get_nested(cand_style_move11, "summary_gates", "all_gated_traits", "median_abs_err_from_1"))
    m11_overshoot = _as_int(_get_nested(cand_style_move11, "summary_gates", "all_gated_traits", "n_overshoot_gt_1_5"))
    if sp_dist is None:
        missing.append("cand_style_startpos.summary_gates.all_gated_traits.median_abs_err_from_1")
    if m11_dist is None:
        missing.append("cand_style_move11.summary_gates.all_gated_traits.median_abs_err_from_1")
    if m11_overshoot is None:
        missing.append("cand_style_move11.summary_gates.all_gated_traits.n_overshoot_gt_1_5")

    style_ok = bool(
        sp_dist is not None
        and resolved_champ_sp_dist is not None
        and sp_dist <= resolved_champ_sp_dist + 0.03
        and m11_dist is not None
        and m11_dist <= 0.22
        and m11_overshoot is not None
        and m11_overshoot == 0
    )

    # 7. Must show a genuine improvement on at least one validation axis
    val_improved = bool(
        (val_m11_diff is not None and val_m11_diff < -0.0005)
        or (val_nll_diff is not None and val_nll_diff < -0.0005)
    )
    strength_improved = bool(
        sp_score is not None
        and resolved_champ_sp_score is not None
        and (sp_score - resolved_champ_sp_score) >= 0.5
    )
    style_improved = bool(
        sp_dist is not None
        and resolved_champ_sp_dist is not None
        and (resolved_champ_sp_dist - sp_dist) >= 0.04
    )
    any_improvement = bool(val_improved or strength_improved or style_improved)

    if missing:
        verdict = "INCOMPLETE"
    elif val_ok and slices_no_regress and wdl_ok and opening_ok and strength_ok and style_ok and any_improvement:
        verdict = "PROMOTE"
    else:
        verdict = "REJECT"

    failed_gates: list[str] = []
    if missing:
        failed_gates.append("missing_measurements(" + ",".join(missing) + ")")
    else:
        if not val_ok:
            failed_gates.append(f"val_m11_nll_diff={val_m11_diff:+.4f} (>+0.002)")
        if not slices_no_regress:
            failed_gates.append(
                f"val_slice_nll_regress(m11={m11_nll_diff:+.4f},mid={mid_nll_diff:+.4f},end={end_nll_diff:+.4f},nov={nov_nll_diff:+.4f})"
            )
        if not wdl_ok:
            failed_gates.append(f"wdl_drift={wdl_diff:.4f} (>0.05)")
        if not opening_ok:
            failed_gates.append(f"opening_compliance<85%(2.Nc3={nc3_pct},1...g6={g6_pct})")
        if not strength_ok:
            failed_gates.append(f"startpos={sp_score}% {sp_ci} / paired={sp_paired_diff}pp / m11_paired={m11_paired_diff}pp")
        if not style_ok:
            failed_gates.append(
                f"style(sp|c-1|={sp_dist} vs champ={resolved_champ_sp_dist},m11|c-1|={m11_dist},m11_ov={m11_overshoot})"
            )
        if not any_improvement:
            failed_gates.append("no_axis_improved_over_champion")

    return {
        "verdict": verdict,
        "missing_measurements": missing,
        "gates": {
            "val_ok": val_ok,
            "slices_no_regress": slices_no_regress,
            "wdl_ok": wdl_ok,
            "opening_ok": opening_ok,
            "strength_ok": strength_ok,
            "style_ok": style_ok,
            "any_improvement": any_improvement,
        },
        "improvements": {
            "val_improved": val_improved,
            "strength_improved": strength_improved,
            "style_improved": style_improved,
        },
        "champion_reference": {
            "val_m11_nll": ch_vm11,
            "val_nll": ch_vnll,
            "startpos_score_pct": resolved_champ_sp_score,
            "startpos_abs_err_from_1": resolved_champ_sp_dist,
        },
        "summary": {
            "val_m11_nll": c_vm11,
            "val_m11_nll_diff": val_m11_diff,
            "val_nll": c_vnll,
            "val_nll_diff": val_nll_diff,
            "val_m11_paired_nll_diff": m11_nll_diff,
            "val_mid_nll_diff": mid_nll_diff,
            "val_end_nll_diff": end_nll_diff,
            "val_novel_nll_diff": nov_nll_diff,
            "wdl_mean_abs_diff": wdl_diff,
            "startpos_score_pct": sp_score,
            "startpos_score_ci95": sp_ci,
            "startpos_paired_diff_pp": sp_paired_diff,
            "move11_score_pct": m11_score,
            "move11_paired_diff_pp": m11_paired_diff,
            "startpos_abs_err_from_1": sp_dist,
            "move11_abs_err_from_1": m11_dist,
            "move11_overshoot_count": m11_overshoot,
        },
        "failed_gates": failed_gates,
    }


def _update_bench_registry(
    bench_json: Path,
    *,
    overrides: dict[str, dict[str, Any]] | None = None,
    extra_run: dict[str, Any] | None = None,
) -> None:
    if bench_json.exists():
        data = json.loads(bench_json.read_text(encoding="utf-8"))
    else:
        data = {"overrides": {}, "extra_runs": []}
    if overrides:
        data.setdefault("overrides", {}).update(overrides)
    if extra_run is not None:
        extras = [r for r in data.get("extra_runs", []) if r.get("id") != extra_run.get("id")]
        extras.append(extra_run)
        extras.sort(key=lambda r: str(r.get("id", "")))
        data["extra_runs"] = extras
    bench_json.parent.mkdir(parents=True, exist_ok=True)
    bench_json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _max_date_in_jsonl(jsonl_path: Path) -> str | None:
    max_dt: str | None = None
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            dt = json.loads(line).get("date")
            if dt and (max_dt is None or dt > max_dt):
                max_dt = str(dt)
    return max_dt


def _load_train_info_if_present(artifacts_dir: Path, arm: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    run_dir = artifacts_dir / "runs" / arm
    ti_path = run_dir / "train_info.json"
    rc_path = run_dir / "run_config.json"
    ti = json.loads(ti_path.read_text(encoding="utf-8")) if ti_path.exists() else None
    rc = json.loads(rc_path.read_text(encoding="utf-8")) if rc_path.exists() else None
    if ti is None:
        ev_path = artifacts_dir / f"eval_{arm}.json"
        if ev_path.exists():
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            ti = ev.get("train_info")
            rc = rc or ev.get("run_config")
    return ti, rc


def _resolve_champion_checkpoint(args: argparse.Namespace, champ_art: dict[str, Path]) -> Path | None:
    if args.champion_checkpoint is not None:
        return args.champion_checkpoint
    for p in (champ_art["val_eval_json"], champ_art["eval_json"]):
        if p.exists():
            ckpt = json.loads(p.read_text(encoding="utf-8")).get("checkpoint")
            if ckpt and Path(ckpt).exists():
                return Path(ckpt)
    guess = args.artifacts_dir / f"maia3_{args.champion}_best.pt"
    return guess if guess.exists() else None


def _run_or_load_rollout(
    *,
    json_path: Path,
    jsonl_path: Path,
    mode: str,
    model_a,
    model_b,
    cfg,
    all_moves,
    move_to_idx,
    initial_states: list[dict[str, Any]],
    checkpoint_label: str,
    device: str,
    elo: int,
    temperature: float,
    top_p: float,
    seed: int,
    data_files: dict[str, Path] | None = None,
    opponent_label: str = "generic_maia3_5m",
) -> dict[str, Any]:
    if json_path.exists() and jsonl_path.exists():
        return json.loads(json_path.read_text(encoding="utf-8"))
    seed_everything(seed)
    games = _er.run_batched_games(
        model_a,
        model_b,
        cfg,
        all_moves,
        move_to_idx,
        initial_states=initial_states,
        device=device,
        elo=elo,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )
    payload = {
        "mode": mode,
        "checkpoint": checkpoint_label,
        "opponent": opponent_label,
        "elo": elo,
        "temperature": temperature,
        "top_p": top_p,
        "seed": seed,
        **_er.summarize_rollouts(games),
        "run_config": build_run_config(
            data_files=data_files,
            seed=seed,
            init_checkpoint=checkpoint_label,
            extra={"mode": mode, "num_games": len(initial_states)},
        ),
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as f:
        for g in games:
            f.write(json.dumps(g) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Automated validation-only multi-axis benchmark and fail-closed promotion gate."
    )
    parser.add_argument("--arm", type=str, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--champion", type=str, default="full_nc3_kl010_all")
    parser.add_argument("--champion-checkpoint", type=Path, default=None)
    parser.add_argument("--player", type=str, default=os.environ.get("CHESS_PLAYER", ""))
    parser.add_argument("--date", type=str, default="2026-12-05", help="Deterministic ISO date for registry entry.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--val-cache", type=Path, default=Path("data/encoded_cache/val_packed.npz"))
    parser.add_argument("--generic-val-cache", type=Path, default=Path("data/encoded_cache/generic_val_preds.npz"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"), help="Used ONLY if --eval-locked-test-on-promote is passed and verdict is PROMOTE.")
    parser.add_argument("--test-cache", type=Path, default=Path("data/encoded_cache/test_packed.npz"))
    parser.add_argument("--generic-test-cache", type=Path, default=Path("data/encoded_cache/generic_test_preds.npz"))
    parser.add_argument("--startpos-games", type=int, default=2000)
    parser.add_argument("--move11-games", type=int, default=1000)
    parser.add_argument("--elo", type=int, default=1650)
    parser.add_argument("--temperature", type=float, default=1.03)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-rollouts", action="store_true", help="Skip GPU rollouts (will yield INCOMPLETE verdict, never PROMOTE).")
    parser.add_argument("--eval-locked-test-on-promote", action="store_true", help="If validation gate returns PROMOTE, independently score locked test.jsonl for reporting.")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--bench-runs-json", type=Path, default=Path("results/bench_runs.json"))
    parser.add_argument("--mlflow", action="store_true", help="Log validation benchmark results to local MLflow SQLite store.")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///artifacts/mlflow.db")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    champ_art = resolve_champion_artifacts(args.artifacts_dir, args.champion)
    champ_ckpt = _resolve_champion_checkpoint(args, champ_art)

    cand_val_eval_out = args.artifacts_dir / f"val_eval_{args.arm}.json"
    cand_val_preds_out = args.artifacts_dir / f"val_preds_{args.arm}.npz"

    try:
        # Stage 2.1: Unified VALIDATION evaluation for candidate & champion (never touches test.jsonl)
        pos_counts = count_train_positions(args.train_jsonl)
        cand_val_eval = evaluate_arm_report(
            arm_name=args.arm,
            checkpoint_path=args.checkpoint,
            test_jsonl=args.val_jsonl,
            test_cache=args.val_cache,
            generic_cache=args.generic_val_cache,
            out_json=cand_val_eval_out,
            preds_out=cand_val_preds_out,
            eval_split="val",
            device=device,
            local_files_only=args.local_files_only,
            train_jsonl=args.train_jsonl,
            train_pos_counts=pos_counts,
            preserve_train_info=True,
        )
        cand_ti, cand_rc = _load_train_info_if_present(args.artifacts_dir, args.arm)
        if cand_ti is not None and "train_info" not in cand_val_eval:
            cand_val_eval["train_info"] = cand_ti
        if cand_rc is not None and "run_config" not in cand_val_eval:
            cand_val_eval["run_config"] = cand_rc
        cand_val_eval_out.write_text(json.dumps(cand_val_eval, indent=2) + "\n", encoding="utf-8")

        if champ_art["val_eval_json"].exists() and champ_art["val_preds_npz"].exists():
            champ_val_eval = json.loads(champ_art["val_eval_json"].read_text(encoding="utf-8"))
        else:
            if champ_ckpt is None or not champ_ckpt.exists():
                raise FileNotFoundError(
                    f"Champion validation artifacts missing for {args.champion!r} and checkpoint could not be found."
                )
            champ_val_eval = evaluate_arm_report(
                arm_name=args.champion,
                checkpoint_path=champ_ckpt,
                test_jsonl=args.val_jsonl,
                test_cache=args.val_cache,
                generic_cache=args.generic_val_cache,
                out_json=champ_art["val_eval_json"],
                preds_out=champ_art["val_preds_npz"],
                eval_split="val",
                device=device,
                local_files_only=args.local_files_only,
                train_jsonl=args.train_jsonl,
                train_pos_counts=pos_counts,
                preserve_train_info=True,
            )
            ch_ti, ch_rc = _load_train_info_if_present(args.artifacts_dir, args.champion)
            if ch_ti is not None and "train_info" not in champ_val_eval:
                champ_val_eval["train_info"] = ch_ti
            if ch_rc is not None and "run_config" not in champ_val_eval:
                champ_val_eval["run_config"] = ch_rc
            champ_art["val_eval_json"].write_text(json.dumps(champ_val_eval, indent=2) + "\n", encoding="utf-8")

        # Stage 2.2: Paired bootstrap comparison vs champion strictly on VALIDATION slices
        paired_val_eval = compare_arms(
            cand_val_preds_out,
            champ_art["val_preds_npz"],
            args.val_jsonl,
            train_jsonl=None,
            train_pos_counts=pos_counts,
            eval_split="val",
        )
        (args.artifacts_dir / f"val_compare_{args.arm}_vs_{args.champion}.json").write_text(
            json.dumps(paired_val_eval, indent=2) + "\n", encoding="utf-8"
        )

        # Stage 2.3 & 2.4: Batched GPU rollouts (startpos + val-seeded move-11) & leak-free style closeness
        cand_sp = None
        cand_m11 = None
        champ_sp = None
        style_sp = None
        style_m11 = None
        champ_style_sp = None
        if not args.skip_rollouts:
            if device == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            all_moves = get_all_possible_moves()
            move_to_idx = {m: i for i, m in enumerate(all_moves)}
            model_a, cfg = _ft.load_maia3_model("maia3-5m", args.checkpoint, device, local_files_only=args.local_files_only)
            model_b, _ = _ft.load_maia3_model("maia3-5m", None, device, local_files_only=args.local_files_only)

            # Candidate startpos 2k rollout
            sp_starts = [{"clone_is_white": (i % 2 == 0)} for i in range(args.startpos_games)]
            sp_json = args.artifacts_dir / f"rollout_{args.arm}_startpos.json"
            sp_jsonl = args.artifacts_dir / f"rollout_{args.arm}_startpos.jsonl"
            cand_sp = _run_or_load_rollout(
                json_path=sp_json,
                jsonl_path=sp_jsonl,
                mode="startpos",
                model_a=model_a,
                model_b=model_b,
                cfg=cfg,
                all_moves=all_moves,
                move_to_idx=move_to_idx,
                initial_states=sp_starts,
                checkpoint_label=relativize_path_str(args.checkpoint) or str(args.checkpoint),
                device=device,
                elo=args.elo,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
            )
            print(f"[benchmark:{args.arm}] startpos ({args.startpos_games}g): {cand_sp['match_score_pct']:.2f}% {cand_sp['match_score_ci95']}", flush=True)

            # Candidate val-seeded move-11 1k rollout (strictly from data/val.jsonl)
            val_m11_starts = _er.load_move11_starts(args.val_jsonl, num_games=args.move11_games)
            m11_json = args.artifacts_dir / f"rollout_{args.arm}_val_move11.json"
            m11_jsonl = args.artifacts_dir / f"rollout_{args.arm}_val_move11.jsonl"
            cand_m11 = _run_or_load_rollout(
                json_path=m11_json,
                jsonl_path=m11_jsonl,
                mode="val_move11",
                model_a=model_a,
                model_b=model_b,
                cfg=cfg,
                all_moves=all_moves,
                move_to_idx=move_to_idx,
                initial_states=val_m11_starts,
                checkpoint_label=relativize_path_str(args.checkpoint) or str(args.checkpoint),
                device=device,
                elo=args.elo,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                data_files={"val_jsonl": args.val_jsonl},
            )
            print(f"[benchmark:{args.arm}] val_move11 ({args.move11_games}g): {cand_m11['match_score_pct']:.2f}% {cand_m11['match_score_ci95']}", flush=True)
            del model_a

            # Ensure generic val_move11 control & champion rollouts exist (dynamically for args.champion)
            ctrl_sp_json = args.artifacts_dir / "rollout_control_startpos.json"
            ctrl_sp_jsonl = args.artifacts_dir / "rollout_control_startpos.jsonl"
            _run_or_load_rollout(
                json_path=ctrl_sp_json,
                jsonl_path=ctrl_sp_jsonl,
                mode="control",
                model_a=model_b,
                model_b=model_b,
                cfg=cfg,
                all_moves=all_moves,
                move_to_idx=move_to_idx,
                initial_states=sp_starts,
                checkpoint_label="generic_maia3_5m",
                device=device,
                elo=args.elo,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
            )

            ctrl_m11_json = args.artifacts_dir / "rollout_control_val_move11.json"
            ctrl_m11_jsonl = args.artifacts_dir / "rollout_control_val_move11.jsonl"
            _run_or_load_rollout(
                json_path=ctrl_m11_json,
                jsonl_path=ctrl_m11_jsonl,
                mode="val_move11",
                model_a=model_b,
                model_b=model_b,
                cfg=cfg,
                all_moves=all_moves,
                move_to_idx=move_to_idx,
                initial_states=val_m11_starts,
                checkpoint_label="generic_maia3_5m",
                device=device,
                elo=args.elo,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                data_files={"val_jsonl": args.val_jsonl},
            )

            need_champ_sp = not (champ_art["startpos_json"].exists() and champ_art["startpos_jsonl"].exists())
            need_champ_m11 = not (champ_art["val_move11_json"].exists() and champ_art["val_move11_jsonl"].exists())
            if need_champ_sp or need_champ_m11:
                if champ_ckpt is None or not champ_ckpt.exists():
                    raise FileNotFoundError(
                        f"Champion rollouts missing for {args.champion!r} and checkpoint could not be found."
                    )
                model_ch, _ = _ft.load_maia3_model("maia3-5m", champ_ckpt, device, local_files_only=args.local_files_only)
                champ_sp = _run_or_load_rollout(
                    json_path=champ_art["startpos_json"],
                    jsonl_path=champ_art["startpos_jsonl"],
                    mode="startpos",
                    model_a=model_ch,
                    model_b=model_b,
                    cfg=cfg,
                    all_moves=all_moves,
                    move_to_idx=move_to_idx,
                    initial_states=sp_starts,
                    checkpoint_label=relativize_path_str(champ_ckpt) or str(champ_ckpt),
                    device=device,
                    elo=args.elo,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed,
                )
                _run_or_load_rollout(
                    json_path=champ_art["val_move11_json"],
                    jsonl_path=champ_art["val_move11_jsonl"],
                    mode="val_move11",
                    model_a=model_ch,
                    model_b=model_b,
                    cfg=cfg,
                    all_moves=all_moves,
                    move_to_idx=move_to_idx,
                    initial_states=val_m11_starts,
                    checkpoint_label=relativize_path_str(champ_ckpt) or str(champ_ckpt),
                    device=device,
                    elo=args.elo,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    seed=args.seed,
                    data_files={"val_jsonl": args.val_jsonl},
                )
                del model_ch
            else:
                champ_sp = json.loads(champ_art["startpos_json"].read_text(encoding="utf-8"))
            del model_b
            if device == "cuda":
                torch.cuda.empty_cache()

            # Leak-free two-sided style closeness (train+val dates only for startpos; val.jsonl for move-11)
            if args.player:
                pgn_path = Path("data/raw_blitz.pgn")
                if ctrl_sp_jsonl.exists() and pgn_path.exists():
                    max_val_dt = _max_date_in_jsonl(args.val_jsonl)
                    all_real = _sf.parse_pgn_file(pgn_path, args.player)
                    if max_val_dt is not None:
                        all_real_tv = [g for g in all_real if (g.get("date_utc") or "") <= max_val_dt]
                    else:
                        all_real_tv = all_real
                    player_sp = _sf.filter_last_n_games(all_real_tv, last_n=3000, white_move2="Nc3")
                    gen_sp = _sf.parse_rollout_jsonl(ctrl_sp_jsonl, move11_only=False)
                    cl_sp = _sf.parse_rollout_jsonl(sp_jsonl, move11_only=False)
                    b_sp = _sf.parse_rollout_jsonl(champ_art["startpos_jsonl"], move11_only=False)

                    # Compute / reuse champion startpos style against the exact same train+val reference
                    if champ_art["style_val_startpos_json"].exists():
                        champ_style_sp = json.loads(champ_art["style_val_startpos_json"].read_text(encoding="utf-8"))
                    else:
                        champ_style_sp = _sf.compare_style_fingerprint(player_sp, gen_sp, b_sp, mode="startpos", seed=args.seed)
                        champ_art["style_val_startpos_json"].write_text(
                            json.dumps(champ_style_sp, indent=2) + "\n", encoding="utf-8"
                        )

                    style_sp = _sf.compare_style_fingerprint(player_sp, gen_sp, cl_sp, mode="startpos", seed=args.seed)
                    style_sp["paired_vs_arm_b"] = _sf.compare_two_arms_paired(
                        player_sp, gen_sp, cl_sp, b_sp, mode="startpos", seed=args.seed
                    )
                    (args.artifacts_dir / f"style_val_startpos_{args.arm}_r9.json").write_text(
                        json.dumps(style_sp, indent=2) + "\n", encoding="utf-8"
                    )

                if ctrl_m11_jsonl.exists() and pgn_path.exists():
                    player_m11 = _sf.parse_test_move11_continuations(pgn_path, args.val_jsonl, args.player)
                    gen_m11 = _sf.parse_rollout_jsonl(ctrl_m11_jsonl, move11_only=True)
                    cl_m11 = _sf.parse_rollout_jsonl(m11_jsonl, move11_only=True)
                    b_m11 = _sf.parse_rollout_jsonl(champ_art["val_move11_jsonl"], move11_only=True)
                    style_m11 = _sf.compare_style_fingerprint(player_m11, gen_m11, cl_m11, mode="move11", seed=args.seed)
                    style_m11["paired_vs_arm_b"] = _sf.compare_two_arms_paired(
                        player_m11, gen_m11, cl_m11, b_m11, mode="move11", seed=args.seed
                    )
                    (args.artifacts_dir / f"style_val_move11_{args.arm}_r9.json").write_text(
                        json.dumps(style_m11, indent=2) + "\n", encoding="utf-8"
                    )

        # Stage 2.5: Fail-closed validation-only promotion gate
        gate = evaluate_promotion_gate(
            cand_eval=cand_val_eval,
            champ_eval=champ_val_eval,
            paired_eval=paired_val_eval,
            cand_startpos=cand_sp,
            cand_move11=cand_m11,
            cand_style_startpos=style_sp,
            cand_style_move11=style_m11,
            champ_startpos=champ_sp,
            champ_style_startpos=champ_style_sp,
        )

        # Stage 3 (optional): Independent locked test reporting ONLY if validation gate returned PROMOTE
        locked_test_eval = None
        if args.eval_locked_test_on_promote and gate["verdict"] == "PROMOTE":
            test_eval_out = args.artifacts_dir / f"eval_{args.arm}.json"
            locked_test_eval = evaluate_arm_report(
                arm_name=args.arm,
                checkpoint_path=args.checkpoint,
                test_jsonl=args.test_jsonl,
                test_cache=args.test_cache,
                generic_cache=args.generic_test_cache,
                out_json=test_eval_out,
                eval_split="test",
                device=device,
                local_files_only=args.local_files_only,
                train_jsonl=args.train_jsonl,
                train_pos_counts=pos_counts,
                preserve_train_info=True,
            )
            if cand_ti is not None:
                locked_test_eval["train_info"] = cand_ti
            if cand_rc is not None:
                locked_test_eval["run_config"] = cand_rc
            test_eval_out.write_text(json.dumps(locked_test_eval, indent=2) + "\n", encoding="utf-8")

        bench_report = {
            "arm": args.arm,
            "champion": args.champion,
            "eval_split": "val",
            "checkpoint": relativize_path_str(args.checkpoint),
            "promotion_gate": gate,
            "paired_val_eval": {
                "headline": paired_val_eval["headline"],
                "moves_11_plus": paired_val_eval["moves_11_plus"],
                "middlegame": paired_val_eval["standard_slices"]["phase"]["middlegame"],
                "endgame": paired_val_eval["standard_slices"]["phase"]["endgame"],
                "novel_lt5": paired_val_eval["standard_slices"]["familiarity"]["novel_lt5"],
            },
            "locked_test_headline": (locked_test_eval or {}).get("headline"),
            "run_config": build_run_config(
                data_files={"val_jsonl": args.val_jsonl},
                seed=args.seed,
                init_checkpoint=args.checkpoint,
                extra={"arm": args.arm, "champion": args.champion, "eval_split": "val"},
            ),
        }
        bench_out = args.artifacts_dir / f"benchmark_{args.arm}.json"
        bench_out.write_text(json.dumps(bench_report, indent=2) + "\n", encoding="utf-8")

        # Stage 2.6: Auto-register status & reason in results/bench_runs.json -> results/runs.json & results/RUNS.md
        s = gate["summary"]
        if gate["verdict"] == "PROMOTE":
            status = "kept"
            reason = (
                f"Automated val-only benchmark PROMOTE vs {args.champion}: "
                f"val m11 {s['val_m11_nll']} ({s['val_m11_nll_diff']:+.4f}), "
                f"startpos {s['startpos_score_pct']}% {s['startpos_score_ci95']}, "
                f"style sp|c-1|={s['startpos_abs_err_from_1']}, val_m11|c-1|={s['move11_abs_err_from_1']}."
            )
        elif gate["verdict"] == "INCOMPLETE":
            status = "failed"
            reason = (
                f"Automated val-only benchmark INCOMPLETE vs {args.champion}: "
                + "; ".join(gate["failed_gates"])
                + "."
            )
        else:
            status = "rejected"
            reason = f"Automated val-only benchmark REJECT vs {args.champion}: " + "; ".join(gate["failed_gates"]) + "."

        ov: dict[str, dict[str, Any]] = {args.arm: {"status": status, "reason": reason, "date": args.date}}
        if cand_sp is not None:
            ov[f"rollout_{args.arm}_startpos"] = {
                "status": status,
                "reason": f"Benchmark {args.arm} 2k startpos: {cand_sp['match_score_pct']:.2f}% {cand_sp['match_score_ci95']}.",
                "date": args.date,
            }
        if cand_m11 is not None:
            ov[f"rollout_{args.arm}_val_move11"] = {
                "status": status,
                "reason": f"Benchmark {args.arm} 1k val move-11: {cand_m11['match_score_pct']:.2f}% {cand_m11['match_score_ci95']}.",
                "date": args.date,
            }
        if style_sp is not None:
            ov[f"style_val_startpos_{args.arm}_r9"] = {
                "status": status,
                "reason": f"Benchmark {args.arm} train+val startpos style: |c-1|={s['startpos_abs_err_from_1']}.",
                "date": args.date,
            }
        if style_m11 is not None:
            ov[f"style_val_move11_{args.arm}_r9"] = {
                "status": status,
                "reason": f"Benchmark {args.arm} val move-11 style: |c-1|={s['move11_abs_err_from_1']}.",
                "date": args.date,
            }

        # If no locked test eval file exists for this arm (e.g. rejected/incomplete on val),
        # record a val-only sft_policy entry in bench_runs.json so it is tracked without ever touching test.jsonl!
        extra_val_rec = None
        if not (args.artifacts_dir / f"eval_{args.arm}.json").exists():
            ti = cand_val_eval.get("train_info") or {}
            extra_val_rec = {
                "id": args.arm,
                "date": args.date,
                "kind": "sft_policy",
                "status": status,
                "reason": reason,
                "source_artifact": relativize_path_str(cand_val_eval_out),
                "config": {
                    "mode": ti.get("mode"),
                    "trainable_params": ti.get("trainable_params"),
                    "best_epoch": ti.get("best_epoch"),
                    "epochs": len(ti.get("epochs") or []) or (cand_rc or {}).get("epochs"),
                    "kl_weight": ti.get("kl_weight"),
                    "wdl_kl_weight": ti.get("wdl_kl_weight"),
                    "teacher_model": ti.get("teacher_model"),
                },
                "val": {
                    "m11_nll": s["val_m11_nll"],
                    "nll": s["val_nll"],
                    "headline_top1": _get_nested(cand_val_eval, "headline", "top1"),
                    "wdl_mean_abs_diff": s["wdl_mean_abs_diff"],
                },
                "test": {},
            }

        _update_bench_registry(args.bench_runs_json, overrides=ov, extra_run=extra_val_rec)
        write_registry(artifacts_dir=args.artifacts_dir, test_jsonl=args.test_jsonl)
        if args.mlflow:
            from pipeline.mlflow_sync import OptionalMlflowLogger

            with OptionalMlflowLogger(
                enabled=True,
                experiment="chess-policy-sft",
                run_name=f"bench_{args.arm}",
                tracking_uri=args.mlflow_uri,
                tags={
                    "registry_run_id": args.arm,
                    "kind": "benchmark",
                    "verdict": gate["verdict"],
                    "champion": args.champion,
                },
            ) as ml_log:
                ml_log.log_params(bench_report["run_config"])
                ml_log.log_metrics(gate["summary"], prefix="gate")
                ml_log.log_metrics(bench_report["paired_val_eval"], prefix="val_vs_champ")
        print(json.dumps(bench_report, indent=2), flush=True)

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        _update_bench_registry(
            args.bench_runs_json,
            extra_run={
                "id": f"failed_{args.arm}",
                "date": args.date,
                "kind": "sft_policy",
                "status": "failed",
                "reason": f"Automated benchmark crashed: {err_msg}",
                "source_artifact": relativize_path_str(args.checkpoint),
                "config": {"arm": args.arm, "champion": args.champion},
                "val": {},
                "test": {"error": err_msg},
            },
        )
        write_registry(artifacts_dir=args.artifacts_dir, test_jsonl=args.test_jsonl)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
