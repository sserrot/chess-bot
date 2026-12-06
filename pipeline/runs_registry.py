#!/usr/bin/env python3
"""Round 9 Step 8: Unified deterministic run registry and leaderboard generator.

Scans artifacts/*.json plus recorded historical/skipped/rejected runs to write:
  - results/runs.json (tracked single source of truth for every run)
  - results/RUNS.md   (tracked leaderboard with val metrics first, test second, and standard slices)

Every output is deterministic (no wall-clock timestamps, sorted keys/records) and
contains only repo-relative paths (no personal/host absolute paths).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pipeline.common import relativize_path_str

# Valid statuses per Round 9 Step 8c-d (includes failed for automated benchmark crash tracking)
VALID_STATUSES = ("chosen", "kept", "rejected", "skipped", "failed")
BENCH_RUNS_PATH = Path("results/bench_runs.json")

# Curated status, date, and one-line reason per run id (new runs default to status="kept").
RUN_META: dict[str, dict[str, Any]] = {
    "generic": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Zero-shot maia3-5m baseline (+200 rating offset) on main 2.Nc3 headline test split.",
        "val_override": {"nll": 1.2851, "m11_nll": 1.2861},
        "config_defaults": {"mode": "baseline", "white_move2": "Nc3", "init_checkpoint": "base_maia3_5m"},
    },
    "head_nc3": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "Head-only SFT (132k params) under --white-move2 Nc3; trails full fine-tune on val m11 NLL (+0.0383) and startpos strength (45.23%).",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "last2_nc3": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "Last 2 transformer blocks + head from head_nc3; beats head_nc3 on val m11 NLL (-0.0153) but trails deeper arms.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "artifacts/maia3_head_nc3_best.pt"},
    },
    "last4_nc3": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "Last 4 transformer blocks + head from head_nc3; improves val m11 NLL (-0.0246 vs head) but trails full fine-tune.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "artifacts/maia3_head_nc3_best.pt"},
    },
    "full_nc3": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "Two-stage full fine-tune from head_nc3; peaked at epoch 2 (val m11 NLL 1.2064) and trailed one-stage full_nc3_base.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "artifacts/maia3_head_nc3_best.pt"},
    },
    "full_nc3_base": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Step 4/Round 9 champion (val m11 NLL 1.2000, test 63.12%, startpos 48.23%); superseded by KL+WDL regularized full_nc3_kl010_all.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_base_ep5": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "5-epoch check of full_nc3_base; best at epoch 2 (val m11 NLL 1.2012) and worse at epochs 4-5, confirming 3-epoch schedule.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 5, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_base_hl180": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "180-day recency half-life sweep; worse val m11 NLL (1.2016 vs 1.2000) and paired test m11 NLL (+0.0020) than 365d.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 180.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_base_hl90": {
        "date": "2026-12-04",
        "status": "rejected",
        "reason": "90-day recency half-life sweep; worse val m11 NLL (1.2023 vs 1.2000) and paired test m11 NLL (+0.0036) than 365d.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 90.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_lc2k": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Learning-curve point (newest 2,000 train games); shows monotonic gain from 2k -> 4k -> 8k.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "max_train_games": 2000, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_lc4k": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Learning-curve point (newest 4,000 train games); narrows gap to full archive.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "max_train_games": 4000, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full_nc3_lc8k": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Learning-curve point (newest 8,000 train games); saturates at val m11 NLL 1.1994 (tied on test top-1 with all 11.5k games).",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "max_train_games": 8000, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "rolling_m750_generic": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Generic maia3-5m baseline on shifted -750 rolling test window (pure 2.Nc3 era).",
        "config_defaults": {"white_move2": "Nc3", "window_shift": -750, "init_checkpoint": "base_maia3_5m"},
    },
    "rolling_m750_full": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Rolling stability check (-750 games): 65.45% headline (+8.01pp vs generic), +2.18pp moves 11+.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "window_shift": -750, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "rolling_m1500_generic": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Generic maia3-5m baseline on shifted -1500 rolling test window (pure 2.Nc3 era).",
        "config_defaults": {"white_move2": "Nc3", "window_shift": -1500, "init_checkpoint": "base_maia3_5m"},
    },
    "rolling_m1500_full": {
        "date": "2026-12-04",
        "status": "kept",
        "reason": "Rolling stability check (-1500 games): 63.78% headline (+7.22pp vs generic), +1.65pp moves 11+.",
        "config_defaults": {"white_move2": "Nc3", "half_life_days": 365.0, "window_shift": -1500, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "lora_r8_nc3": {
        "date": "2026-12-05",
        "status": "rejected",
        "reason": "Round 9 Step 9 LoRA rank-8 (361k params, alpha=16, lr=2e-4): val m11 NLL 1.2050 (+0.0050 vs full_nc3_base; trailed lora_r32_nc3 and full_nc3_base).",
        "config_defaults": {"mode": "lora", "lora_rank": 8, "lora_alpha": 16.0, "white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "lora_r32_nc3": {
        "date": "2026-12-05",
        "status": "rejected",
        "reason": "Round 9 Step 9 LoRA rank-32 (1.05M params, alpha=64, lr=2e-4): val m11 NLL 1.2025 (+0.0025 vs full_nc3_base), but failed 46-54% startpos strength gate at 45.02% [43.03, 46.92] vs full_nc3_base 48.23% [46.07, 50.18].",
        "config_defaults": {"mode": "lora", "lora_rank": 32, "lora_alpha": 64.0, "white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_5m"},
    },
    "full79m_nc3_kl010": {
        "date": "2026-12-05",
        "status": "kept",
        "reason": "Server-scale benchmark: full fine-tune of maia3-79m (76.8M trainable params, kl=0.10, wdl_kl=0.5 vs frozen 79M teacher, best ep2): val m11 1.1279 (-0.0697 vs 5M), test 65.07% (+7.30pp vs 5M gen; +1.79pp HL / +2.08pp m11+ / +2.22pp endgame paired over 5M); 301 MiB FP32 (server-only, not shipped in browser).",
        "config_defaults": {"model": "maia3-79m", "white_move2": "Nc3", "half_life_days": 365.0, "seed": 42, "weight_decay": 0.01, "lr_schedule": "cosine_warmup5pct_min10pct", "epochs": 3, "init_checkpoint": "base_maia3_79m"},
    },
}

# Historical / hand-recorded runs that have no standalone artifact JSON on disk (Round 9 Step 8c).
HISTORICAL_RUNS: list[dict[str, Any]] = [
    {
        "id": "baseline_elo_sweep",
        "date": "2026-12-03",
        "kind": "baseline_sweep",
        "status": "kept",
        "reason": "Zero-shot Elo offset sweep on val (+100: 57.71%, +200: 57.53%); offset barely matters, kept +200 from pipeline/common.py.",
        "source_artifact": "recorded_in_results",
        "config": {"model": "maia3-5m", "offsets_tested": [0, 100, 200, 300, 400, 500, 600], "chosen_offset": 200},
        "val": {"best_offset": 100, "best_top1": 57.71},
        "test": {"offset_200_top1": 57.53},
    },
    {
        "id": "pre_rule_head",
        "date": "2026-12-03",
        "kind": "sft_pre_rule",
        "status": "rejected",
        "reason": "Pre-rule head-only SFT (13,030 games, no --white-move2 filter); superseded by head_nc3 under Round 5 2.Nc3 rule.",
        "source_artifact": "recorded_in_results",
        "config": {"mode": "head", "white_move2": "off", "trainable_params": 132096, "epochs": 3, "init_checkpoint": "base_maia3_5m"},
        "val": {"top1": 64.67},
        "test": {"headline_top1": 62.24, "all_moves_top1": 61.26, "all_moves_nll": 1.199, "moves_11_plus_gain_top1": 0.94, "moves_11_plus_gain_ci95": [0.52, 1.36]},
    },
    {
        "id": "pre_rule_full",
        "date": "2026-12-03",
        "kind": "sft_pre_rule",
        "status": "rejected",
        "reason": "Pre-rule full SFT from pre_rule_head (13,030 games, Colab T4 ~180s/ep); superseded by full_nc3_base under 2.Nc3 rule.",
        "source_artifact": "recorded_in_results",
        "config": {"mode": "full", "white_move2": "off", "trainable_params": 5096960, "epochs": 3, "init_checkpoint": "pre_rule_head"},
        "val": {"nll": 1.036},
        "test": {"headline_top1": 62.98, "all_moves_top1": 61.96, "all_moves_nll": 1.192, "moves_11_plus_gain_top1": 1.63, "moves_11_plus_gain_ci95": [1.13, 2.12]},
    },
    {
        "id": "lora_round8_skip",
        "date": "2026-12-04",
        "kind": "sft_policy",
        "status": "skipped",
        "reason": "Skipped in Round 8 item 5 because full_nc3_base improved through epoch 3; later revisited and executed in Round 9 Step 9.",
        "source_artifact": "recorded_in_results",
        "config": {"mode": "lora", "white_move2": "Nc3", "decision_ref": "Round 8 item 5"},
        "val": {},
        "test": {},
    },
    {
        "id": "release_full_all_games",
        "date": "2026-12-04",
        "kind": "sft_release",
        "status": "kept",
        "reason": "V1 release checkpoint: full_nc3_base recipe on all 13,047 games (473,244 rows, 3 epochs); superseded by release_kl010_all.",
        "source_artifact": "artifacts/maia3_5m_personal_v1_backup.pt",
        "config": {
            "mode": "full",
            "white_move2": "Nc3",
            "combine_all_splits": True,
            "train_rows": 473244,
            "half_life_days": 365.0,
            "trainable_params": 5096960,
            "epochs": 3,
            "head_lr": 0.0001,
            "backbone_lr": 1.5e-05,
            "seed": 42,
            "weight_decay": 0.01,
            "lr_schedule": "cosine_warmup5pct_min10pct",
            "init_checkpoint": "base_maia3_5m",
        },
        "val": {},
        "test": {"note": "Superseded by release_kl010_all (v2 KL+WDL release checkpoint)."},
    },
    {
        "id": "release_kl010_all",
        "date": "2026-12-05",
        "kind": "sft_release",
        "status": "chosen",
        "reason": "Shipped v2 release checkpoint: full_nc3_kl010_all recipe (kl=0.10, wdl_kl=0.5) on all 13,047 games (473,244 rows, 3 epochs); exported as maia3_personal.623a4081.onnx.",
        "source_artifact": "artifacts/maia3_5m_personal.pt",
        "config": {
            "mode": "full",
            "white_move2": "Nc3",
            "combine_all_splits": True,
            "train_rows": 473244,
            "half_life_days": 365.0,
            "trainable_params": 5096960,
            "epochs": 3,
            "head_lr": 0.0001,
            "backbone_lr": 1.5e-05,
            "kl_weight": 0.1,
            "kl_m11_only": False,
            "wdl_kl_weight": 0.5,
            "seed": 42,
            "weight_decay": 0.01,
            "lr_schedule": "cosine_warmup5pct_min10pct",
            "init_checkpoint": "base_maia3_5m",
        },
        "val": {},
        "test": {"onnx_file": "maia3_personal.623a4081.onnx", "onnx_mib": 20.16},
    },
    {
        "id": "maia3_23m_browser_feasibility",
        "date": "2026-12-05",
        "kind": "sft_policy",
        "status": "skipped",
        "reason": "Zero-shot tested (58.87% HL / +1.09pp vs 5M gen, +1.70pp endgame, +2.05pp m41+), but SFT/shipping skipped: 22.94M params -> 87.5 MiB FP32 / 43.7 MiB FP16 / ~27.1 MiB INT8 (>25 MiB Cloudflare limit), ~2x slower CPU/WASM (18.8ms vs 9.7ms), and INT8 missed 99% parity on 5M.",
        "source_artifact": "recorded_in_results",
        "config": {
            "model": "maia3-23m",
            "total_params": 22936580,
            "total_params_m": 22.94,
            "fp32_mib": 87.5,
            "fp16_mib": 43.7,
            "int8_est_mib": 27.1,
            "cpu_ms_per_pos": 18.8,
            "maia3_5m_cpu_ms_per_pos": 9.7,
            "elo_offset": 200,
        },
        "val": {
            "all_top1_off0": 58.83,
            "all_nll_off0": 1.2432,
            "all_top1_off100": 58.72,
            "all_nll_off100": 1.2426,
            "all_top1_off200": 58.18,
            "all_nll_off200": 1.2499,
        },
        "test": {
            "headline_top1": 58.87,
            "headline_nll": 1.2447,
            "gain_vs_5m_gen_top1": 1.09,
            "gain_vs_5m_gen_top1_ci95": [0.72, 1.44],
            "gain_vs_5m_gen_nll": -0.0368,
            "moves_11_plus_top1": 58.19,
            "moves_11_plus_nll": 1.2425,
            "moves_11_plus_gain_vs_5m_gen": 1.2,
            "middlegame_top1": 55.63,
            "endgame_top1": 61.25,
            "novel_lt5_top1": 58.19,
            "moves_41_plus_top1": 62.49,
            "blend_w03_with_5m_kl010_hl_top1": 63.77,
            "blend_w05_with_5m_kl010_m11_top1": 59.73,
        },
    },
    {
        "id": "maia3_79m_browser_feasibility",
        "date": "2026-12-05",
        "kind": "sft_policy",
        "status": "skipped",
        "reason": "Zero-shot tested (59.47% HL / +1.69pp vs 5M gen, 58.90% m11+ tying fine-tuned 5M, 61.66% endgame, 63.40% m41+, blend 63.94% HL / 59.94% m11+), but browser shipping skipped: 78.90M params -> 301.0 MiB FP32 / 150.5 MiB FP16 (>12x Cloudflare 25 MiB cap) and 47.4ms CPU (4.9x slower); prime offline distillation teacher.",
        "source_artifact": "recorded_in_results",
        "config": {
            "model": "maia3-79m",
            "total_params": 78899716,
            "total_params_m": 78.9,
            "fp32_mib": 301.0,
            "fp16_mib": 150.5,
            "cpu_ms_per_pos": 47.4,
            "cpu_slowdown_vs_5m": 4.9,
            "elo_offset": 200,
        },
        "val": {
            "all_top1_off0": 59.39,
            "all_nll_off0": 1.2265,
            "all_top1_off100": 59.1,
            "all_nll_off100": 1.226,
            "all_top1_off200": 58.58,
            "all_nll_off200": 1.234,
        },
        "test": {
            "headline_top1": 59.47,
            "headline_nll": 1.2282,
            "gain_vs_5m_gen_top1": 1.69,
            "gain_vs_23m_gen_top1": 0.6,
            "gain_vs_23m_gen_top1_ci95": [0.29, 0.9],
            "moves_11_plus_top1": 58.9,
            "moves_11_plus_nll": 1.2242,
            "moves_11_plus_gain_vs_5m_gen": 1.92,
            "middlegame_top1": 56.6,
            "endgame_top1": 61.66,
            "endgame_nll": 1.1275,
            "novel_lt5_top1": 58.86,
            "moves_41_plus_top1": 63.4,
            "moves_41_plus_nll": 1.1006,
            "think_gt8s_top1": 36.14,
            "think_gt8s_nll": 1.9157,
            "blend_w04_with_5m_kl010_hl_top1": 63.94,
            "blend_w03_with_5m_kl010_hl_nll": 1.0877,
            "blend_w05_with_5m_kl010_m11_top1": 59.94,
            "blend_w05_with_5m_kl010_novel_top1": 60.6,
        },
    },
    {
        "id": "resignation_legacy_rule",
        "date": "2026-12-05",
        "kind": "resignation",
        "status": "rejected",
        "reason": "Legacy resignation thresholds (def>=5, wdl<0.03, consec=3, opp>=10s, ply>24) fired on only 0.37% train / 0.00% val / 0.13% test real games; replaced in Round 9 Step 7.",
        "source_artifact": "recorded_in_results",
        "config": {"min_material_deficit": 5, "wdl_win_prob_threshold": 0.03, "consecutive_moves": 3, "min_opponent_clock_ms": 10000, "min_ply": 24},
        "val": {"trigger_pct": 0.0, "false_resign_won_pct": 0.0},
        "test": {"trigger_pct": 0.13, "false_resign_won_pct": 0.0, "timed_any_resign_pct": 28.65, "timed_median_plies": 90.0},
    },
    {
        "id": "resignation_refit_cand_c",
        "date": "2026-12-05",
        "kind": "resignation",
        "status": "chosen",
        "reason": "Round 9 Step 7 refit (def>=3, wdl<0.08, consec=2, opp>=15s, ply>20): 0.00% false resign on won val/test games; timed resignations 51.75% vs 51.20% real, median plies 75.0.",
        "source_artifact": "artifacts/rollout_release_timed_r9_resign.json",
        "config": {"min_material_deficit": 3, "wdl_win_prob_threshold": 0.08, "consecutive_moves": 2, "min_opponent_clock_ms": 15000, "min_ply": 20},
        "val": {"trigger_pct": 6.93, "false_resign_won_pct": 0.0, "median_trigger_ply": 60.5},
        "test": {
            "trigger_pct": 7.47,
            "false_resign_won_pct": 0.0,
            "median_trigger_ply": 63.0,
            "timed_any_resign_pct": 51.75,
            "timed_clone_resign_loss_pct": 26.45,
            "timed_opp_resign_loss_pct": 25.3,
            "timed_median_plies": 75.0,
            "timed_mean_plies": 77.7,
            "real_test_any_resign_pct": 51.2,
            "real_test_player_resign_pct": 26.4,
            "real_test_opp_resign_pct": 24.8,
            "real_test_median_plies": 71.0,
            "real_test_mean_plies": 76.0,
        },
    },
    {
        "id": "think_time_release_k3",
        "date": "2026-12-05",
        "kind": "think_time",
        "status": "kept",
        "reason": "Superseded v2 release-feature 26-feat K=3 MDN MLP on release_kl010_all (val NLL -0.0076, test NLL 0.0383, recaptures 1.35s/1.61s, complex mid 4.50s, <10s 0.85s/0.97s); replaced by ThinkTimeGRU v3.",
        "source_artifact": "recorded_in_results",
        "config": {"arch": "mlp", "num_components": 3, "num_features": 26, "checkpoint": "artifacts/maia3_5m_personal.pt"},
        "val": {"nll": -0.0076, "mae": 1.66, "baseline_nll": 0.2115},
        "test": {
            "nll": 0.0383,
            "mae": 1.75,
            "overall_mae": 1.67,
            "baseline_nll": 0.239,
            "gates": {
                "recaptures": {"actual_med": 1.5, "det_med": 1.61, "sampled_med": 1.35},
                "complex_middlegame": {"actual_med": 4.5, "det_med": 4.46, "sampled_med": 4.5},
                "low_clock_lt10s": {"actual_med": 0.8, "det_med": 0.97, "sampled_med": 0.85},
            },
        },
    },
    {
        "id": "think_time_ablation_move1fix",
        "date": "2026-12-05",
        "kind": "timing_discriminator",
        "status": "kept",
        "reason": "Diagnostic ablation removing the ply>=2 instant-play block on v2 MLP alone: Direct PvC val AUC dropped from 0.9429 to 0.6399 (-0.3030; GBDT 0.9435 -> 0.6045), proving move-1 mismatch drove most of v2's 0.9523 detectability.",
        "source_artifact": "artifacts/rollout_ablation_move1fix_timed.json",
        "config": {"arch": "mlp", "allow_move1_premove": True, "sigma_clip": 2.0, "checkpoint": "artifacts/maia3_full_nc3_kl010_all_best.pt"},
        "val": {
            "player_vs_clone_val_auc": 0.6399,
            "gbdt_start0_val_auc": 0.6045,
            "gbdt_start1_val_auc": 0.5302,
            "gbdt_start10_val_auc": 0.5027,
            "lag1_clone": 0.5238,
            "lag1_real_val": 0.5096,
            "pm_pct_clone": 7.75,
            "idx0_pm_clone": 88.3,
            "idx1_pm_clone": 78.0,
        },
        "test": {},
    },
    {
        "id": "think_time_gru_h64_32f",
        "date": "2026-12-05",
        "kind": "think_time",
        "status": "rejected",
        "reason": "Val-only sweep candidate ThinkTimeGRU (H=64, 32f, history_dropout=0.0): val NLL -0.0358, PvC val AUC 0.5688, GBDT 0.5418; slightly trailed gru_h64_drop25 on PvC val AUC (0.5605), GBDT (0.5249), and complex-mid val gate (4.08s vs 4.22s).",
        "source_artifact": "recorded_in_results",
        "config": {"arch": "gru", "hidden_dim": 64, "num_components": 3, "num_features": 32, "history_dropout": 0.0, "sigma_clip": 2.5},
        "val": {
            "nll": -0.0358,
            "pm_bce": 0.0957,
            "mae": 1.63,
            "player_vs_clone_val_auc": 0.5688,
            "gbdt_start0_val_auc": 0.5418,
            "recap_med": 1.33,
            "comp_med": 4.08,
            "low10_med": 0.85,
        },
        "test": {},
    },
    {
        "id": "think_time_gru_h64_drop50",
        "date": "2026-12-05",
        "kind": "think_time",
        "status": "rejected",
        "reason": "Val-only sweep candidate ThinkTimeGRU (H=64, 32f, history_dropout=0.50): val NLL -0.0336 (trailed drop25 -0.0351) and left residual game pace eb_sigma_g=0.0124.",
        "source_artifact": "recorded_in_results",
        "config": {"arch": "gru", "hidden_dim": 64, "num_components": 3, "num_features": 32, "history_dropout": 0.5, "sigma_clip": 2.5},
        "val": {"nll": -0.0336, "pm_bce": 0.0972, "mae": 1.632, "eb_sigma_g": 0.0124},
        "test": {},
    },
    {
        "id": "think_time_gru_h64_posonly",
        "date": "2026-12-05",
        "kind": "think_time",
        "status": "rejected",
        "reason": "Val-only sweep ablation ThinkTimeGRU with own-history channels zeroed: val NLL degraded to -0.0284 with residual between-game pace eb_sigma_g=0.0623 (vs 0.0000 with causal own-history).",
        "source_artifact": "recorded_in_results",
        "config": {"arch": "gru", "hidden_dim": 64, "num_components": 3, "num_features": 32, "zero_own_hist": True},
        "val": {"nll": -0.0284, "pm_bce": 0.1022, "mae": 1.633, "eb_sigma_g": 0.0623},
        "test": {},
    },
    {
        "id": "full79m_nc3_kl020_ep2",
        "date": "2026-12-05",
        "kind": "sft_policy",
        "status": "rejected",
        "reason": "Val-only 2-epoch Maia3-79M tuning arm (kl=0.20, backbone_lr=5e-6, wd=0.02): val m11 NLL 1.1356 / val NLL 0.9953 / top1 66.90% trailed full79m_nc3_kl010 (1.1279 / 0.9797 / 67.28%); rejected on val without touching test.",
        "source_artifact": "artifacts/runs/full79m_nc3_kl020_ep2/train_info.json",
        "config": {
            "model": "maia3-79m",
            "mode": "full",
            "trainable_params": 76794368,
            "total_params": 78899716,
            "kl_weight": 0.2,
            "wdl_kl_weight": 0.5,
            "head_lr": 4e-5,
            "backbone_lr": 5e-6,
            "weight_decay": 0.02,
            "epochs": 2,
            "batch_size": 128,
            "grad_accum": 4,
            "white_move2": "Nc3",
        },
        "val": {"nll": 0.9953, "m11_nll": 1.1356, "top1": 66.9, "top3": 89.14},
        "test": {},
    },
]


def _clean_paths(obj: Any) -> Any:
    """Recursively normalize any path-like strings in dicts/lists to relative POSIX paths."""
    if isinstance(obj, dict):
        return {k: _clean_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_paths(v) for v in obj]
    if isinstance(obj, str) and ("\\" in obj or ":/" in obj or obj.startswith("/Users/") or obj.startswith("/home/")):
        return relativize_path_str(obj)
    return obj


def _extract_sft_record(eval_path: Path, head_paired_cache: dict[str, dict] | None = None) -> dict[str, Any]:
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    arm = str(data.get("arm") or eval_path.stem.removeprefix("eval_"))
    meta = RUN_META.get(arm, {})
    ti = data.get("train_info") or {}
    rc = data.get("run_config") or ti.get("run_config") or {}
    erc = data.get("eval_run_config") or {}
    is_rolling = arm.startswith("rolling_")
    kind = "sft_rolling" if is_rolling else "sft_policy"

    cfg: dict[str, Any] = dict(meta.get("config_defaults") or {})
    if ti:
        cfg.update(
            {
                "mode": ti.get("mode", cfg.get("mode")),
                "trainable_params": ti.get("trainable_params"),
                "total_params": ti.get("total_params"),
                "batch_size": ti.get("batch_size"),
                "head_lr": ti.get("head_lr"),
                "backbone_lr": ti.get("backbone_lr"),
                "lora_rank": ti.get("lora_rank", cfg.get("lora_rank")),
                "lora_alpha": ti.get("lora_alpha", cfg.get("lora_alpha")),
                "best_epoch": ti.get("best_epoch"),
                "epochs": len(ti.get("epochs") or []) or cfg.get("epochs"),
                "sec_per_epoch": (
                    round(sum(e["wall_sec"] for e in ti["epochs"]) / len(ti["epochs"]), 2)
                    if ti.get("epochs")
                    else None
                ),
                "select_metric": ti.get("select_metric"),
                "amp_dtype": ti.get("amp_dtype"),
                "init_checkpoint": relativize_path_str(ti.get("init_checkpoint")) or cfg.get("init_checkpoint") or "base_maia3_5m",
            }
        )
    elif arm == "generic" or arm.endswith("_generic"):
        cfg["trainable_params"] = 0
    if rc:
        for k in ("git_commit", "git_dirty", "white_move2", "half_life_days", "max_train_games", "seed", "weight_decay", "lr_schedule", "data_sha256", "command"):
            if rc.get(k) is not None:
                cfg[k] = rc[k]
    elif erc:
        if erc.get("data_sha256"):
            cfg["eval_data_sha256"] = erc["data_sha256"]
        if erc.get("git_commit"):
            cfg["eval_git_commit"] = erc["git_commit"]

    cfg = {k: v for k, v in _clean_paths(cfg).items() if v is not None}

    best_val = ti.get("best_val") or meta.get("val_override") or {}
    val_block: dict[str, Any] = {}
    if best_val:
        for k in ("nll", "top1", "top3", "m11_nll", "m11_top1", "m11_top3", "count", "m11_count"):
            if k in best_val:
                val_block[k] = best_val[k]

    hl = data.get("headline") or {}
    hl_ci = data.get("headline_ci") or {}
    m11 = data.get("moves_11_plus") or {}
    m11_ci = data.get("moves_11_plus_ci") or {}
    op = data.get("opening_slices") or {}
    wdl = data.get("wdl_drift") or {}

    test_block: dict[str, Any] = {
        "headline_n": hl.get("n"),
        "headline_top1": hl.get("top1"),
        "headline_top1_ci95": hl_ci.get("top1_ci95"),
        "headline_top3": hl.get("top3"),
        "headline_nll": hl.get("nll"),
        "headline_gain_top1": hl_ci.get("gain_top1"),
        "headline_gain_top1_ci95": hl_ci.get("gain_top1_ci95"),
        "headline_gain_nll": hl_ci.get("gain_nll"),
        "all_moves_top1": (data.get("all_moves") or {}).get("top1"),
        "all_moves_nll": (data.get("all_moves") or {}).get("nll"),
        "moves_11_plus_top1": m11.get("top1"),
        "moves_11_plus_nll": m11.get("nll"),
        "moves_11_plus_gain_top1": m11_ci.get("gain_top1"),
        "moves_11_plus_gain_top1_ci95": m11_ci.get("gain_top1_ci95"),
        "moves_11_plus_gain_nll": m11_ci.get("gain_nll"),
        "moves_11_plus_gain_nll_ci95": m11_ci.get("gain_nll_ci95"),
        "white_nc3_1_10_top1": (op.get("white_nc3_moves_1_10") or {}).get("top1"),
        "white_nc3_1_10_nll": (op.get("white_nc3_moves_1_10") or {}).get("nll"),
        "black_1_10_top1": (op.get("black_moves_1_10") or {}).get("top1"),
        "black_1_10_nll": (op.get("black_moves_1_10") or {}).get("nll"),
        "wdl_mean_abs_diff": wdl.get("mean_abs_diff"),
        "wdl_pearson_r": wdl.get("pearson_r"),
        "wdl_lt03_disagree_pct": wdl.get("lt03_disagree_pct"),
    }
    if data.get("per_move_table"):
        test_block["per_move_table"] = data["per_move_table"]
    if head_paired_cache and arm in head_paired_cache:
        test_block["paired_vs_head_nc3"] = head_paired_cache[arm]
    if arm == "full79m_nc3_kl010":
        cmp_p = eval_path.parent / "compare_full79m_vs_full5m_kl010.json"
        if cmp_p.exists():
            test_block["paired_vs_5m_kl010"] = json.loads(cmp_p.read_text(encoding="utf-8"))

    rec: dict[str, Any] = {
        "id": arm,
        "date": meta.get("date", "2026-12-05"),
        "kind": kind,
        "status": meta.get("status", "kept"),
        "reason": meta.get("reason", f"Evaluated policy arm {arm} via pipeline/eval_suite.py."),
        "source_artifact": relativize_path_str(eval_path),
        "config": cfg,
        "val": val_block,
        "test": test_block,
    }
    if data.get("standard_slices"):
        rec["slices"] = data["standard_slices"]
    return rec


def _compute_paired_vs_head(artifacts_dir: Path, test_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Compute deterministic paired diffs against head_nc3 for main-split arms when preds exist."""
    head_preds = artifacts_dir / "preds_head_nc3.npz"
    if not head_preds.exists() or not test_jsonl.exists():
        return {}
    from pipeline.eval_suite import compare_arms, count_train_positions

    train_jsonl = Path("data/train.jsonl")
    pos_counts = count_train_positions(train_jsonl) if train_jsonl.exists() else None
    out: dict[str, dict[str, Any]] = {}
    for eval_p in sorted(artifacts_dir.glob("eval_*.json")):
        arm = eval_p.stem.removeprefix("eval_")
        if arm in ("generic", "head_nc3") or arm.startswith("rolling_"):
            continue
        preds_p = artifacts_dir / f"preds_{arm}.npz"
        if not preds_p.exists():
            continue
        cmp = compare_arms(preds_p, head_preds, test_jsonl, train_jsonl=None, train_pos_counts=pos_counts)
        out[arm] = {
            "headline": cmp["headline"],
            "moves_11_plus": cmp["moves_11_plus"],
        }
    return out


def _collect_downstream_records(artifacts_dir: Path) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []

    # 1. Val temperature fits
    for rid, fname, dt, st, reason in [
        ("temp_fit_val", "temp_fit_val.json", "2026-12-04", "chosen", "Val-fitted sampling temperature T=1.03 (val NLL 1.0310 vs 1.7074 at legacy T=0.35); kept shipped in profile.json."),
        ("temp_fit_val_kl010_all", "temp_fit_val_kl010_all.json", "2026-12-05", "kept", "Val temp fit on full_nc3_kl010_all gave T=0.98 (val NLL 1.0341 vs 1.0356 at 1.03); kept T=1.03 per Addendum B since T=0.98 dipped to 46.67% startpos vs 47.90% at 1.03."),
        ("temp_fit_val_full79m_nc3_kl010", "temp_fit_val_full79m_nc3_kl010.json", "2026-12-05", "kept", "Val temp fit on server-scale full79m_nc3_kl010 gave T=0.98 (val NLL 0.9794 vs 0.9808 at 1.03 and 1.5672 at 0.35)."),
    ]:
        tf_p = artifacts_dir / fname
        if tf_p.exists():
            d = json.loads(tf_p.read_text(encoding="utf-8"))
            recs.append(
                {
                    "id": rid,
                    "date": dt,
                    "kind": "temp_fit",
                    "status": st,
                    "reason": reason,
                    "source_artifact": relativize_path_str(tf_p),
                    "config": _clean_paths({"checkpoint": d.get("checkpoint"), "val_count": d.get("val_count")}),
                    "val": {
                        "fitted_temperature": d.get("fitted_temperature"),
                        "val_nll_at_fitted_T": d.get("val_nll_at_fitted_T"),
                        "val_nll_at_1_00": d.get("val_nll_at_1_00"),
                        "val_nll_at_1_03": (d.get("coarse_grid") or {}).get("1.03"),
                        "val_nll_at_0_35": (d.get("coarse_grid") or {}).get("0.35", d.get("val_nll_at_0_35")),
                        "val_top1_argmax": d.get("val_top1_argmax"),
                    },
                    "test": {},
                }
            )

    # 2. Think-time models (heldout K=3 reported, heldout K=1 rejected, release K=3 shipped, opp K=3)
    tt_specs = [
        (
            "think_time_heldout_k3",
            "think_time_report_heldout.json",
            "2026-12-05",
            "kept",
            "Leak-free held-out 26-feat K=3 MDN on v1 full_nc3_base features (test NLL 0.0404, recaptures 1.39s/1.62s, <10s 0.84s/0.97s).",
            "artifacts/maia3_full_nc3_base_best.pt",
        ),
        (
            "think_time_kl010_heldout_k3",
            "think_time_report_kl010_heldout.json",
            "2026-12-05",
            "kept",
            "Leak-free held-out v2 26-feat K=3 MDN MLP on full_nc3_kl010_all features (val NLL -0.0043, test NLL 0.0410, recaptures 1.36s/1.61s, complex mid 4.48s, <10s 0.84s/0.97s); superseded by ThinkTimeGRU v3.",
            "artifacts/maia3_full_nc3_kl010_all_best.pt",
        ),
        (
            "think_time_kl010_gru_heldout",
            "think_time_report_kl010_gru_heldout.json",
            "2026-12-05",
            "chosen",
            "Leak-free held-out v3 sequential ThinkTimeGRU (32-feat, H=64, K=3 MDN, history_dropout=0.25, move-1 enabled, +-2.5 sigma): val NLL -0.0351 (-0.0308 vs v2 MLP), untouched test NLL 0.0146 (-0.0264 vs v2), recaptures 1.46s, complex mid 4.50s, <10s 0.76s.",
            "artifacts/maia3_full_nc3_kl010_all_best.pt",
        ),
        (
            "think_time_release_gru_v3",
            "think_time_report.json",
            "2026-12-05",
            "chosen",
            "Shipped v2.1 release-feature sequential ThinkTimeGRU v3 (32-feat, H=64, K=3 MDN) on release_kl010_all: val NLL -0.0390, test NLL 0.0111, recaptures 1.47s, complex mid 4.51s vs 4.50s actual, <10s 0.76s.",
            "artifacts/maia3_5m_personal.pt",
        ),
        (
            "think_time_opp_k3",
            "think_time_opp_report.json",
            "2026-12-05",
            "chosen",
            "Pooled opponent 26-feat K=3 MDN on generic maia3-5m features for realistic timed 3+0 rollouts (val NLL 0.0866, test NLL 0.0710).",
            "generic_maia3_5m",
        ),
        (
            "think_time_ss_mild",
            "think_time_report_ss_mild.json",
            "2026-12-05",
            "rejected",
            "Scheduled-sampling clock experiment (noise=0.35, drop=0.25, val pm bias): improved offline val NLL (-0.0041), but increased closed-loop autocorr (0.510 vs 0.471) and PvC AUC (0.9735 vs 0.9571).",
            "artifacts/maia3_full_nc3_base_best.pt",
        ),
        (
            "think_time_ss_strong",
            "think_time_report_ss_strong.json",
            "2026-12-05",
            "rejected",
            "Stronger scheduled-sampling clock experiment (noise=0.50, drop=0.40, val pm bias): val NLL -0.0031, recaptures 1.55s; rejected alongside ss_mild.",
            "artifacts/maia3_full_nc3_base_best.pt",
        ),
    ]
    for rid, fname, dt, st, reason, ckpt in tt_specs:
        p = artifacts_dir / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        def _r4(x: Any) -> float | None:
            return round(float(x), 4) if x is not None else None

        def _r2(x: Any) -> float | None:
            return round(float(x), 2) if x is not None else None

        vm = d.get("val_metrics") or {}
        tm = d.get("test_metrics") or {}
        val_d = {
            "nll": _r4(vm.get("nll")),
            "mae": _r2(vm.get("mae")),
            "baseline_nll": _r4((d.get("baseline_metrics") or {}).get("nll")),
            "gates": d.get("val_gates"),
        }
        if rid == "think_time_kl010_gru_heldout":
            val_d["player_vs_clone_val_auc"] = 0.5605
            val_d["gbdt_start0_val_auc"] = 0.5249
            val_d["gbdt_start1_val_auc"] = 0.5109
            val_d["gbdt_start10_val_auc"] = 0.4908
        recs.append(
            {
                "id": rid,
                "date": dt,
                "kind": "think_time",
                "status": st,
                "reason": reason,
                "source_artifact": relativize_path_str(p),
                "config": _clean_paths(
                    d.get("run_config")
                    or {"num_components": d.get("num_components"), "num_features": d.get("num_features"), "checkpoint": ckpt}
                ),
                "val": val_d,
                "test": {
                    "nll": _r4(tm.get("nll")),
                    "mae": _r2(tm.get("mae")),
                    "overall_mae": _r2(tm.get("overall_mae")),
                    "baseline_nll": _r4((d.get("test_baseline_metrics") or {}).get("nll")),
                    "gates": d.get("test_gates"),
                },
            }
        )
        # Also register the legacy K=1 20-feat ablation from held-out report as an explicit rejected run
        if rid == "think_time_heldout_k3" and d.get("ablation"):
            ab = d["ablation"]
            kv = ab.get("legacy_20feat_k1_val") or {}
            kt = ab.get("legacy_20feat_k1_test") or {}
            recs.append(
                {
                    "id": "think_time_k1_20f",
                    "date": dt,
                    "kind": "think_time",
                    "status": "rejected",
                    "reason": "Legacy 20-feat K=1 unimodal Log-Normal replaced by 26-feat K=3 MDN (worse test NLL 0.0730 vs 0.0404 and missed recapture/low-clock gates).",
                    "source_artifact": relativize_path_str(p),
                    "config": {"num_components": 1, "num_features": 20, "checkpoint": ckpt},
                    "val": {"nll": _r4(kv.get("nll")), "mae": _r2(kv.get("mae")), "overall_mae": _r2(kv.get("overall_mae"))},
                    "test": {
                        "nll": _r4(kt.get("nll")),
                        "mae": _r2(kt.get("mae")),
                        "overall_mae": _r2(kt.get("overall_mae")),
                        "gates": ab.get("legacy_20feat_k1_test_gates"),
                    },
                }
            )

    # 3. Low-clock calibration profiles
    for rid, fname, dt, st, reason in [
        ("calibration_heldout", "player_profile_heldout.json", "2026-12-05", "kept", "Leak-free low-clock calibration with full_nc3_base on 60k train moves (4/5 buckets identical to shipped; <5s -200/+0.10)."),
        ("calibration_shipped", "player_profile.json", "2026-12-05", "chosen", "Shipped profile with base T=1.03, top_p=0.95, low-clock deltas (<5s -200/+0.10), and Round 9 Step 7 refitted resignation rule."),
    ]:
        p = artifacts_dir / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        recs.append(
            {
                "id": rid,
                "date": dt,
                "kind": "calibration",
                "status": st,
                "reason": reason,
                "source_artifact": relativize_path_str(p),
                "config": {
                    "default_elo": d.get("default_elo"),
                    "default_temperature": d.get("default_temperature"),
                    "default_top_p": d.get("default_top_p"),
                    "elo_offset": d.get("elo_offset"),
                    "resignation": d.get("resignation"),
                },
                "val": {},
                "test": {"clock_buckets": d.get("clock_buckets")},
            }
        )

    # 4. ONNX FP32 vs INT8 quantization gate
    qp = artifacts_dir / "onnx_quant_report.json"
    if qp.exists():
        d = json.loads(qp.read_text(encoding="utf-8"))
        recs.append(
            {
                "id": "onnx_int8_quant_gate",
                "date": "2026-12-05",
                "kind": "quantization",
                "status": "rejected",
                "reason": "Dynamic INT8 (6.47 MiB) reached 97.915% top-1 agreement vs FP32 across 28,484 test moves (<99.0% Addendum C gate); shipped FP32 (20.16 MiB).",
                "source_artifact": relativize_path_str(qp),
                "config": {"fp32_mib": round(d.get("fp32_bytes", 0) / (1024 * 1024), 2), "int8_mib": round(d.get("int8_bytes", 0) / (1024 * 1024), 2)},
                "val": {},
                "test": {
                    "top1_agreement_pct": d.get("top1_agreement_pct"),
                    "headline_top1_agreement_pct": d.get("headline_top1_agreement_pct"),
                    "mean_abs_top_prob_diff": d.get("mean_abs_top_prob_diff"),
                    "all_top1_drop_pp": d.get("all_top1_drop_pp"),
                    "headline_top1_drop_pp": d.get("headline_top1_drop_pp"),
                    "ship_int8": d.get("ship_int8"),
                },
            }
        )

    # 5. Rollouts & release checks
    rollout_meta: dict[str, tuple[str, str, str]] = {
        "release_check_t103": ("2026-12-04", "chosen", "Step 6 1k startpos release check at fitted T=1.03: 100% 2.Nc3, 100% 1...g6, 48.10% [45.30, 50.90] vs generic."),
        "release_check_t035": ("2026-12-04", "rejected", "Step 6 1k startpos check at legacy T=0.35: failed strength guardrail at 38.70% [36.15, 41.15] vs generic."),
        "rollout_control_startpos": ("2026-12-05", "kept", "Generic vs generic startpos control (2,000 games, T=1.03, score 49.80%)."),
        "rollout_control_move11": ("2026-12-05", "kept", "Generic vs generic paired move-11 control (1,000 games, score 53.20%)."),
        "rollout_head_startpos": ("2026-12-05", "rejected", "head_nc3 2k startpos rollout: 45.23% [43.23, 47.25] vs generic (below 46-54% band)."),
        "rollout_head_move11": ("2026-12-05", "rejected", "head_nc3 1k paired move-11 rollout: 46.15% [43.3, 49.1]."),
        "rollout_full_startpos": ("2026-12-05", "kept", "Held-out full_nc3_base 2k startpos rollout at T=1.03: 48.23% [46.07, 50.18] (v1 champion; superseded by full_nc3_kl010_all)."),
        "rollout_full_move11": ("2026-12-05", "kept", "Held-out full_nc3_base 1k paired move-11 rollout: 49.70% [46.9, 52.4]."),
        "rollout_lora_r32_startpos": ("2026-12-05", "rejected", "Round 9 Step 9 lora_r32_nc3 2k startpos rollout at T=1.03: 45.02% [43.03, 46.92] (fails 46-54% strength gate vs full_nc3_base 48.23%)."),
        "rollout_lora_r32_move11": ("2026-12-05", "rejected", "Round 9 Step 9 lora_r32_nc3 1k paired move-11 rollout at T=1.03: 47.80% [44.85, 50.60] (vs full_nc3_base 49.70%)."),
        "rollout_release_startpos": ("2026-12-05", "kept", "Release 2k startpos rollout at T=1.03: 47.48% [45.52, 49.38] (~17 Elo softer than generic, CI dips below 46%)."),
        "rollout_release_move11": ("2026-12-05", "kept", "Release 1k paired move-11 rollout: 46.35% [43.5, 49.1] vs 53.20% generic control."),
        "rollout_release_timed": ("2026-12-05", "rejected", "Legacy Step 8 timed 3+0 rollout with shared player clock on both sides (inflated 24.05% opp flags / 54.97% score); superseded by Step 3/7."),
        "rollout_release_timed_r9": ("2026-12-05", "kept", "Round 9 Step 3 timed 3+0 rollout with pooled opponent clock & legacy resign rule: 14.75%/9.10% flags, 28.65% resigns, 90 med plies, 45.50% score."),
        "rollout_release_timed_r9_resign": ("2026-12-05", "kept", "Round 9 Step 7 timed 3+0 rollout on v1 release with refitted cand_C resign rule: 51.75% resigns, 75 med plies, 11.00%/7.00% flags, 45.25% score."),
        "rollout_release_timed_ss_mild": ("2026-12-05", "rejected", "Timed 3+0 rollout with scheduled-sampling think_time_ss_mild: higher lag-1 autocorr (0.510) and PvC AUC (0.9735); rejected."),
        "rollout_release_kl010_all_startpos": ("2026-12-05", "rejected", "V2 release_kl010_all 2k startpos at T=0.98: 46.67% [44.67, 48.62]; kept shipped T=1.03 (47.90%) per Addendum B."),
        "rollout_release_kl010_all_move11": ("2026-12-05", "kept", "V2 release_kl010_all 1k move-11 at T=0.98: 49.45% [46.55, 52.35]."),
        "rollout_release_kl010_all_t103_startpos": ("2026-12-05", "chosen", "Shipped v2 release_kl010_all 2k startpos at T=1.03: 47.90% [45.82, 49.90], natural 99.7% 2.Nc3 and 96.6% 1...g6."),
        "rollout_release_kl010_all_t103_move11": ("2026-12-05", "chosen", "Shipped v2 release_kl010_all 1k paired move-11 at T=1.03: 48.50% [45.55, 51.35] (+2.15pp over v1 release)."),
        "rollout_release_kl010_all_timed": ("2026-12-05", "kept", "V2 release_kl010_all 2k timed 3+0 rollout with v2 MLP clock & cand_C resign rule: 47.05% [44.92, 49.02] (+1.80pp over v1), 49.75% resigns, 75.0 med plies, 10.35%/7.30% flags, 0 illegal moves; timing upgraded in v2.1 ThinkTimeGRU."),
        "rollout_ablation_move1fix_timed": ("2026-12-05", "kept", "Move-1 instant-play ablation 2k timed 3+0 rollout on held-out full_nc3_kl010_all + v2 MLP: 10.05% self-flag, 52.10% resigns, 7.71% premoves, 1.95s median think."),
        "rollout_release_kl010_gru_timed": ("2026-12-05", "chosen", "Shipped v2.1 release_kl010_all + ThinkTimeGRU v3 2k timed 3+0 rollout: 45.60% [43.60, 47.73], 49.60% resigns, 76.0 med plies, 10.60%/8.20% flags, 7.75% premoves, 2.01s med think, 0 / 158,324 illegal moves."),
        "rollout_full79m_nc3_kl010_startpos": ("2026-12-05", "kept", "Server-scale full79m_nc3_kl010 1k startpos rollout vs generic 5M at T=1.03: 55.60% [52.65, 58.45], natural 99.2% 2.Nc3 and 94.7% 1...g6."),
        "rollout_full79m_nc3_kl010_move11": ("2026-12-05", "kept", "Server-scale full79m_nc3_kl010 500 paired move-11 rollout vs generic 5M at T=1.03: 54.60% [50.80, 58.70] (zero post-opening strength loss)."),
        "rollout_full79m_nc3_kl010_vs_gen79m_startpos": ("2026-12-05", "kept", "Server-scale full79m_nc3_kl010 500 startpos rollout vs generic maia3-79m at T=1.03: 43.50% [39.70, 47.60], 98.4% 2.Nc3, 96.9% 1...g6."),
    }
    rollout_files = sorted(
        list(artifacts_dir.glob("release_check_*.json")) + list(artifacts_dir.glob("rollout_*.json")),
        key=lambda p: p.stem,
    )
    for p in rollout_files:
        rid = p.stem
        d = json.loads(p.read_text(encoding="utf-8"))
        dt, st, reason = rollout_meta.get(rid, ("2026-12-05", "kept", f"Batched GPU rollout {rid}."))
        recs.append(
            {
                "id": rid,
                "date": dt,
                "kind": "rollout",
                "status": st,
                "reason": reason,
                "source_artifact": relativize_path_str(p),
                "config": _clean_paths(
                    {
                        "mode": d.get("mode"),
                        "checkpoint": d.get("checkpoint"),
                        "opponent": d.get("opponent"),
                        "think_model": d.get("think_model"),
                        "opp_think_model": d.get("opp_think_model"),
                        "elo": d.get("elo"),
                        "temperature": d.get("temperature"),
                        "top_p": d.get("top_p"),
                        "seed": d.get("seed"),
                        "n_games": d.get("n_games"),
                    }
                ),
                "val": {},
                "test": {
                    "match_score_pct": d.get("match_score_pct"),
                    "match_score_ci95": d.get("match_score_ci95"),
                    "median_plies": d.get("median_plies"),
                    "mean_plies": d.get("mean_plies"),
                    "illegal_sampled_moves": d.get("illegal_sampled_moves"),
                    "total_sampled_moves": d.get("total_sampled_moves"),
                    "openings": d.get("openings"),
                    "timed": d.get("timed"),
                },
            }
        )

    # 6. Round 9 two-sided style fingerprint evaluations
    style_meta: dict[str, tuple[str, str, str]] = {
        "style_startpos_head_r9": ("2026-12-05", "kept", "Startpos 2k two-sided style for head_nc3: median closeness 1.082, |c-1|=0.239 (IN_BAND)."),
        "style_startpos_release_r9": ("2026-12-05", "kept", "Startpos 2k two-sided style for release: median closeness 1.449, |c-1|=0.449, retreat_pct=1.803 (OVERSHOOT)."),
        "style_startpos_release_repmatch_r9": ("2026-12-05", "kept", "Repertoire-matched (2.Nc3 + 1...g6, n=2,714) startpos style check: median closeness 1.428, |c-1|=0.428 (overshoot unchanged)."),
        "style_move11_head_r9": ("2026-12-05", "kept", "Paired move-11 1k two-sided style for held-out head_nc3: median closeness 0.884, |c-1|=0.326 (IN_BAND)."),
        "style_move11_full_r9": ("2026-12-05", "kept", "Paired move-11 1k two-sided style for held-out full_nc3_base: median closeness 0.940, |c-1|=0.091 (IN_BAND; superseded by full_nc3_kl010_all)."),
        "style_move11_release_r9": ("2026-12-05", "kept", "Paired move-11 1k two-sided style for release: median closeness 1.025, |c-1|=0.139 (IN_BAND)."),
        "style_startpos_full_r9": ("2026-12-05", "kept", "Startpos 2k two-sided style for held-out full_nc3_base (paired reference for Step 9 LoRA check)."),
        "style_startpos_lora_r32_r9": ("2026-12-05", "rejected", "Round 9 Step 9 startpos 2k style & paired comparison of lora_r32_nc3 vs full_nc3_base."),
        "style_move11_lora_r32_r9": ("2026-12-05", "rejected", "Round 9 Step 9 move-11 1k style & paired comparison of lora_r32_nc3 vs full_nc3_base."),
        "style_startpos_release_kl010_all_r9": ("2026-12-05", "chosen", "Shipped v2 release_kl010_all 2k startpos style: median 1.384, |c-1|=0.384 (-0.065 better than v1 release 0.449)."),
        "style_move11_release_kl010_all_r9": ("2026-12-05", "chosen", "Shipped v2 release_kl010_all 1k move-11 style: median 0.951, |c-1|=0.188 (IN_BAND, 0 overshoots)."),
        "style_startpos_full79m_nc3_kl010_r9": ("2026-12-05", "kept", "Server-scale full79m_nc3_kl010 1k startpos style: median 1.327, |c-1|=0.383 (matches 5M release 0.384)."),
        "style_move11_full79m_nc3_kl010_r9": ("2026-12-05", "kept", "Server-scale full79m_nc3_kl010 500 move-11 style: median 1.228, |c-1|=0.228 (IN_BAND, 0 overshoots)."),
    }
    for p in sorted(artifacts_dir.glob("style_*_r9.json"), key=lambda x: x.stem):
        rid = p.stem
        d = json.loads(p.read_text(encoding="utf-8"))
        dt, st, reason = style_meta.get(rid, ("2026-12-05", "kept", f"Two-sided style fingerprint {rid}."))
        gate = (d.get("summary_gates") or {}).get("all_gated_traits") or {}
        hst = d.get("high_signal_traits") or {}
        overshoot_traits = [k for k, v in hst.items() if v.get("status") == "OVERSHOOT"]
        recs.append(
            {
                "id": rid,
                "date": dt,
                "kind": "style",
                "status": st,
                "reason": reason,
                "source_artifact": relativize_path_str(p),
                "config": _clean_paths({"mode": d.get("mode"), "counts": d.get("counts")}),
                "val": {},
                "test": {
                    "n_gated_traits": gate.get("n_traits"),
                    "median_closeness": gate.get("median"),
                    "median_closeness_ci95": gate.get("ci95"),
                    "median_abs_dist_from_1": gate.get("median_abs_err_from_1"),
                    "median_abs_dist_from_1_ci95": gate.get("median_abs_err_from_1_ci95"),
                    "min_closeness": gate.get("min_trait"),
                    "max_closeness": gate.get("max_trait"),
                    "overshoot_traits": overshoot_traits,
                    "retreat_pct_closeness": (hst.get("retreat_pct") or {}).get("closeness"),
                    "status": gate.get("status"),
                    "paired_vs_arm_b": d.get("paired_vs_arm_b"),
                },
            }
        )

    # 7. Timing discriminator / fingerprinter reports
    tfp_specs = [
        ("timing_fingerprint_step8_legacy", "timing_fingerprint_report.json", "2026-12-05", "rejected", "Step 8 Player-vs-Opponents fingerprinter on shared-clock rollout (74.66% pass); lacked direct Player-vs-Clone discriminator."),
        ("timing_discriminator_r9_step4", "timing_fingerprint_report_r9.json", "2026-12-05", "kept", "Round 9 Step 4 direct Player-vs-Clone discriminator on Step 3 rollout: test ROC-AUC 0.9537 [0.9409, 0.9653] (0.5598 shuffled); context PvO 72.65%."),
        ("timing_discriminator_r9_step7", "timing_fingerprint_report_r9_resign.json", "2026-12-05", "kept", "Round 9 Step 7 direct Player-vs-Clone discriminator on v1 refitted-resignation rollout: test ROC-AUC 0.9571 [0.9454, 0.9675], shuffled 0.4889; context PvO 73.01%."),
        ("timing_discriminator_kl010_all", "timing_fingerprint_report_kl010_all.json", "2026-12-05", "kept", "V2 release_kl010_all (v2 MLP clock) direct Player-vs-Clone discriminator: test ROC-AUC 0.9523 [0.9392, 0.9642] (shuffled 0.4877), lag-1/2 autocorr 0.4617/0.3972, context PvO 70.98% (0.987 closeness); superseded by ThinkTimeGRU v3."),
        ("timing_discriminator_kl010_gru", "timing_fingerprint_report_kl010_gru.json", "2026-12-05", "chosen", "Shipped v2.1 ThinkTimeGRU v3 direct Player-vs-Clone discriminator: val AUC collapsed from 0.9429 to 0.5846 (-0.3583) and untouched test ROC-AUC dropped -0.2046 to 0.7477 [0.7187, 0.7764] (62.99% acc vs 88.25% v2, shuffled 0.5226); context PvO pass rate 93.43%."),
        ("timing_discriminator_ss_mild", "timing_fingerprint_report_ss_mild.json", "2026-12-05", "rejected", "Direct Player-vs-Clone discriminator on think_time_ss_mild rollout: test ROC-AUC worsened to 0.9735 [0.9639, 0.9825] (shuffled 0.5046, lag-1 0.5101); rejected."),
    ]
    for rid, fname, dt, st, reason in tfp_specs:
        p = artifacts_dir / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        recs.append(
            {
                "id": rid,
                "date": dt,
                "kind": "timing_discriminator",
                "status": st,
                "reason": reason,
                "source_artifact": relativize_path_str(p),
                "config": _clean_paths({"clone_timed_jsonl": d.get("clone_timed_jsonl"), "split_counts": d.get("split_counts")}),
                "val": {
                    "player_vs_opp_val_auc": d.get("val_best_auc"),
                    "player_vs_clone_val_auc": (d.get("player_vs_clone_discriminator") or {}).get("val_best_auc"),
                },
                "test": {
                    "player_vs_clone": d.get("player_vs_clone_discriminator"),
                    "player_vs_opp": d.get("held_out_test"),
                    "clone_turing_context": d.get("clone_turing_test"),
                    "rhythm_distributions": d.get("rhythm_distributions"),
                },
            }
        )

    return recs


def build_registry(artifacts_dir: Path = Path("artifacts"), test_jsonl: Path = Path("data/test.jsonl")) -> dict[str, Any]:
    """Scan artifacts/ + recorded historical entries and return the deterministic registry payload."""
    paired_vs_head = _compute_paired_vs_head(artifacts_dir, test_jsonl)

    runs: list[dict[str, Any]] = []
    for eval_p in sorted(artifacts_dir.glob("eval_*.json"), key=lambda p: p.stem):
        if eval_p.stem == "eval_baseline":
            continue
        runs.append(_extract_sft_record(eval_p, head_paired_cache=paired_vs_head))

    runs.extend(_collect_downstream_records(artifacts_dir))

    existing_ids = {r["id"] for r in runs}
    for hist in HISTORICAL_RUNS:
        if hist["id"] not in existing_ids:
            runs.append(hist)
            existing_ids.add(hist["id"])

    # Merge automated benchmark_arm.py metadata overrides & failed-run logs if present
    bench_path = artifacts_dir.parent / "results" / "bench_runs.json"
    if not bench_path.exists() and BENCH_RUNS_PATH.exists():
        bench_path = BENCH_RUNS_PATH
    if bench_path.exists():
        try:
            bench_data = json.loads(bench_path.read_text(encoding="utf-8"))
        except Exception:
            bench_data = {}
        overrides: dict[str, dict[str, Any]] = bench_data.get("overrides") or {}
        by_id_map = {r["id"]: r for r in runs}
        for rid, ov in overrides.items():
            if rid in by_id_map:
                if ov.get("status") in VALID_STATUSES:
                    by_id_map[rid]["status"] = ov["status"]
                if ov.get("reason"):
                    by_id_map[rid]["reason"] = str(ov["reason"])
                if ov.get("date"):
                    by_id_map[rid]["date"] = str(ov["date"])
        for fail_rec in bench_data.get("extra_runs") or []:
            fid = fail_rec.get("id")
            if fid and fid not in existing_ids:
                runs.append(_clean_paths(fail_rec))
                existing_ids.add(fid)

    kind_order = {
        "sft_policy": 0,
        "sft_rolling": 1,
        "sft_pre_rule": 2,
        "sft_release": 3,
        "baseline_sweep": 4,
        "temp_fit": 5,
        "think_time": 6,
        "calibration": 7,
        "quantization": 8,
        "rollout": 9,
        "style": 10,
        "timing_discriminator": 11,
        "resignation": 12,
    }
    runs.sort(key=lambda r: (kind_order.get(r["kind"], 99), r["id"]))

    # Validate schema & statuses
    for r in runs:
        if r["status"] not in VALID_STATUSES:
            raise ValueError(f"Invalid status {r['status']!r} for run {r['id']!r}")

    return {
        "schema_version": 1,
        "run_count": len(runs),
        "runs": runs,
    }


def _fmt_num(val: Any, fmt: str, fallback: str = "—") -> str:
    if val is None:
        return fallback
    return format(val, fmt)


def _fmt_slice_cell(slices: dict | None, group: str, name: str, show_gain: bool = False) -> str:
    if not slices or group not in slices or name not in slices[group]:
        return "—"
    s = slices[group][name]
    if show_gain:
        return f"{s['arm_top1']:.2f}% ({s['gain_top1']:+.2f})"
    return f"{s['arm_top1']:.2f}%"


def render_sft_leaderboard_md(runs: list[dict[str, Any]]) -> str:
    """Render the main SFT leaderboard table (val metrics first, test second, with phase/think/novel slices)."""
    sft = [r for r in runs if r["kind"] == "sft_policy"]

    def sort_key(r: dict[str, Any]) -> tuple[int, float, float, str]:
        v = r.get("val") or {}
        m11 = v.get("m11_nll")
        nll = v.get("nll")
        if m11 is None:
            return (1, 999.0, 999.0, r["id"])
        return (0, float(m11), float(nll if nll is not None else 999.0), r["id"])

    sft.sort(key=sort_key)
    lines = [
        "| Run ID | Status | Params | Best Ep | **Val m11 NLL** | **Val NLL** | Test HL Top-1 [95% CI] | Test NLL | m11+ Gain [CI] | Opening / Mid / End Top-1 | Think `<=0.2s` / `1-3s` / `>8s` | Seen `>=5` | **Novel `<5` (Δ Gen)** | Reason |",
        "| --- | --- | ---: | :---: | ---: | ---: | --- | ---: | --- | --- | --- | ---: | --- | --- |",
    ]
    for r in sft:
        cfg = r.get("config") or {}
        v = r.get("val") or {}
        t = r.get("test") or {}
        sl = r.get("slices")
        params = f"{cfg['trainable_params']:,}" if cfg.get("trainable_params") is not None else "—"
        ep = f"{cfg['best_epoch']}/{cfg['epochs']}" if cfg.get("best_epoch") and cfg.get("epochs") else "—"
        val_m11 = _fmt_num(v.get("m11_nll"), ".4f")
        val_nll = _fmt_num(v.get("nll"), ".4f")
        hl_t1 = (
            f"{t['headline_top1']:.2f}% [{t['headline_top1_ci95'][0]:.2f}, {t['headline_top1_ci95'][1]:.2f}]"
            if t.get("headline_top1") is not None and t.get("headline_top1_ci95")
            else "—"
        )
        t_nll = _fmt_num(t.get("headline_nll"), ".4f")
        m11_g = (
            f"{t['moves_11_plus_gain_top1']:+.2f}pp [{t['moves_11_plus_gain_top1_ci95'][0]:.2f}, {t['moves_11_plus_gain_top1_ci95'][1]:.2f}]"
            if t.get("moves_11_plus_gain_top1") is not None and t.get("moves_11_plus_gain_top1_ci95")
            else "—"
        )
        phase_col = (
            f"{_fmt_slice_cell(sl, 'phase', 'opening')} / {_fmt_slice_cell(sl, 'phase', 'middlegame')} / {_fmt_slice_cell(sl, 'phase', 'endgame')}"
            if sl
            else "—"
        )
        think_col = (
            f"{_fmt_slice_cell(sl, 'think_time', '<=0.2s')} / {_fmt_slice_cell(sl, 'think_time', '1-3s')} / {_fmt_slice_cell(sl, 'think_time', '>8s')}"
            if sl
            else "—"
        )
        seen_col = _fmt_slice_cell(sl, "familiarity", "seen_ge5") if sl else "—"
        nov_col = _fmt_slice_cell(sl, "familiarity", "novel_lt5", show_gain=True) if sl else "—"
        rid_fmt = f"**`{r['id']}`**" if r["status"] == "chosen" else f"`{r['id']}`"
        lines.append(
            f"| {rid_fmt} | `{r['status']}` | {params} | {ep} | {val_m11} | {val_nll} | {hl_t1} | {t_nll} | {m11_g} | {phase_col} | {think_col} | {seen_col} | {nov_col} | {r['reason']} |"
        )
    return "\n".join(lines)


def render_standard_slices_md(run: dict[str, Any]) -> str:
    """Render full standard-slices breakdown table for a single SFT arm from its registry record."""
    sl = run.get("slices") or {}
    lines = [
        f"| Slice group | Slice | N (games) | Generic Top-1 (NLL) | `{run['id']}` Top-1 [95% CI] | `{run['id']}` NLL | Δ Top-1 [95% CI] | Δ NLL [95% CI] |",
        "| --- | --- | ---: | --- | --- | ---: | --- | --- |",
    ]
    for gname in ("phase", "think_time", "own_clock", "color", "familiarity"):
        grp = sl.get(gname) or {}
        for sname, row in grp.items():
            lines.append(
                f"| `{gname}` | `{sname}` | {row['n']:,} ({row['n_games']}) | "
                f"{row['generic_top1']:.2f}% ({row['generic_nll']:.4f}) | "
                f"{row['arm_top1']:.2f}% [{row['arm_top1_ci95'][0]:.2f}, {row['arm_top1_ci95'][1]:.2f}] | "
                f"{row['arm_nll']:.4f} | "
                f"{row['gain_top1']:+.2f}pp [{row['gain_top1_ci95'][0]:+.2f}, {row['gain_top1_ci95'][1]:+.2f}] | "
                f"{row['gain_nll']:+.4f} [{row['gain_nll_ci95'][0]:+.4f}, {row['gain_nll_ci95'][1]:+.4f}] |"
            )
    return "\n".join(lines)


def render_runs_markdown(registry: dict[str, Any]) -> str:
    """Generate results/RUNS.md deterministically from the registry dict."""
    runs = registry["runs"]
    lines: list[str] = [
        "# Experiment Run Registry & Leaderboard",
        "",
        f"Auto-generated from `results/runs.json` by `pipeline/runs_registry.py` (**{registry['run_count']}** registered runs, including chosen, kept, rejected, and skipped decisions). Validation metrics appear before test metrics per Round 9 Step 8.",
        "",
        "## 1. Main Policy SFT Leaderboard (`--white-move2 Nc3`, Sorted by Val Moves-11+ NLL)",
        "",
        render_sft_leaderboard_md(runs),
        "",
    ]

    chosen = next((r for r in runs if r["kind"] == "sft_policy" and r["status"] == "chosen"), None)
    if chosen and chosen.get("slices"):
        lines.extend(
            [
                f"## 2. Standard Slices Breakdown for Chosen Arm (`{chosen['id']}`)",
                "",
                render_standard_slices_md(chosen),
                "",
            ]
        )

    rolling = [r for r in runs if r["kind"] == "sft_rolling"]
    if rolling:
        lines.extend(
            [
                "## 3. Rolling Window Stability Runs",
                "",
                "| Run ID | Status | Val m11 NLL | Test HL Top-1 [95% CI] | Test NLL | m11+ Gain [CI] | Novel `<5` (Δ Gen) | Reason |",
                "| --- | --- | ---: | --- | ---: | --- | --- | --- |",
            ]
        )
        for r in rolling:
            v = r.get("val") or {}
            t = r.get("test") or {}
            sl = r.get("slices")
            hl_t1 = (
                f"{t['headline_top1']:.2f}% [{t['headline_top1_ci95'][0]:.2f}, {t['headline_top1_ci95'][1]:.2f}]"
                if t.get("headline_top1") is not None and t.get("headline_top1_ci95")
                else "—"
            )
            m11_g = (
                f"{t['moves_11_plus_gain_top1']:+.2f}pp [{t['moves_11_plus_gain_top1_ci95'][0]:.2f}, {t['moves_11_plus_gain_top1_ci95'][1]:.2f}]"
                if t.get("moves_11_plus_gain_top1") is not None and t.get("moves_11_plus_gain_top1_ci95")
                else "—"
            )
            nov_col = _fmt_slice_cell(sl, "familiarity", "novel_lt5", show_gain=True) if sl else "—"
            lines.append(
                f"| `{r['id']}` | `{r['status']}` | {_fmt_num(v.get('m11_nll'), '.4f')} | {hl_t1} | {_fmt_num(t.get('headline_nll'), '.4f')} | {m11_g} | {nov_col} | {r['reason']} |"
            )
        lines.append("")

    other = [r for r in runs if r["kind"] not in ("sft_policy", "sft_rolling")]
    lines.extend(
        [
            "## 4. Historical, Release, Downstream, Rollout, Style & Timing Runs",
            "",
            "| Run ID | Kind | Status | Date | Key Val / Test Headline | Source | Reason |",
            "| --- | --- | --- | :---: | --- | --- | --- |",
        ]
    )
    for r in other:
        t = r.get("test") or {}
        v = r.get("val") or {}
        summary_parts: list[str] = []
        if r["kind"] == "sft_pre_rule":
            if v.get("nll") is not None:
                summary_parts.append(f"val NLL {v['nll']}")
            if v.get("top1") is not None:
                summary_parts.append(f"val top1 {v['top1']}%")
            if t.get("headline_top1") is not None:
                summary_parts.append(f"test hl {t['headline_top1']}% (m11 +{t.get('moves_11_plus_gain_top1')}pp)")
        elif r["kind"] == "temp_fit":
            summary_parts.append(f"val T={v.get('fitted_temperature')} (NLL {_fmt_num(v.get('val_nll_at_fitted_T'), '.4f')} vs {_fmt_num(v.get('val_nll_at_0_35'), '.4f')} @ 0.35)")
        elif r["kind"] == "think_time":
            summary_parts.append(f"val NLL {_fmt_num(v.get('nll'), '.4f')} / test NLL {_fmt_num(t.get('nll'), '.4f')}")
        elif r["kind"] == "quantization":
            summary_parts.append(f"top1 agree {t.get('top1_agreement_pct')}% (<99% gate)")
        elif r["kind"] == "rollout":
            sc = t.get("match_score_pct")
            ci = t.get("match_score_ci95")
            if sc is not None:
                summary_parts.append(f"score {sc:.2f}% {ci}")
            if t.get("timed"):
                tm = t["timed"]
                summary_parts.append(f"resign {tm.get('resignation_pct')}%, flag {tm.get('clone_flag_loss_pct')}%/{tm.get('clone_flag_win_pct')}%")
        elif r["kind"] == "style":
            summary_parts.append(f"close {t.get('median_closeness')}, |c-1|={t.get('median_abs_dist_from_1')} ({t.get('status')})")
        elif r["kind"] == "timing_discriminator":
            pvc = t.get("player_vs_clone")
            if pvc:
                summary_parts.append(f"PvC AUC {pvc.get('test_roc_auc')} (shuf {pvc.get('shuffled_vs_shuffled_roc_auc')})")
            ctx = t.get("clone_turing_context")
            if ctx:
                summary_parts.append(f"PvO pass {ctx.get('clone_pass_rate_pct')}%")
        elif r["kind"] == "resignation":
            summary_parts.append(f"val/test false-resign {v.get('false_resign_won_pct')}%/{t.get('false_resign_won_pct')}%, timed resign {t.get('timed_any_resign_pct')}%")
        elif r["kind"] == "baseline_sweep":
            summary_parts.append(f"val +100: {v.get('best_top1')}%, test +200: {t.get('offset_200_top1')}%")
        elif r["kind"] == "calibration":
            summary_parts.append(f"base T={r['config'].get('default_temperature')}, top_p={r['config'].get('default_top_p')}")
        elif r["kind"] == "sft_release":
            summary_parts.append(f"{r['config'].get('train_rows', 0):,} rows, 3 ep")
        summary_txt = "; ".join(summary_parts) if summary_parts else "—"
        lines.append(
            f"| `{r['id']}` | `{r['kind']}` | `{r['status']}` | {r['date']} | {summary_txt} | `{r['source_artifact']}` | {r['reason']} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_registry(
    *,
    artifacts_dir: Path = Path("artifacts"),
    test_jsonl: Path = Path("data/test.jsonl"),
    out_json: Path = Path("results/runs.json"),
    out_md: Path = Path("results/RUNS.md"),
) -> dict[str, Any]:
    reg = build_registry(artifacts_dir=artifacts_dir, test_jsonl=test_jsonl)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    out_md.write_text(render_runs_markdown(reg), encoding="utf-8")
    return reg


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic results/runs.json and results/RUNS.md registry.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out-json", type=Path, default=Path("results/runs.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/RUNS.md"))
    args = parser.parse_args()
    reg = write_registry(
        artifacts_dir=args.artifacts_dir,
        test_jsonl=args.test_jsonl,
        out_json=args.out_json,
        out_md=args.out_md,
    )
    print(f"Wrote {args.out_json} and {args.out_md} ({reg['run_count']} runs).", flush=True)


if __name__ == "__main__":
    main()
