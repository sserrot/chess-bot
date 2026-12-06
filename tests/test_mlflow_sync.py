from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pipeline.mlflow_sync import (
    OptionalMlflowLogger,
    experiment_for_kind,
    flatten_config_params,
    flatten_numeric_metrics,
    load_epoch_curves,
    sanitize_mlflow_key,
    sanitize_param_value,
    sync_registry_to_mlflow,
)


def test_sanitize_mlflow_key_and_params_strip_host_paths():
    assert sanitize_mlflow_key("slice.novelty.<5.top1%") == "slice.novelty.lt_5.top1_pct"
    assert sanitize_mlflow_key("bucket_41+") == "bucket_41_plus"
    assert sanitize_param_value(r"C:\Users\Alice\proj\ckpt.pt") == "<redacted_path>"
    assert sanitize_param_value("/home/bob/data.jsonl") == "<redacted_path>"
    assert sanitize_param_value(True) == "true"


def test_flatten_numeric_metrics_handles_ci_and_move_buckets():
    raw = {
        "headline_top1": 63.28,
        "headline_top1_ci95": [62.57, 63.97],
        "flag": True,
        "per_move_table": [
            {"bucket": "1-5", "arm_top1": 95.2, "delta_nll": -0.9854},
            {"bucket": "41+", "arm_top1": 61.67, "delta_nll": -0.025},
        ],
    }
    flat = flatten_numeric_metrics(raw, prefix="test")
    assert flat["test.headline_top1"] == 63.28
    assert flat["test.headline_top1_ci95_lo"] == 62.57
    assert flat["test.headline_top1_ci95_hi"] == 63.97
    assert "test.flag" not in flat
    assert flat["test.bucket_1-5.arm_top1"] == 95.2
    assert flat["test.bucket_41_plus.arm_top1"] == 61.67


def test_flatten_config_params_shortens_sha256():
    cfg = {
        "lr": 1e-4,
        "eval_data_sha256": {"test_jsonl": "16e3ee2b11833105dcbb05919a6bc7410094"},
        "nested": {"alpha": 0.1},
    }
    params = flatten_config_params(cfg)
    assert params["data_sha.test_jsonl"] == "16e3ee2b1183"
    assert params["nested.alpha"] == "0.1"


def test_optional_logger_noop_when_disabled():
    with OptionalMlflowLogger(enabled=False, experiment="test", run_name="r1") as logger:
        logger.log_params({"a": 1})
        logger.log_metrics({"val": 0.5}, step=1)
        logger.set_tags({"k": "v"})
    assert not logger.enabled


def test_experiment_mapping_and_epoch_curve_loader(tmp_path: Path):
    assert experiment_for_kind("sft_policy") == "chess-policy-sft"
    assert experiment_for_kind("think_time") == "chess-timing-and-cadence"
    assert experiment_for_kind("rollout") == "chess-rollouts-and-style"
    assert experiment_for_kind("quantization") == "chess-scaling-and-export"

    run_dir = tmp_path / "arm_x"
    run_dir.mkdir()
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"epoch": 1, "wall_sec": 70.2, "val": {"nll": 1.04, "m11_nll": 1.20}}) + "\n"
        + json.dumps({"epoch": 2, "wall_sec": 69.8, "val": {"nll": 1.03, "m11_nll": 1.19}}) + "\n",
        encoding="utf-8",
    )
    curves = load_epoch_curves("arm_x", runs_dir=tmp_path)
    assert len(curves) == 2
    assert curves[0][0] == 1
    assert curves[1][1]["epoch.val.m11_nll"] == 1.19


@pytest.mark.skipif(importlib.util.find_spec("mlflow") is None, reason="mlflow is optional")
def test_sync_registry_to_mlflow_roundtrip(tmp_path: Path):
    runs_json = tmp_path / "runs.json"
    runs_json.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_count": 2,
                "runs": [
                    {
                        "id": "demo_sft",
                        "date": "2026-12-05",
                        "kind": "sft_policy",
                        "status": "chosen",
                        "reason": "Demo run",
                        "source_artifact": "artifacts/eval_demo.json",
                        "config": {"kl_weight": 0.1, "epochs": 3},
                        "val": {"m11_nll": 1.195, "top1": 65.8},
                        "test": {"headline_top1": 63.28, "headline_nll": 1.1013},
                    },
                    {
                        "id": "demo_timing",
                        "date": "2026-12-05",
                        "kind": "timing_discriminator",
                        "status": "kept",
                        "reason": "Demo timing",
                        "source_artifact": "artifacts/timing_demo.json",
                        "config": {"epochs": 20},
                        "val": {"pvc_val_auc": 0.94},
                        "test": {"pvc_test_roc_auc": 0.9523},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    db_path = tmp_path / "test_mlflow.db"
    uri = f"sqlite:///{db_path.as_posix()}"
    stats1 = sync_registry_to_mlflow(runs_json, tracking_uri=uri, runs_dir=tmp_path / "runs", rebuild=True)
    assert stats1["created"] == 2
    assert stats1["total_registry_runs"] == 2

    # Second sync without rebuild should update cleanly without duplicating runs
    stats2 = sync_registry_to_mlflow(runs_json, tracking_uri=uri, runs_dir=tmp_path / "runs", rebuild=False)
    assert stats2["created"] == 0
    assert stats2["updated"] == 2
