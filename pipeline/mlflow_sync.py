#!/usr/bin/env python3
"""Optional local MLflow tracking helper and registry backfill/sync utility.

Reads the tracked experiment registry (`results/runs.json`) and any per-epoch
`artifacts/runs/<id>/metrics.jsonl` logs, and syncs them into a local gitignored
SQLite MLflow store (`sqlite:///artifacts/mlflow.db`) for visual inspection.

Also exposes `OptionalMlflowLogger` for live logging during training/benchmarking;
it degrades to a silent no-op when disabled or when `mlflow` is not installed, so
weightless/minimal CI environments never require MLflow.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

from pipeline.common import relativize_path_str

DEFAULT_TRACKING_URI = "sqlite:///artifacts/mlflow.db"
DEFAULT_ARTIFACT_ROOT = Path("artifacts/mlflow_artifacts")

KIND_TO_EXPERIMENT: dict[str, str] = {
    "sft_policy": "chess-policy-sft",
    "sft_release": "chess-policy-sft",
    "sft_rolling": "chess-policy-sft",
    "sft_pre_rule": "chess-policy-sft",
    "temp_fit": "chess-policy-sft",
    "baseline_sweep": "chess-policy-sft",
    "think_time": "chess-timing-and-cadence",
    "timing_discriminator": "chess-timing-and-cadence",
    "calibration": "chess-timing-and-cadence",
    "resignation": "chess-timing-and-cadence",
    "rollout": "chess-rollouts-and-style",
    "style": "chess-rollouts-and-style",
    "quantization": "chess-scaling-and-export",
}

_HOST_PATH_RE = re.compile(r"([A-Za-z]:[/\\]Users[/\\]|/Users/|/home/)[^\s'\"`]+")


def experiment_for_kind(kind: str) -> str:
    return KIND_TO_EXPERIMENT.get(kind, "chess-scaling-and-export")


def sanitize_mlflow_key(raw: str) -> str:
    """Convert an arbitrary metric/param key into a valid MLflow identifier."""
    s = str(raw).strip()
    s = s.replace("<=", "le_").replace(">=", "ge_")
    s = s.replace("<", "lt_").replace(">", "gt_")
    s = s.replace("+", "_plus").replace("%", "_pct")
    s = re.sub(r"[^A-Za-z0-9_.\-/ ]+", "_", s)
    s = re.sub(r"__+", "_", s).strip("._/ ")
    if not s:
        s = "unnamed"
    return s[:240]


def sanitize_param_value(val: Any) -> str | None:
    """Serialize a scalar/short param value safely with zero absolute host paths."""
    if val is None:
        return None
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return str(val)
    if isinstance(val, (dict, list, tuple)):
        txt = json.dumps(val, separators=(",", ":"), sort_keys=True)
    else:
        txt = str(val)
    txt = relativize_path_str(txt) or txt
    if _HOST_PATH_RE.search(txt):
        txt = _HOST_PATH_RE.sub("<redacted_path>", txt)
    if len(txt) > 480:
        txt = txt[:477] + "..."
    return txt


def flatten_numeric_metrics(obj: Any, prefix: str = "") -> dict[str, float]:
    """Recursively extract finite numeric metrics from nested registry dicts/lists."""
    out: dict[str, float] = {}
    if obj is None:
        return out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        v = float(obj)
        if math.isfinite(v) and prefix:
            out[sanitize_mlflow_key(prefix)] = v
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                lo, hi = float(v[0]), float(v[1])
                if math.isfinite(lo) and math.isfinite(hi):
                    out[sanitize_mlflow_key(f"{sub_key}_lo")] = lo
                    out[sanitize_mlflow_key(f"{sub_key}_hi")] = hi
            elif k == "per_move_table" and isinstance(v, list):
                for row in v:
                    if not isinstance(row, dict) or "bucket" not in row:
                        continue
                    bkt = str(row["bucket"])
                    for rk, rv in row.items():
                        if rk == "bucket" or isinstance(rv, bool) or not isinstance(rv, (int, float)):
                            continue
                        fv = float(rv)
                        if math.isfinite(fv):
                            out[sanitize_mlflow_key(f"{prefix}.bucket_{bkt}.{rk}")] = fv
            elif isinstance(v, dict):
                out.update(flatten_numeric_metrics(v, prefix=sub_key))
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if math.isfinite(fv):
                    out[sanitize_mlflow_key(sub_key)] = fv
    return out


def flatten_config_params(config: dict[str, Any] | None) -> dict[str, str]:
    """Flatten a run's `config` dictionary into MLflow params (strings <= 480 chars)."""
    out: dict[str, str] = {}
    if not isinstance(config, dict):
        return out
    for k, v in config.items():
        if k == "eval_data_sha256" and isinstance(v, dict):
            # Log concise 12-char prefixes so params stay compact and searchable
            for dk, dv in v.items():
                if isinstance(dv, str) and dv:
                    out[sanitize_mlflow_key(f"data_sha.{dk}")] = dv[:12]
            continue
        if isinstance(v, dict):
            for sk, sv in v.items():
                sval = sanitize_param_value(sv)
                if sval is not None:
                    out[sanitize_mlflow_key(f"{k}.{sk}")] = sval
        else:
            sval = sanitize_param_value(v)
            if sval is not None:
                out[sanitize_mlflow_key(k)] = sval
    return out


def _extract_epoch_record(rec: dict[str, Any], default_step: int) -> tuple[int, dict[str, float]] | None:
    step = int(rec.get("epoch", default_step))
    metrics: dict[str, float] = {}
    for k in ("wall_sec", "steps_per_sec", "train_loss"):
        v = rec.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            metrics[sanitize_mlflow_key(f"epoch.{k}")] = float(v)
    if isinstance(rec.get("val"), dict):
        metrics.update(flatten_numeric_metrics(rec["val"], prefix="epoch.val"))
    return (step, metrics) if metrics else None


def load_epoch_curves(
    run_id: str,
    runs_dir: Path = Path("artifacts/runs"),
    source_artifact: str | None = None,
) -> list[tuple[int, dict[str, float]]]:
    """Load per-epoch metrics from `artifacts/runs/<run_id>/metrics.jsonl` or eval `train_info.epochs`."""
    p = runs_dir / run_id / "metrics.jsonl"
    if p.exists():
        out: list[tuple[int, dict[str, float]]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                item = _extract_epoch_record(rec, len(out) + 1)
                if item is not None:
                    out.append(item)
        if out:
            return out

    if source_artifact:
        src_p = Path(source_artifact)
        if src_p.exists() and src_p.suffix == ".json":
            try:
                raw = json.loads(src_p.read_text(encoding="utf-8"))
                epochs = (raw.get("train_info") or {}).get("epochs") or []
                out = []
                for idx, rec in enumerate(epochs, 1):
                    if isinstance(rec, dict):
                        item = _extract_epoch_record(rec, idx)
                        if item is not None:
                            out.append(item)
                if out:
                    return out
            except Exception:
                pass
    return []


class OptionalMlflowLogger:
    """Graceful optional MLflow logger for training/evaluation scripts."""

    def __init__(
        self,
        *,
        enabled: bool,
        experiment: str,
        run_name: str,
        tracking_uri: str = DEFAULT_TRACKING_URI,
        tags: dict[str, str] | None = None,
    ):
        self.enabled = False
        self._mlflow: Any = None
        self._active_run: Any = None
        self._experiment = experiment
        self._run_name = run_name
        self._tracking_uri = tracking_uri
        self._tags = tags or {}
        if not enabled:
            return
        try:
            import mlflow  # type: ignore

            self._mlflow = mlflow
            self.enabled = True
        except ImportError:
            print("[mlflow] mlflow package not installed; skipping live MLflow logging.", flush=True)

    def __enter__(self) -> "OptionalMlflowLogger":
        if not self.enabled or self._mlflow is None:
            return self
        _ensure_sqlite_parent(self._tracking_uri)
        self._mlflow.set_tracking_uri(self._tracking_uri)
        self._mlflow.set_experiment(self._experiment)
        self._active_run = self._mlflow.start_run(run_name=self._run_name)
        if self._tags:
            clean_tags = {
                sanitize_mlflow_key(k): sanitize_param_value(v) or ""
                for k, v in self._tags.items()
            }
            self._mlflow.set_tags(clean_tags)
        return self

    def log_params(self, params: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        flat = flatten_config_params(params)
        if flat:
            self._mlflow.log_params(flat)

    def log_metrics(self, metrics: dict[str, Any], *, step: int | None = None, prefix: str = "") -> None:
        if not self.enabled or self._mlflow is None:
            return
        flat = flatten_numeric_metrics(metrics, prefix=prefix)
        if flat:
            self._mlflow.log_metrics(flat, step=step)

    def set_tags(self, tags: dict[str, Any]) -> None:
        if not self.enabled or self._mlflow is None:
            return
        clean = {sanitize_mlflow_key(k): sanitize_param_value(v) or "" for k, v in tags.items()}
        if clean:
            self._mlflow.set_tags(clean)

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled and self._mlflow is not None and self._active_run is not None:
            status = "FAILED" if exc_type is not None else "FINISHED"
            self._mlflow.end_run(status=status)
            self._active_run = None


def _ensure_sqlite_parent(tracking_uri: str) -> Path | None:
    if tracking_uri.startswith("sqlite:///"):
        db_rel = tracking_uri[len("sqlite:///") :]
        db_path = Path(db_rel)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return db_path
    return None


def sync_registry_to_mlflow(
    runs_json: Path = Path("results/runs.json"),
    *,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    runs_dir: Path = Path("artifacts/runs"),
    rebuild: bool = False,
) -> dict[str, int]:
    """Backfill/sync all runs from `results/runs.json` into MLflow."""
    import mlflow  # type: ignore
    from mlflow.entities import Metric, Param, RunTag  # type: ignore
    from mlflow.tracking import MlflowClient  # type: ignore

    db_path = _ensure_sqlite_parent(tracking_uri)
    if rebuild and db_path is not None and db_path.exists():
        db_path.unlink()
        for suffix in ("-wal", "-shm", "-journal"):
            side = Path(str(db_path) + suffix)
            if side.exists():
                side.unlink()

    DEFAULT_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    payload = json.loads(runs_json.read_text(encoding="utf-8"))
    runs: list[dict[str, Any]] = payload.get("runs", [])

    # Cache experiments and existing registry_run_id -> mlflow run_id
    exp_ids: dict[str, str] = {}
    existing_by_reg_id: dict[str, str] = {}
    for exp_name in sorted(set(KIND_TO_EXPERIMENT.values())):
        exp = client.get_experiment_by_name(exp_name)
        if exp is None:
            exp_id = client.create_experiment(exp_name)
        else:
            exp_id = exp.experiment_id
        exp_ids[exp_name] = exp_id
        for r in client.search_runs([exp_id], max_results=5000):
            rid = r.data.tags.get("registry_run_id")
            if rid:
                existing_by_reg_id[rid] = r.info.run_id

    created = 0
    updated = 0
    epoch_curves_logged = 0

    for run in runs:
        reg_id = str(run["id"])
        kind = str(run.get("kind", "other"))
        exp_name = experiment_for_kind(kind)
        exp_id = exp_ids.get(exp_name)
        if exp_id is None:
            exp_id = client.create_experiment(exp_name)
            exp_ids[exp_name] = exp_id

        tags_dict = {
            "registry_run_id": reg_id,
            "status": str(run.get("status", "")),
            "kind": kind,
            "date": str(run.get("date", "")),
            "reason": sanitize_param_value(run.get("reason", "")) or "",
            "source_artifact": sanitize_param_value(run.get("source_artifact", "")) or "",
        }
        params_dict = flatten_config_params(run.get("config"))
        metrics_dict: dict[str, float] = {}
        metrics_dict.update(flatten_numeric_metrics(run.get("val"), prefix="val"))
        metrics_dict.update(flatten_numeric_metrics(run.get("test"), prefix="test"))
        metrics_dict.update(flatten_numeric_metrics(run.get("slices"), prefix="slice"))

        # Promote convenience top-level comparison metrics across arms
        if "test.headline_top1" in metrics_dict:
            metrics_dict["headline_top1"] = metrics_dict["test.headline_top1"]
        if "test.headline_nll" in metrics_dict:
            metrics_dict["headline_nll"] = metrics_dict["test.headline_nll"]
        if "val.m11_nll" in metrics_dict:
            metrics_dict["val_m11_nll"] = metrics_dict["val.m11_nll"]
        if "test.pvc_test_roc_auc" in metrics_dict:
            metrics_dict["pvc_roc_auc"] = metrics_dict["test.pvc_test_roc_auc"]

        curves = load_epoch_curves(reg_id, runs_dir=runs_dir, source_artifact=run.get("source_artifact"))

        is_new = False
        if reg_id in existing_by_reg_id and not rebuild:
            ml_run_id = existing_by_reg_id[reg_id]
            updated += 1
        else:
            ml_run = client.create_run(
                experiment_id=exp_id,
                run_name=reg_id,
                tags={"mlflow.runName": reg_id, **tags_dict},
            )
            ml_run_id = ml_run.info.run_id
            existing_by_reg_id[reg_id] = ml_run_id
            created += 1
            is_new = True

        # Batch-write params, tags, and metrics (MLflow batch limit = 100 params / 1000 metrics)
        param_objs = [Param(k, v) for k, v in params_dict.items()]
        tag_objs = [RunTag(k, v) for k, v in tags_dict.items()]
        # Only log params on newly created runs (MLflow params are immutable once set)
        if is_new:
            for i in range(0, len(param_objs), 100):
                client.log_batch(ml_run_id, params=param_objs[i : i + 100])
        for i in range(0, len(tag_objs), 100):
            client.log_batch(ml_run_id, tags=tag_objs[i : i + 100])

        metric_objs = [Metric(k, v, timestamp=0, step=0) for k, v in metrics_dict.items()]
        for step, ep_metrics in curves:
            for k, v in ep_metrics.items():
                metric_objs.append(Metric(k, v, timestamp=step * 1000, step=step))
        if curves:
            epoch_curves_logged += 1

        for i in range(0, len(metric_objs), 1000):
            client.log_batch(ml_run_id, metrics=metric_objs[i : i + 1000])

        term_status = "FINISHED" if run.get("status") != "failed" else "FAILED"
        client.set_terminated(ml_run_id, status=term_status)

    return {
        "total_registry_runs": len(runs),
        "created": created,
        "updated": updated,
        "epoch_curves_logged": epoch_curves_logged,
        "experiments": len(exp_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync results/runs.json and epoch curves into local MLflow SQLite store.")
    parser.add_argument("--runs-json", type=Path, default=Path("results/runs.json"))
    parser.add_argument("--runs-dir", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--tracking-uri", type=str, default=DEFAULT_TRACKING_URI)
    parser.add_argument("--rebuild", action="store_true", help="Recreate the local SQLite store from scratch.")
    args = parser.parse_args()

    stats = sync_registry_to_mlflow(
        args.runs_json,
        tracking_uri=args.tracking_uri,
        runs_dir=args.runs_dir,
        rebuild=args.rebuild,
    )
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
