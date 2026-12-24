#!/usr/bin/env python3
"""Export browser ONNX bundle + 25-position parity fixtures for TypeScript verification."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import chess
import chess.pgn
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from maia3.dataset import get_historical_tokens, get_legal_moves_mask
from maia3.utils import mirror_move

from pipeline.common import DEFAULT_ELO_OFFSET, get_git_info, to_maia_elo
from pipeline.export_helpers import PIECE_VALUES, Maia3ExportEngine, TimingAssets
from pipeline.features import FEATURE_NAMES, build_think_features, policy_signals_from_masked_logits

CF_PAGES_LIMIT_BYTES = 25 * 1024 * 1024  # 25 MiB


def load_training_provenance(run_config_path: Path) -> dict[str, float | int | str | None]:
    """Read the manifest's training fields from the run_config.json written by 03_finetune_maia3.py."""
    if not run_config_path.is_file():
        raise FileNotFoundError(
            f"Training config not found: {run_config_path}. "
            "Pass --run-config <training out-dir>/run_config.json for the checkpoint being exported."
        )
    cfg = json.loads(run_config_path.read_text(encoding="utf-8"))
    missing = [k for k in ("kl_weight", "wdl_kl_weight", "white_move2") if k not in cfg]
    if missing:
        raise ValueError(f"{run_config_path} is missing {', '.join(missing)}")
    # Training records a disabled KL term as null.
    return {
        "klWeight": float(cfg["kl_weight"] or 0.0),
        "wdlKlWeight": float(cfg["wdl_kl_weight"] or 0.0),
        "whiteMove2": cfg["white_move2"],
        # Runs trained before this field was recorded have no count.
        "trainedGames": cfg.get("trained_games"),
    }


class ExportRMSNorm(nn.Module):
    """ONNX-friendly RMSNorm matching torch.nn.RMSNorm(eps=None)."""

    def __init__(self, orig: nn.RMSNorm):
        super().__init__()
        self.eps = float(orig.eps) if orig.eps is not None else float(torch.finfo(torch.float32).eps)
        if orig.weight is not None:
            self.weight = nn.Parameter(orig.weight.detach().clone())
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = x * rms
        return y * self.weight if self.weight is not None else y


def _replace_rms_norm(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, ExportRMSNorm(child))
        else:
            _replace_rms_norm(child)
    return module


class Maia3OnnxWrapper(nn.Module):
    """Thin wrapper returning (logits_move, logits_value) for browser inference."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(
        self,
        tokens: torch.Tensor,
        self_elos: torch.Tensor,
        oppo_elos: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits_move, logits_value, _ = self.model(tokens, self_elos, oppo_elos)
        return logits_move, logits_value


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_onnx_fp32(eng: Maia3ExportEngine, tmp_path: Path, opset: int = 18) -> tuple[bytes, str]:
    export_model = _replace_rms_norm(copy.deepcopy(eng.model)).eval()
    wrapper = Maia3OnnxWrapper(export_model).eval()

    _, hist, _ = eng.replay_board(["e2e4"])
    dummy_tokens = get_historical_tokens(hist, eng.cfg, 0.0, 0.0, 0.0, 0.0).unsqueeze(0).to(torch.float32)
    dummy_se = torch.tensor([to_maia_elo(1650, eng.elo_offset)], dtype=torch.int64)
    dummy_oe = torch.tensor([to_maia_elo(1650, eng.elo_offset)], dtype=torch.int64)

    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            (dummy_tokens, dummy_se, dummy_oe),
            str(tmp_path),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["tokens", "self_elos", "oppo_elos"],
            output_names=["logits_move", "logits_value"],
            dynamic_axes={
                "tokens": {0: "batch"},
                "self_elos": {0: "batch"},
                "oppo_elos": {0: "batch"},
                "logits_move": {0: "batch"},
                "logits_value": {0: "batch"},
            },
            dynamo=False,
        )

    model_fp32 = onnx.load(str(tmp_path), load_external_data=True)
    onnx.checker.check_model(model_fp32)
    onnx.save(model_fp32, str(tmp_path), save_as_external_data=False)

    # Validate loadability in ORT CPU
    ort.InferenceSession(str(tmp_path), providers=["CPUExecutionProvider"])

    raw = tmp_path.read_bytes()
    assert len(raw) < CF_PAGES_LIMIT_BYTES, f"Model exceeds 25 MiB limit: {len(raw)} bytes"
    return raw, _sha256_bytes(raw)


def build_think_time_payload(tctrl: TimingAssets) -> dict:
    assert tctrl.mean is not None and tctrl.std is not None
    feat_names = list(tctrl.feature_names or FEATURE_NAMES[: len(tctrl.mean)])
    if tctrl.arch == "gru":
        assert tctrl.gru is not None
        g = tctrl.gru
        return {
            "version": 3,
            "arch": "gru",
            "hidden_dim": int(g.hidden_dim),
            "num_components": int(tctrl.num_components),
            "feature_names": feat_names,
            "mean": tctrl.mean.tolist(),
            "std": tctrl.std.tolist(),
            "log_eps": float(tctrl.log_eps),
            "log_sigma_min": -2.5,
            "log_sigma_max": 1.5,
            "sigma_clip": float(tctrl.sigma_clip),
            "allow_move1_premove": bool(tctrl.allow_move1_premove),
            "in_linear": {
                "weight": g.in_linear.weight.detach().cpu().numpy().tolist(),
                "bias": g.in_linear.bias.detach().cpu().numpy().tolist(),
            },
            "in_norm": {
                "weight": g.in_norm.weight.detach().cpu().numpy().tolist(),
                "bias": g.in_norm.bias.detach().cpu().numpy().tolist(),
                "eps": float(g.in_norm.eps),
            },
            "gru": {
                "weight_ih": g.gru.weight_ih_l0.detach().cpu().numpy().tolist(),
                "bias_ih": g.gru.bias_ih_l0.detach().cpu().numpy().tolist(),
                "weight_hh": g.gru.weight_hh_l0.detach().cpu().numpy().tolist(),
                "bias_hh": g.gru.bias_hh_l0.detach().cpu().numpy().tolist(),
            },
            "head_linear1": {
                "weight": g.head_linear1.weight.detach().cpu().numpy().tolist(),
                "bias": g.head_linear1.bias.detach().cpu().numpy().tolist(),
            },
            "head_norm1": {
                "weight": g.head_norm1.weight.detach().cpu().numpy().tolist(),
                "bias": g.head_norm1.bias.detach().cpu().numpy().tolist(),
                "eps": float(g.head_norm1.eps),
            },
            "head_linear2": {
                "weight": g.head_linear2.weight.detach().cpu().numpy().tolist(),
                "bias": g.head_linear2.bias.detach().cpu().numpy().tolist(),
            },
        }

    assert tctrl.mlp is not None
    layers = []
    for mod in tctrl.mlp.net:
        if isinstance(mod, nn.Linear):
            layers.append(
                {
                    "type": "linear",
                    "weight": mod.weight.detach().cpu().numpy().tolist(),
                    "bias": mod.bias.detach().cpu().numpy().tolist(),
                }
            )
        elif isinstance(mod, nn.LayerNorm):
            layers.append(
                {
                    "type": "layernorm",
                    "weight": mod.weight.detach().cpu().numpy().tolist(),
                    "bias": mod.bias.detach().cpu().numpy().tolist(),
                    "eps": float(mod.eps),
                }
            )
        elif isinstance(mod, nn.SiLU):
            layers.append({"type": "silu"})
        elif isinstance(mod, nn.Dropout):
            continue
        else:
            raise ValueError(f"Unsupported ThinkTimeMLP layer: {type(mod)}")

    return {
        "version": 2 if tctrl.num_components > 1 else 1,
        "arch": "mlp",
        "num_components": int(tctrl.num_components),
        "feature_names": feat_names,
        "mean": tctrl.mean.tolist(),
        "std": tctrl.std.tolist(),
        "log_eps": float(tctrl.log_eps),
        "log_sigma_min": -2.5,
        "log_sigma_max": 1.5,
        "sigma_clip": float(tctrl.sigma_clip),
        "allow_move1_premove": bool(tctrl.allow_move1_premove),
        "layers": layers,
    }


def build_elo_history(df: pd.DataFrame, min_games: int = 15) -> list[dict]:
    """Compute anonymized monthly median Elo history from games.parquet."""
    if df.empty or "self_elo" not in df.columns:
        return []

    if "end_ts_utc" in df.columns:
        ts = df["end_ts_utc"]
        if pd.api.types.is_numeric_dtype(ts):
            dt = pd.to_datetime(ts, unit="s", utc=True, errors="coerce")
        else:
            dt = pd.to_datetime(ts, utc=True, errors="coerce")
    elif "local_date" in df.columns:
        dt = pd.to_datetime(df["local_date"], utc=True, errors="coerce")
    else:
        return []

    sub = pd.DataFrame({"ym": dt.dt.strftime("%Y-%m"), "elo": pd.to_numeric(df["self_elo"], errors="coerce")})
    sub = sub.dropna(subset=["ym", "elo"])
    if sub.empty:
        return []

    grouped = (
        sub.groupby("ym", sort=True)
        .agg(games=("elo", "size"), med_elo=("elo", "median"))
        .reset_index()
    )
    grouped = grouped[grouped["games"] >= int(min_games)]
    return [
        {
            "ym": str(row["ym"]),
            "elo": int(round(float(row["med_elo"]))),
            "games": int(row["games"]),
        }
        for _, row in grouped.iterrows()
    ]


def build_sanitized_profile(profile_path: Path, games_parquet: Path) -> dict:
    raw = json.loads(profile_path.read_text(encoding="utf-8"))
    player_name = str(raw.get("player", "")).strip()

    # Round 9 Step 7: train-fitted resignation rule (0.0% false-resign on won val/test games)
    resignation = dict(
        raw.get(
            "resignation",
            {
                "min_material_deficit": 3,
                "min_ply": 20,
                "wdl_win_prob_threshold": 0.08,
                "consecutive_moves": 2,
                "min_opponent_clock_ms": 15000,
            },
        )
    )
    elo_history: list[dict] = []
    if games_parquet.exists():
        df = pd.read_parquet(games_parquet)
        res = df[(df["outcome"] == "loss") & (df["termination"] == "resignation")]
        if len(res) > 0:
            resignation["sample_count"] = int(len(res))
        elo_history = build_elo_history(df, min_games=15)

    sanitized = {
        "profile_name": "Personal Maia-3 Blitz",
        "default_elo": int(raw["default_elo"]),
        "elo_offset": int(raw.get("elo_offset", DEFAULT_ELO_OFFSET)),
        "default_temperature": float(raw.get("default_temperature", 1.03)),
        "default_top_p": float(raw.get("default_top_p", 0.95)),
        "premove_rate_pct": float(raw.get("premove_rate_pct", 7.0)),
        "timing_stats": raw.get("timing_stats", {}),
        "time_control": {
            "label": "3+0",
            "time_control": "180",
            "base_sec": 180,
            "inc_sec": 0,
        },
        "clock_buckets": raw.get("clock_buckets", []),
        "resignation": resignation,
        "elo_history": elo_history,
    }

    serialized = json.dumps(sanitized)
    if player_name and len(player_name) >= 3:
        assert player_name.lower() not in serialized.lower(), "Username leaked into sanitized profile!"
    return sanitized


def _parse_pgn_dt_str(headers: chess.pgn.Headers) -> str:
    d = headers.get("UTCDate") or headers.get("Date") or "2020.01.01"
    t = headers.get("UTCTime") or headers.get("StartTime") or "00:00:00"
    try:
        dt = datetime.strptime(f"{d} {t}", "%Y.%m.%d %H:%M:%S").replace(tzinfo=timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        return "2020-01-01T00:00:00Z"


def _bucket_name(clk_sec: float) -> str:
    if clk_sec > 60.0:
        return ">60s"
    if clk_sec > 30.0:
        return "30-60s"
    if clk_sec > 15.0:
        return "15-30s"
    if clk_sec > 5.0:
        return "5-15s"
    return "<5s"


def _collect_val_candidates(val_jsonl: Path, pgn_path: Path, eda_path: Path) -> list[tuple[dict, list[str], set[str]]]:
    """Read val.jsonl and attach exact startpos UCI move sequences from raw_blitz.pgn."""
    eda = json.loads(eda_path.read_text(encoding="utf-8"))
    min_val_date = eda["min_val_date"]

    # Group val rows by (date, ply) for fast lookup while streaming PGN games >= min_val_date
    wanted_by_date: dict[str, list[dict]] = defaultdict(list)
    cur_gid: int | None = None
    own_hist: list[float] = []
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            gid = int(r["game_idx"])
            if gid != cur_gid:
                cur_gid = gid
                own_hist = []
            r["_self_think_history"] = list(own_hist)
            if bool(r.get("is_clock_valid")) and r.get("think_time_sec") is not None:
                own_hist.append(float(r["think_time_sec"]))
            wanted_by_date[r["date"]].append(r)

    needed_dates = set(wanted_by_date.keys())
    game_moves_by_key: dict[tuple[str, str], list[str]] = {}

    with pgn_path.open("r", encoding="utf-8", errors="replace") as f:
        while True:
            g = chess.pgn.read_game(f)
            if g is None:
                break
            dt_str = _parse_pgn_dt_str(g.headers)
            if dt_str < min_val_date or dt_str not in needed_dates:
                continue
            target_plies = {r["ply"]: r["fen"] for r in wanted_by_date[dt_str]}
            board = g.board()
            uci_seq: list[str] = []
            node = g
            ply = 0
            while node.variations:
                if ply in target_plies and board.fen() == target_plies[ply]:
                    game_moves_by_key[(dt_str, board.fen())] = list(uci_seq)
                next_node = node.variation(0)
                uci_seq.append(next_node.move.uci())
                board.push(next_node.move)
                node = next_node
                ply += 1

    candidates: list[tuple[dict, list[str], set[str]]] = []
    for dt_str, rows in wanted_by_date.items():
        for r in rows:
            moves = game_moves_by_key.get((dt_str, r["fen"]))
            if moves is None:
                continue
            b = chess.Board(r["fen"])
            mv = chess.Move.from_uci(r["move_uci"])
            tags: set[str] = {
                f"color:{r['color']}",
                f"bucket:{_bucket_name(float(r['self_clk_sec']))}",
            }
            if r["ply"] == 0:
                tags.add("ply:0")
            elif 1 <= r["ply"] <= 7:
                tags.add("ply:1-7")
            else:
                tags.add("ply:8+")
            if b.is_castling(mv) or any(b.is_castling(lm) for lm in b.legal_moves):
                tags.add("castling")
            if b.has_legal_en_passant():
                tags.add("en_passant")
            if r["is_promotion"] or any(lm.promotion is not None for lm in b.legal_moves):
                tags.add("promotion")
            if r["is_recapture"]:
                tags.add("recapture")
            if r["in_check"]:
                tags.add("in_check")
            candidates.append((r, moves, tags))

    return candidates


def select_25_fixtures(candidates: list[tuple[dict, list[str], set[str]]]) -> list[tuple[dict, list[str], list[str]]]:
    required_tags = [
        "ply:0",
        "ply:1-7",
        "ply:8+",
        "color:white",
        "color:black",
        "castling",
        "en_passant",
        "promotion",
        "recapture",
        "in_check",
        "bucket:>60s",
        "bucket:30-60s",
        "bucket:15-30s",
        "bucket:5-15s",
        "bucket:<5s",
    ]
    chosen: list[tuple[dict, list[str], list[str]]] = []
    used_keys: set[tuple[int, int]] = set()

    # First pass: cover every required tag cleanly (and prefer multiple plies 1-7 & black/white variety)
    for tag in required_tags:
        for r, moves, tags in candidates:
            key = (int(r["game_idx"]), int(r["ply"]))
            if tag in tags and key not in used_keys:
                used_keys.add(key)
                chosen.append((r, moves, sorted(tags)))
                break

    # Ensure extra plies 1-7 (front-padding lengths 2, 3, 5, 7) and ply 8+ variety
    for target_ply in [1, 2, 3, 4, 5, 6, 7, 12, 25, 60]:
        if len(chosen) >= 25:
            break
        for r, moves, tags in candidates:
            key = (int(r["game_idx"]), int(r["ply"]))
            if r["ply"] == target_ply and key not in used_keys:
                used_keys.add(key)
                chosen.append((r, moves, sorted(tags)))
                break

    # Fill up to 25 if needed
    for r, moves, tags in candidates:
        if len(chosen) >= 25:
            break
        key = (int(r["game_idx"]), int(r["ply"]))
        if key not in used_keys:
            used_keys.add(key)
            chosen.append((r, moves, sorted(tags)))

    assert len(chosen) == 25, f"Expected 25 fixtures, got {len(chosen)}"
    return chosen


def quantize_onnx_int8(fp32_path: Path, int8_path: Path) -> tuple[bytes, str]:
    """Export dynamic weight-only INT8 ONNX model via onnxruntime.quantization."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    raw = int8_path.read_bytes()
    assert len(raw) < CF_PAGES_LIMIT_BYTES, f"INT8 model exceeds 25 MiB limit: {len(raw)} bytes"
    return raw, _sha256_bytes(raw)


def compare_fp32_vs_int8_on_test(
    fp32_path: Path,
    int8_path: Path,
    test_npz: Path,
    test_jsonl: Path,
    *,
    batch_size: int = 128,
    elo_offset: int = DEFAULT_ELO_OFFSET,
) -> dict:
    """Compare FP32 vs INT8 ONNX across all encoded test positions (Round 6 Addendum C)."""
    ft_mod = importlib.import_module("pipeline.03_finetune_maia3")
    es_mod = importlib.import_module("pipeline.eval_suite")
    test_ds = ft_mod.PackedMaia3Dataset.load(test_npz)
    test_rows = ft_mod.load_jsonl(test_jsonl)
    test_meta = es_mod.annotate_test_rows(test_rows)
    in_headline = np.array([m["in_headline"] for m in test_meta], dtype=bool)
    assert len(in_headline) == len(test_ds), f"test_jsonl ({len(in_headline)}) != test_npz ({len(test_ds)})"

    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])

    unpack_dims = (test_ds.token_dim, test_ds.bit_dim, test_ds.mask_dim)
    loader = ft_mod.PackedBatchLoader(test_ds, batch_size=batch_size, shuffle=False)
    n = len(test_ds)

    agree_all = 0
    agree_hl = 0
    fp32_hit_all = 0
    int8_hit_all = 0
    fp32_hit_hl = 0
    int8_hit_hl = 0
    hl_count = 0
    prob_diff_sum = 0.0
    offset = 0

    for b_idx, (tok_in, mask_in, mv_idxs, raw_se, raw_oe, _) in enumerate(loader):
        bs = len(mv_idxs)
        tokens_t, masks_t = ft_mod.unpack_batch_tensors(tok_in, mask_in, *unpack_dims)
        tok = tokens_t.numpy().astype(np.float32)
        mask = masks_t.numpy().astype(bool)
        se = np.clip(raw_se.numpy() + int(elo_offset), 0, 3000).astype(np.int64)
        oe = np.clip(raw_oe.numpy() + int(elo_offset), 0, 3000).astype(np.int64)
        tgt = mv_idxs.numpy().astype(np.int64)
        hl = in_headline[offset : offset + bs]
        offset += bs

        feeds = {"tokens": tok, "self_elos": se, "oppo_elos": oe}
        lm_f = sess_fp32.run(["logits_move"], feeds)[0]
        lm_q = sess_int8.run(["logits_move"], feeds)[0]

        lm_f_m = np.where(mask, lm_f, -1e30).astype(np.float64)
        lm_q_m = np.where(mask, lm_q, -1e30).astype(np.float64)

        f_top = np.argmax(lm_f_m, axis=1)
        q_top = np.argmax(lm_q_m, axis=1)

        f_shift = lm_f_m - np.max(lm_f_m, axis=1, keepdims=True)
        f_exp = np.where(mask, np.exp(f_shift), 0.0)
        f_probs = f_exp / np.sum(f_exp, axis=1, keepdims=True)

        q_shift = lm_q_m - np.max(lm_q_m, axis=1, keepdims=True)
        q_exp = np.where(mask, np.exp(q_shift), 0.0)
        q_probs = q_exp / np.sum(q_exp, axis=1, keepdims=True)

        rows = np.arange(bs)
        prob_diff_sum += float(np.abs(f_probs[rows, f_top] - q_probs[rows, f_top]).sum())

        ag = f_top == q_top
        fh = f_top == tgt
        qh = q_top == tgt

        agree_all += int(ag.sum())
        fp32_hit_all += int(fh.sum())
        int8_hit_all += int(qh.sum())

        agree_hl += int((ag & hl).sum())
        fp32_hit_hl += int((fh & hl).sum())
        int8_hit_hl += int((qh & hl).sum())
        hl_count += int(hl.sum())

        if b_idx % 40 == 0 or offset == n:
            print(f"  [INT8 eval] {offset:,}/{n:,} test positions scored", flush=True)

    agree_pct = 100.0 * agree_all / max(1, n)
    hl_agree_pct = 100.0 * agree_hl / max(1, hl_count)
    mean_prob_diff = prob_diff_sum / max(1, n)
    fp32_all_pct = 100.0 * fp32_hit_all / max(1, n)
    int8_all_pct = 100.0 * int8_hit_all / max(1, n)
    all_drop_pp = fp32_all_pct - int8_all_pct
    fp32_hl_pct = 100.0 * fp32_hit_hl / max(1, hl_count)
    int8_hl_pct = 100.0 * int8_hit_hl / max(1, hl_count)
    hl_drop_pp = fp32_hl_pct - int8_hl_pct

    ship_int8 = bool(agree_pct >= 99.0 and all_drop_pp < 0.2 and hl_drop_pp < 0.2)
    return {
        "n_all": n,
        "n_headline": hl_count,
        "fp32_bytes": int(fp32_path.stat().st_size),
        "int8_bytes": int(int8_path.stat().st_size),
        "top1_agreement_pct": round(agree_pct, 3),
        "headline_top1_agreement_pct": round(hl_agree_pct, 3),
        "mean_abs_top_prob_diff": round(mean_prob_diff, 6),
        "fp32_all_top1_pct": round(fp32_all_pct, 3),
        "int8_all_top1_pct": round(int8_all_pct, 3),
        "all_top1_drop_pp": round(all_drop_pp, 3),
        "fp32_headline_top1_pct": round(fp32_hl_pct, 3),
        "int8_headline_top1_pct": round(int8_hl_pct, 3),
        "headline_top1_drop_pp": round(hl_drop_pp, 3),
        "gate_top1_agreement_ge_99": bool(agree_pct >= 99.0),
        "gate_drop_lt_0_2pp": bool(all_drop_pp < 0.2 and hl_drop_pp < 0.2),
        "ship_int8": ship_int8,
    }


def generate_parity_fixtures(
    eng: Maia3ExportEngine,
    tctrl: TimingAssets,
    onnx_path: Path,
    val_jsonl: Path,
    pgn_path: Path,
    eda_path: Path,
    out_path: Path,
    *,
    precision: str = "fp32",
    default_temperature: float = 1.03,
    default_top_p: float = 0.95,
) -> None:
    candidates = _collect_val_candidates(val_jsonl, pgn_path, eda_path)
    chosen = select_25_fixtures(candidates)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    fixtures = []
    worst_onnx_diff = 0.0
    for i, (r, moves, tags) in enumerate(chosen):
        board, hist, last_to_sq = eng.replay_board(moves)
        assert board.fen() == r["fen"], f"Replay FEN mismatch at fixture {i}"

        bot_clock_ms = int(round(float(r["self_clk_sec"]) * 1000.0))
        player_clock_ms = int(round(float(r["oppo_clk_sec"]) * 1000.0))
        base_sec = float(r["base_sec"])
        inc_sec = float(r["inc_sec"])
        bot_prev_think_ms = int(round(float(r["self_prev_think_sec"]) * 1000.0))
        player_prev_think_ms = int(round(float(r["oppo_prev_think_sec"]) * 1000.0))
        self_think_history = [float(v) for v in r.get("_self_think_history", [])]
        self_elo = int(r["self_elo"])
        oppo_elo = int(r["oppo_elo"])
        temperature = float(default_temperature)
        top_p = float(default_top_p)

        eff_elo, eff_temp = tctrl.scale_for_time_trouble(self_elo, temperature, bot_clock_ms, enabled=True)
        maia_se = to_maia_elo(eff_elo, eng.elo_offset)
        maia_oe = to_maia_elo(oppo_elo, eng.elo_offset)

        tokens_t = get_historical_tokens(hist, eng.cfg, 0.0, 0.0, 0.0, 0.0).unsqueeze(0).to(torch.float32)
        legal_mask = get_legal_moves_mask(board, eng.move_to_idx)

        with torch.no_grad():
            pt_lm, pt_lv, _ = eng.model(
                tokens_t,
                torch.tensor([maia_se], dtype=torch.long),
                torch.tensor([maia_oe], dtype=torch.long),
            )
            pt_masked = pt_lm[0].float().masked_fill(~legal_mask, float("-inf"))
            pt_probs = torch.softmax(pt_masked, dim=-1).numpy()

        # Verify ONNX parity on this fixture too
        ort_lm, ort_lv = sess.run(
            None,
            {
                "tokens": tokens_t.numpy(),
                "self_elos": np.array([maia_se], dtype=np.int64),
                "oppo_elos": np.array([maia_oe], dtype=np.int64),
            },
        )
        legal_np = legal_mask.numpy()
        ort_masked_t = torch.from_numpy(ort_lm[0]).float().masked_fill(~legal_mask, float("-inf"))
        ort_probs = torch.softmax(ort_masked_t, dim=-1).numpy()

        if precision == "int8":
            ref_probs = ort_probs
            entropy, top1_prob, prob_gap, wdl_win_prob = policy_signals_from_masked_logits(
                ort_masked_t, torch.from_numpy(ort_lv[0]).float()
            )
        else:
            ref_probs = pt_probs
            entropy, top1_prob, prob_gap, wdl_win_prob = policy_signals_from_masked_logits(pt_masked, pt_lv[0])

        top_idxs = np.argsort(-ref_probs)[:5]
        top5 = []
        for idx in top_idxs:
            if not legal_np[idx]:
                continue
            mv_uci = eng.idx_to_move[int(idx)]
            if board.turn == chess.BLACK:
                mv_uci = mirror_move(mv_uci)
            top5.append({"uci": mv_uci, "prob": float(ref_probs[idx])})
            worst_onnx_diff = max(worst_onnx_diff, abs(float(pt_probs[idx]) - float(ort_probs[idx])))

        eval_move_uci = top5[0]["uci"]
        eval_move = chess.Move.from_uci(eval_move_uci)
        is_capture = board.is_capture(eval_move)
        is_recapture = bool(is_capture and last_to_sq is not None and eval_move.to_square == last_to_sq)
        gives_check = board.gives_check(eval_move)
        is_promotion = eval_move.promotion is not None
        in_check = board.is_check()
        total_material = sum(PIECE_VALUES[p.piece_type] for p in board.piece_map().values())
        num_legal_moves = board.legal_moves.count()
        ply = board.ply()

        feat = build_think_features(
            policy_entropy=entropy,
            top1_prob=top1_prob,
            prob_gap=prob_gap,
            wdl_win_prob=wdl_win_prob,
            num_legal_moves=num_legal_moves,
            ply=ply,
            in_check=in_check,
            is_capture=is_capture,
            is_recapture=is_recapture,
            gives_check=gives_check,
            is_promotion=is_promotion,
            total_material=total_material,
            self_clk_sec=bot_clock_ms / 1000.0,
            oppo_clk_sec=player_clock_ms / 1000.0,
            base_sec=base_sec,
            inc_sec=inc_sec,
            self_prev_think_sec=bot_prev_think_ms / 1000.0,
            oppo_prev_think_sec=player_prev_think_ms / 1000.0,
            self_think_history=self_think_history,
        )

        assert tctrl.mean is not None and tctrl.std is not None
        gru_prev_hidden = None
        state = None
        if tctrl.arch == "gru":
            if ply > 0:
                # Deterministic non-zero hidden state for ply>0 so TypeScript GRU parity tests recurrent weights too
                h_rng = np.random.default_rng(1000 + i)
                h_vec = (h_rng.standard_normal(tctrl.hidden_dim) * 0.25).astype(np.float32)
            else:
                h_vec = np.zeros((tctrl.hidden_dim,), dtype=np.float32)
            gru_prev_hidden = [float(v) for v in h_vec.tolist()]
            state = {"h": torch.from_numpy(h_vec).view(1, 1, -1)}

        mix_logits, mus, log_sigmas, pm_logit, h_next = tctrl.step_model(feat, state=state)
        next_hidden_list = [float(v) for v in h_next[0, 0].tolist()] if h_next is not None else None

        fixtures.append(
            {
                "id": i,
                "tags": tags,
                "moves": moves,
                "fen": board.fen(),
                "bot_clock_ms": bot_clock_ms,
                "player_clock_ms": player_clock_ms,
                "base_sec": base_sec,
                "inc_sec": inc_sec,
                "bot_prev_think_ms": bot_prev_think_ms,
                "player_prev_think_ms": player_prev_think_ms,
                "self_think_history": self_think_history,
                "self_elo": self_elo,
                "oppo_elo": oppo_elo,
                "temperature": temperature,
                "top_p": top_p,
                "time_trouble_scaling": True,
                "scaled": {
                    "effective_self_elo": eff_elo,
                    "effective_temp": eff_temp,
                    "effective_maia_self_elo": maia_se,
                    "effective_maia_oppo_elo": maia_oe,
                },
                "tokens": tokens_t[0].numpy().tolist(),
                "top5": top5,
                "policy_entropy": entropy,
                "top1_prob": top1_prob,
                "prob_gap": prob_gap,
                "wdl_win_prob": wdl_win_prob,
                "eval_move_uci": eval_move_uci,
                "tactical": {
                    "in_check": in_check,
                    "is_capture": is_capture,
                    "is_recapture": is_recapture,
                    "gives_check": gives_check,
                    "is_promotion": is_promotion,
                    "total_material": total_material,
                    "num_legal_moves": num_legal_moves,
                    "ply": ply,
                },
                "features": feat[: len(tctrl.mean)],
                "gru_prev_hidden": gru_prev_hidden,
                "think_mlp": {
                    "mix_logits": [float(v) for v in mix_logits.tolist()],
                    "mus": [float(v) for v in mus.tolist()],
                    "log_sigmas": [float(v) for v in log_sigmas.tolist()],
                    "premove_logit": float(pm_logit.item()),
                    "next_hidden": next_hidden_list,
                },
            }
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(fixtures) + "\n", encoding="utf-8")
    covered = sorted({t for fx in fixtures for t in fx["tags"]})
    print(
        f"Generated {len(fixtures)} parity fixtures -> {out_path} "
        f"(precision={precision}, PyTorch vs ONNX worst top-5 diff={worst_onnx_diff:.2e})"
    )
    print(f"Covered tags: {covered}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Maia-3 ONNX bundle and parity fixtures.")
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/maia3_5m_personal.pt"))
    parser.add_argument("--think-model", type=Path, default=Path("artifacts/think_time_model.pt"))
    parser.add_argument("--profile", type=Path, default=Path("artifacts/player_profile.json"))
    parser.add_argument("--games-parquet", type=Path, default=Path("data/games.parquet"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--test-npz", type=Path, default=Path("data/encoded_cache/test_packed.npz"))
    parser.add_argument("--pgn", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("--eda-json", type=Path, default=Path("data/eda_summary.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/onnx"))
    parser.add_argument("--quant-report", type=Path, default=Path("artifacts/onnx_quant_report.json"))
    parser.add_argument(
        "--fixtures-out",
        type=Path,
        default=Path("frontend/src/engine/__fixtures__/parity_fixtures.json"),
    )
    parser.add_argument("--opset", type=int, default=18)
    parser.add_argument("--test-int8", action="store_true", help="Benchmark dynamic INT8 quantization on test set")
    parser.add_argument("--force-fp32", action="store_true", help="Always ship FP32 even if INT8 passes gates")
    parser.add_argument("--model-version", type=str, default=None, help="Release tag shown in the app footer and manifest.json (default: --arm)")
    parser.add_argument("--arm", type=str, required=True, help="Training arm identifier embedded in manifest.json")
    parser.add_argument(
        "--run-config",
        type=Path,
        default=None,
        help="run_config.json of the exported checkpoint's training run (default: run_<arm>/run_config.json beside --checkpoint)",
    )
    parser.add_argument("--trained-games", type=int, default=None, help="Override the game count from run_config.json (needed for runs that did not record it)")
    args = parser.parse_args()

    # Read before out_dir is cleaned, so a missing config cannot destroy the existing bundle.
    training_provenance = load_training_provenance(
        args.run_config or args.checkpoint.parent / f"run_{args.arm}" / "run_config.json"
    )
    if args.trained_games is not None:
        training_provenance["trainedGames"] = args.trained_games

    eng = Maia3ExportEngine(
        model_alias="maia3-5m",
        checkpoint_path=args.checkpoint if args.checkpoint.exists() else None,
        device="cpu",
    )
    tctrl = TimingAssets(
        think_model_path=args.think_model if args.think_model.exists() else None,
        profile_path=args.profile if args.profile.exists() else None,
    )

    # Clean out_dir so only current content-hashed bundle + manifest remain
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.iterdir():
        if old.is_file():
            old.unlink()

    tmp_fp32 = args.out_dir / "_tmp_fp32.onnx"
    fp32_bytes, fp32_sha = export_onnx_fp32(eng, tmp_fp32, opset=args.opset)

    precision = "fp32"
    onnx_bytes = fp32_bytes
    onnx_sha = fp32_sha
    tmp_ship = tmp_fp32

    if args.test_int8:
        tmp_int8 = args.out_dir / "_tmp_int8.onnx"
        int8_bytes, int8_sha = quantize_onnx_int8(tmp_fp32, tmp_int8)
        quant_report = compare_fp32_vs_int8_on_test(
            tmp_fp32, tmp_int8, args.test_npz, args.test_jsonl, elo_offset=eng.elo_offset
        )
        args.quant_report.parent.mkdir(parents=True, exist_ok=True)
        args.quant_report.write_text(json.dumps(quant_report, indent=2) + "\n", encoding="utf-8")
        print(f"INT8 quantization report -> {args.quant_report}:")
        print(json.dumps(quant_report, indent=2))
        if quant_report["ship_int8"] and not args.force_fp32:
            precision = "int8"
            onnx_bytes = int8_bytes
            onnx_sha = int8_sha
            tmp_ship = tmp_int8
            tmp_fp32.unlink()
        else:
            tmp_int8.unlink()

    onnx_name = f"maia3_personal.{onnx_sha[:8]}.onnx"
    onnx_path = args.out_dir / onnx_name
    tmp_ship.replace(onnx_path)

    think_bytes = json.dumps(build_think_time_payload(tctrl), separators=(",", ":")).encode("utf-8")
    think_sha = _sha256_bytes(think_bytes)
    think_name = f"think_time.{think_sha[:8]}.json"
    (args.out_dir / think_name).write_bytes(think_bytes)

    moves_bytes = json.dumps(eng.all_moves, separators=(",", ":")).encode("utf-8")
    moves_sha = _sha256_bytes(moves_bytes)
    moves_name = f"moves.{moves_sha[:8]}.json"
    (args.out_dir / moves_name).write_bytes(moves_bytes)

    sanitized_profile = build_sanitized_profile(args.profile, args.games_parquet)
    profile_bytes = (json.dumps(sanitized_profile, indent=2) + "\n").encode("utf-8")
    profile_sha = _sha256_bytes(profile_bytes)
    profile_name = f"profile.{profile_sha[:8]}.json"
    (args.out_dir / profile_name).write_bytes(profile_bytes)

    git_info = get_git_info()
    git_commit = git_info.get("git_commit")
    timing_arch = (
        f"gru-h{tctrl.hidden_dim}-k{tctrl.num_components}"
        if tctrl.arch == "gru"
        else f"mlp-k{tctrl.num_components}"
    )
    manifest = {
        "version": 2,
        "precision": precision,
        "modelVersion": args.model_version or args.arm,
        "arm": args.arm,
        "gitCommit": git_commit[:12] if git_commit else None,
        "exportedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trainingConfig": {
            "policyModel": eng.model_alias,
            **training_provenance,
            "temperature": float(sanitized_profile["default_temperature"]),
            "topP": float(sanitized_profile["default_top_p"]),
            "timingArch": timing_arch,
            "timingFeatures": int(len(tctrl.mean)) if tctrl.mean is not None else 0,
        },
        "model": {"file": onnx_name, "bytes": len(onnx_bytes), "sha256": onnx_sha},
        "thinkTime": {"file": think_name, "bytes": len(think_bytes), "sha256": think_sha},
        "moves": {"file": moves_name, "bytes": len(moves_bytes), "sha256": moves_sha},
        "profile": {"file": profile_name, "bytes": len(profile_bytes), "sha256": profile_sha},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    for k in ("model", "thinkTime", "moves", "profile"):
        entry = manifest[k]
        mib = entry["bytes"] / (1024 * 1024)
        print(f"  {k:>9s}: {entry['file']} ({entry['bytes']:,} bytes / {mib:.2f} MiB, sha256={entry['sha256'][:12]}...)")

    generate_parity_fixtures(
        eng,
        tctrl,
        onnx_path,
        args.val_jsonl,
        args.pgn,
        args.eda_json,
        args.fixtures_out,
        precision=precision,
        default_temperature=float(sanitized_profile["default_temperature"]),
        default_top_p=float(sanitized_profile["default_top_p"]),
    )


if __name__ == "__main__":
    main()
