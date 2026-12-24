#!/usr/bin/env python3
"""Phase 3: Cached 3-way (train/val/test) Maia-3 evaluation, baseline Elo sweep, and head vs. full SFT."""

from __future__ import annotations

import argparse
import copy
import json
import time
import math
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, mirror_move, seed_everything
from torch.utils.data import DataLoader, Dataset

from pipeline.common import DEFAULT_ELO_OFFSET, MAX_MAIA_ELO, build_run_config, relativize_path_str

POLICY_HEAD_PREFIXES = ("proj_sq_from.", "proj_sq_to.", "promo_bias_proj.")
# Value and ponder heads (plus last_ln, which only feeds them in maia3/models.py) get zero gradient under policy-only SFT.
AUX_HEAD_PREFIXES = ("last_ln.", "fc_value_hid.", "fc_value.", "fc_ponder_hid.", "fc_ponder.")


def encode_row_tensors(
    row: dict,
    cfg: SimpleNamespace,
    move_to_idx: dict[str, int],
    tok_cache: dict[str, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, float] | None:
    """Encode a JSONL row using maia3's exact tokenize_board & get_historical_tokens."""
    board = chess.Board(row["fen"])
    mv_uci = row["move_uci"] if board.turn == chess.WHITE else mirror_move(row["move_uci"])
    mv_idx = move_to_idx.get(mv_uci)
    if mv_idx is None:
        return None

    hist_deque: deque[torch.Tensor] = deque(maxlen=cfg.history)
    for hist_fen in row["history_fens"][-cfg.history :]:
        if tok_cache is not None:
            t = tok_cache.get(hist_fen)
            if t is None:
                t = tokenize_board(chess.Board(hist_fen))
                if len(tok_cache) > 250000:
                    tok_cache.clear()
                tok_cache[hist_fen] = t
            hist_deque.append(t)
        else:
            hist_deque.append(tokenize_board(chess.Board(hist_fen)))

    tokens = get_historical_tokens(hist_deque, cfg, 0.0, 0.0, 0.0, 0.0)
    legal_mask = get_legal_moves_mask(board, move_to_idx)
    return (
        tokens,
        legal_mask,
        mv_idx,
        int(row["self_elo"]),
        int(row["oppo_elo"]),
        float(row.get("recency_weight", 1.0)),
    )


class PackedMaia3Dataset(Dataset):
    """Stores bit-packed board history + legal move mask tensors on disk and in RAM (~1.3 KB/row)."""

    def __init__(
        self,
        tok_bits: np.ndarray,
        mask_bits: np.ndarray,
        mv_idxs: np.ndarray,
        self_elos: np.ndarray,
        oppo_elos: np.ndarray,
        weights: np.ndarray,
        token_dim: int,
        bit_dim: int,
        mask_dim: int,
        plies: np.ndarray | None = None,
    ):
        self.tok_bits = tok_bits
        self.mask_bits = mask_bits
        self.mv_idxs = mv_idxs
        self.self_elos = self_elos
        self.oppo_elos = oppo_elos
        self.weights = weights
        self.token_dim = token_dim
        self.bit_dim = bit_dim
        self.mask_dim = mask_dim
        self.plies = plies

    @classmethod
    def from_jsonl(
        cls,
        jsonl_path: Path,
        cfg: SimpleNamespace,
        move_to_idx: dict[str, int],
        label: str,
        max_rows: int | None = None,
    ) -> "PackedMaia3Dataset":
        rows = load_jsonl(jsonl_path, max_rows=max_rows)
        token_dim = 12 * cfg.history + (4 if cfg.include_time_info else 1)
        bit_dim = 12 * cfg.history
        mask_dim = len(move_to_idx)

        tok_list, mask_list, mv_list, se_list, oe_list, w_list, ply_list = [], [], [], [], [], [], []
        tok_cache: dict[str, torch.Tensor] = {}
        t0 = time.perf_counter()
        for idx, r in enumerate(rows, 1):
            enc = encode_row_tensors(r, cfg, move_to_idx, tok_cache=tok_cache)
            if enc is not None:
                tokens, legal_mask, mv_idx, se, oe, w = enc
                tok_list.append(np.packbits(tokens[:, :bit_dim].numpy().astype(np.uint8)))
                mask_list.append(np.packbits(legal_mask.numpy().astype(np.uint8)))
                mv_list.append(mv_idx)
                se_list.append(se)
                oe_list.append(oe)
                w_list.append(w)
                ply_list.append(int(r["ply"]))
            if idx % 50000 == 0 or idx == len(rows):
                print(f"  [{label}] encoded {idx:,}/{len(rows):,} in {time.perf_counter() - t0:.1f}s", flush=True)

        return cls(
            tok_bits=np.stack(tok_list, axis=0),
            mask_bits=np.stack(mask_list, axis=0),
            mv_idxs=np.asarray(mv_list, dtype=np.int32),
            self_elos=np.asarray(se_list, dtype=np.int32),
            oppo_elos=np.asarray(oe_list, dtype=np.int32),
            weights=np.asarray(w_list, dtype=np.float32),
            token_dim=token_dim,
            bit_dim=bit_dim,
            mask_dim=mask_dim,
            plies=np.asarray(ply_list, dtype=np.int16),
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {
            "tok_bits": self.tok_bits,
            "mask_bits": self.mask_bits,
            "mv_idxs": self.mv_idxs,
            "self_elos": self.self_elos,
            "oppo_elos": self.oppo_elos,
            "weights": self.weights,
            "meta": np.asarray([self.token_dim, self.bit_dim, self.mask_dim], dtype=np.int32),
        }
        if self.plies is not None:
            arrays["plies"] = self.plies
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> "PackedMaia3Dataset":
        with np.load(path) as z:
            meta = z["meta"]
            return cls(
                tok_bits=z["tok_bits"],
                mask_bits=z["mask_bits"],
                mv_idxs=z["mv_idxs"],
                self_elos=z["self_elos"],
                oppo_elos=z["oppo_elos"],
                weights=z["weights"],
                token_dim=int(meta[0]),
                bit_dim=int(meta[1]),
                mask_dim=int(meta[2]),
                plies=z["plies"] if "plies" in z.files else None,
            )

    def __len__(self) -> int:
        return len(self.mv_idxs)

    def __getitem__(self, idx: int):
        return (
            self.tok_bits[idx],
            self.mask_bits[idx],
            int(self.mv_idxs[idx]),
            int(self.self_elos[idx]),
            int(self.oppo_elos[idx]),
            float(self.weights[idx]),
        )

    def sliced(self, start: int, end: int | None = None) -> "PackedMaia3Dataset":
        sl = slice(start, end)
        return PackedMaia3Dataset(
            tok_bits=self.tok_bits[sl],
            mask_bits=self.mask_bits[sl],
            mv_idxs=self.mv_idxs[sl],
            self_elos=self.self_elos[sl],
            oppo_elos=self.oppo_elos[sl],
            weights=self.weights[sl],
            token_dim=self.token_dim,
            bit_dim=self.bit_dim,
            mask_dim=self.mask_dim,
            plies=self.plies[sl] if self.plies is not None else None,
        )

    def select_mask(self, mask: np.ndarray) -> "PackedMaia3Dataset":
        return PackedMaia3Dataset(
            tok_bits=self.tok_bits[mask],
            mask_bits=self.mask_bits[mask],
            mv_idxs=self.mv_idxs[mask],
            self_elos=self.self_elos[mask],
            oppo_elos=self.oppo_elos[mask],
            weights=self.weights[mask],
            token_dim=self.token_dim,
            bit_dim=self.bit_dim,
            mask_dim=self.mask_dim,
            plies=self.plies[mask] if self.plies is not None else None,
        )

    @classmethod
    def concat(cls, parts: list["PackedMaia3Dataset"]) -> "PackedMaia3Dataset":
        first = parts[0]
        plies = (
            np.concatenate([p.plies for p in parts], axis=0)
            if all(p.plies is not None for p in parts)
            else None
        )
        return cls(
            tok_bits=np.concatenate([p.tok_bits for p in parts], axis=0),
            mask_bits=np.concatenate([p.mask_bits for p in parts], axis=0),
            mv_idxs=np.concatenate([p.mv_idxs for p in parts], axis=0),
            self_elos=np.concatenate([p.self_elos for p in parts], axis=0),
            oppo_elos=np.concatenate([p.oppo_elos for p in parts], axis=0),
            weights=np.concatenate([p.weights for p in parts], axis=0),
            token_dim=first.token_dim,
            bit_dim=first.bit_dim,
            mask_dim=first.mask_dim,
            plies=plies,
        )


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def unpack_batch_tensors(
    tok_bits_u8: torch.Tensor,
    mask_bits_u8: torch.Tensor,
    token_dim: int,
    bit_dim: int,
    mask_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack uint8 bit-packed board history and legal mask tensors on the target device."""
    bsz = tok_bits_u8.size(0)
    shifts = torch.arange(7, -1, -1, device=tok_bits_u8.device, dtype=torch.uint8)
    tok_bits = ((tok_bits_u8.unsqueeze(-1) >> shifts) & 1).reshape(bsz, -1)[:, : 64 * bit_dim]
    tok_core = tok_bits.reshape(bsz, 64, bit_dim).to(torch.float32)
    if token_dim > bit_dim:
        pad = torch.zeros((bsz, 64, token_dim - bit_dim), device=tok_core.device, dtype=torch.float32)
        tokens_f = torch.cat([tok_core, pad], dim=-1)
    else:
        tokens_f = tok_core
    masks = ((mask_bits_u8.unsqueeze(-1) >> shifts) & 1).reshape(bsz, -1)[:, :mask_dim].to(torch.bool)
    return tokens_f, masks


class PackedCollate:
    """Top-level picklable collate callable (safe under Windows spawn DataLoader)."""

    def __init__(self, token_dim: int, bit_dim: int, mask_dim: int, *, packed: bool = False):
        self.token_dim = token_dim
        self.bit_dim = bit_dim
        self.mask_dim = mask_dim
        self.packed = packed

    def __call__(self, batch):
        tok_bits_l, mask_bits_l, mv_idxs, raw_self_elos, raw_oppo_elos, weights = zip(*batch)
        tok_u8 = torch.from_numpy(np.ascontiguousarray(np.stack(tok_bits_l, axis=0)))
        mask_u8 = torch.from_numpy(np.ascontiguousarray(np.stack(mask_bits_l, axis=0)))
        mv_t = torch.tensor(mv_idxs, dtype=torch.long)
        se_t = torch.tensor(raw_self_elos, dtype=torch.long)
        oe_t = torch.tensor(raw_oppo_elos, dtype=torch.long)
        w_t = torch.tensor(weights, dtype=torch.float32)
        if self.packed:
            return tok_u8, mask_u8, mv_t, se_t, oe_t, w_t
        tokens_f, masks = unpack_batch_tensors(tok_u8, mask_u8, self.token_dim, self.bit_dim, self.mask_dim)
        return tokens_f, masks, mv_t, se_t, oe_t, w_t


def make_collate_fn(token_dim: int, bit_dim: int, mask_dim: int, *, packed: bool = False) -> PackedCollate:
    return PackedCollate(token_dim, bit_dim, mask_dim, packed=packed)


class PackedBatchLoader:
    """Vectorized batch loader over PackedMaia3Dataset (CPU or GPU-resident).

    Eliminates per-row Python __getitem__/np.stack overhead and Windows spawn pickling issues.
    """

    def __init__(
        self,
        ds: PackedMaia3Dataset,
        batch_size: int,
        *,
        shuffle: bool = False,
        preload_device: str | None = None,
        seed: int = 42,
        include_plies: bool = False,
        teacher_cache: dict[str, np.ndarray] | None = None,
    ):
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self._epoch = 0
        self.include_plies = bool(include_plies or teacher_cache is not None)
        self.has_teacher = teacher_cache is not None

        tok_t = torch.from_numpy(np.ascontiguousarray(ds.tok_bits))
        mask_t = torch.from_numpy(np.ascontiguousarray(ds.mask_bits))
        mv_t = torch.from_numpy(np.ascontiguousarray(ds.mv_idxs))
        se_t = torch.from_numpy(np.ascontiguousarray(ds.self_elos))
        oe_t = torch.from_numpy(np.ascontiguousarray(ds.oppo_elos))
        w_t = torch.from_numpy(np.ascontiguousarray(ds.weights))
        ply_t = (
            torch.from_numpy(np.ascontiguousarray(ds.plies))
            if ds.plies is not None
            else torch.full((len(ds),), -1, dtype=torch.int16)
        )

        t_idx_t = None
        t_prob_t = None
        t_wdl_t = None
        if teacher_cache is not None:
            assert len(teacher_cache["top_idx"]) == len(ds), (
                f"Teacher cache rows ({len(teacher_cache['top_idx'])}) != dataset rows ({len(ds)})"
            )
            t_idx_t = torch.from_numpy(np.ascontiguousarray(teacher_cache["top_idx"].astype(np.int32)))
            t_prob_t = torch.from_numpy(np.ascontiguousarray(teacher_cache["top_probs"]))
            t_wdl_t = torch.from_numpy(np.ascontiguousarray(teacher_cache["wdl_probs"]))

        target_dev = "cpu"
        if preload_device == "cuda" and torch.cuda.is_available():
            tensors_for_size = [tok_t, mask_t, mv_t, se_t, oe_t, w_t, ply_t]
            if t_idx_t is not None and t_prob_t is not None and t_wdl_t is not None:
                tensors_for_size.extend([t_idx_t, t_prob_t, t_wdl_t])
            total_bytes = sum(t.numel() * t.element_size() for t in tensors_for_size)
            free_bytes, _ = torch.cuda.mem_get_info()
            if total_bytes * 4 < free_bytes:
                target_dev = "cuda"

        self.storage_device = target_dev
        self.tok_bits = tok_t.to(target_dev)
        self.mask_bits = mask_t.to(target_dev)
        self.mv_idxs = mv_t.to(target_dev)
        self.self_elos = se_t.to(target_dev)
        self.oppo_elos = oe_t.to(target_dev)
        self.weights = w_t.to(target_dev)
        self.plies = ply_t.to(target_dev)
        self.t_idx = t_idx_t.to(target_dev) if t_idx_t is not None else None
        self.t_prob = t_prob_t.to(target_dev) if t_prob_t is not None else None
        self.t_wdl = t_wdl_t.to(target_dev) if t_wdl_t is not None else None
        self.n = len(ds)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return (self.n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        if self.shuffle:
            gen = torch.Generator(device=self.storage_device)
            gen.manual_seed(self.seed + self._epoch)
            perm = torch.randperm(self.n, generator=gen, device=self.storage_device)
            self._epoch += 1
            for start in range(0, self.n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                batch = (
                    self.tok_bits.index_select(0, idx),
                    self.mask_bits.index_select(0, idx),
                    self.mv_idxs.index_select(0, idx).to(torch.long),
                    self.self_elos.index_select(0, idx).to(torch.long),
                    self.oppo_elos.index_select(0, idx).to(torch.long),
                    self.weights.index_select(0, idx),
                )
                if self.has_teacher:
                    assert self.t_idx is not None and self.t_prob is not None and self.t_wdl is not None
                    yield (
                        *batch,
                        self.plies.index_select(0, idx).to(torch.long),
                        self.t_idx.index_select(0, idx).to(torch.long),
                        self.t_prob.index_select(0, idx),
                        self.t_wdl.index_select(0, idx),
                    )
                elif self.include_plies:
                    yield (*batch, self.plies.index_select(0, idx).to(torch.long))
                else:
                    yield batch
        else:
            for start in range(0, self.n, self.batch_size):
                end = min(start + self.batch_size, self.n)
                batch = (
                    self.tok_bits[start:end],
                    self.mask_bits[start:end],
                    self.mv_idxs[start:end].to(torch.long),
                    self.self_elos[start:end].to(torch.long),
                    self.oppo_elos[start:end].to(torch.long),
                    self.weights[start:end],
                )
                if self.has_teacher:
                    assert self.t_idx is not None and self.t_prob is not None and self.t_wdl is not None
                    yield (
                        *batch,
                        self.plies[start:end].to(torch.long),
                        self.t_idx[start:end].to(torch.long),
                        self.t_prob[start:end],
                        self.t_wdl[start:end],
                    )
                elif self.include_plies:
                    yield (*batch, self.plies[start:end].to(torch.long))
                else:
                    yield batch


def resolve_amp_dtype(device: str, requested: str = "auto") -> torch.dtype | None:
    if device != "cuda" or requested == "none":
        return None
    if requested == "bf16":
        return torch.bfloat16
    if requested == "fp16":
        return torch.float16
    if requested == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unsupported amp_dtype: {requested}")


def forward_maia3_fast(
    model: nn.Module,
    tokens: torch.Tensor,
    self_elos: torch.Tensor,
    oppo_elos: torch.Tensor,
    *,
    need_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact vectorized equivalent of MAIA3Model.forward (replaces its 256-step Python promotion loop)."""
    if not isinstance(model, MAIA3Model):
        lm, lv, _ = model(tokens, self_elos, oppo_elos)
        return lm, (lv if need_value else None)

    if model.cfg.include_time_info:
        tok = tokens[:, :, : 12 * model.cfg.history + 3]
    else:
        tok = tokens[:, :, : 12 * model.cfg.history]

    self_elo_embs = model.interpolate_elo(self_elos).unsqueeze(1).expand(-1, 64, -1)
    oppo_elo_embs = model.interpolate_elo(oppo_elos).unsqueeze(1).expand(-1, 64, -1)
    embs = torch.cat([tok, self_elo_embs, oppo_elo_embs], dim=-1)
    x = model.token_projection(embs)
    if hasattr(model, "abs_pe"):
        x = model.abs_pe(x)
    x = model.transformer(x)

    sq_from = model.proj_sq_from(x[:, :64, :])
    sq_to = model.proj_sq_to(x[:, :64, :])
    scores_base = torch.einsum("bid,bjd->bij", sq_from, sq_to) / math.sqrt(model.cfg.head_hid_dim)
    scores_flat = scores_base.reshape(x.size(0), 64 * 64)

    # Rank 7 squares are 48..55 (a7..h7); rank 8 squares are 56..63 (a8..h8)
    rank8_features = sq_to[:, 56:64, :]
    promo_biases = model.promo_bias_proj(rank8_features) * math.sqrt(model.cfg.head_hid_dim)
    promotion_logits = (scores_base[:, 48:56, 56:64].unsqueeze(-1) + promo_biases.unsqueeze(1)).reshape(x.size(0), 256)
    logits_move = torch.cat([scores_flat, promotion_logits], dim=1)

    if not need_value:
        return logits_move, None

    x_val = model.last_ln(x.mean(dim=1))
    logits_value = model.fc_value(torch.relu(model.fc_value_hid(x_val)))
    return logits_move, logits_value


def load_jsonl(path: Path, min_elo: int | None = None, max_rows: int | None = None) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if min_elo is not None and row["self_elo"] < min_elo:
                continue
            rows.append(row)
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def load_maia3_model(
    model_alias: str,
    checkpoint_path: Path | None,
    device: str,
    local_files_only: bool = False,
) -> tuple[MAIA3Model, SimpleNamespace]:
    spec = resolve_model_spec(model_alias)
    cfg = SimpleNamespace()
    apply_model_config(cfg, spec)
    ckpt_file = str(checkpoint_path) if checkpoint_path else resolve_checkpoint_path(spec, local_files_only=local_files_only)

    model = MAIA3Model(cfg).to(device)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=True)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    renamed = {k.replace("smolgen", "gab"): v for k, v in sd.items()}
    model.load_state_dict(renamed, strict=True)
    return model, cfg


def _map_elos(
    raw_self: torch.Tensor,
    raw_oppo: torch.Tensor,
    *,
    elo_offset: int = DEFAULT_ELO_OFFSET,
    fixed_maia_self_elo: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if fixed_maia_self_elo is not None:
        se = torch.full_like(raw_self, int(max(0, min(MAX_MAIA_ELO, fixed_maia_self_elo))))
    else:
        se = torch.clamp(raw_self + int(elo_offset), 0, MAX_MAIA_ELO)
    oe = torch.clamp(raw_oppo + int(elo_offset), 0, MAX_MAIA_ELO)
    return se, oe


@torch.no_grad()
def evaluate_policy(
    model: nn.Module,
    loader: DataLoader | PackedBatchLoader,
    device: str,
    *,
    elo_offset: int = DEFAULT_ELO_OFFSET,
    fixed_maia_self_elo: int | None = None,
    unpack_dims: tuple[int, int, int] | None = None,
    m11_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate policy NLL/top-1/top-3 in FP32 to match shipped ONNX precision across devices."""
    model.eval()
    nlls, t1s, t3s = [], [], []
    ce = nn.CrossEntropyLoss(reduction="none")
    for tok_in, mask_in, mv_idxs, raw_se, raw_oe, _ in loader:
        se, oe = _map_elos(raw_se, raw_oe, elo_offset=elo_offset, fixed_maia_self_elo=fixed_maia_self_elo)
        tok_in = tok_in.to(device, non_blocking=True)
        mask_in = mask_in.to(device, non_blocking=True)
        if unpack_dims is not None:
            tokens, masks = unpack_batch_tensors(tok_in, mask_in, *unpack_dims)
        else:
            tokens, masks = tok_in, mask_in
        mv_idxs = mv_idxs.to(device, non_blocking=True)
        se = se.to(device, non_blocking=True)
        oe = oe.to(device, non_blocking=True)
        logits_move, _ = forward_maia3_fast(model, tokens, se, oe, need_value=False)
        masked = logits_move.float().masked_fill(~masks, -1e9)
        nlls.append(ce(masked, mv_idxs).cpu().numpy())
        preds3 = masked.topk(3, dim=-1).indices
        t1s.append((preds3[:, 0] == mv_idxs).to(torch.float32).cpu().numpy())
        t3s.append((preds3 == mv_idxs.unsqueeze(1)).any(dim=1).to(torch.float32).cpu().numpy())

    nll_arr = np.concatenate(nlls)
    t1_arr = np.concatenate(t1s)
    t3_arr = np.concatenate(t3s)
    res: dict[str, float] = {
        "nll": round(float(nll_arr.mean()), 4),
        "top1": round(float(100.0 * t1_arr.mean()), 2),
        "top3": round(float(100.0 * t3_arr.mean()), 2),
        "count": int(len(nll_arr)),
    }
    if m11_mask is not None and len(m11_mask) == len(nll_arr) and int(m11_mask.sum()) > 0:
        res["m11_nll"] = round(float(nll_arr[m11_mask].mean()), 4)
        res["m11_top1"] = round(float(100.0 * t1_arr[m11_mask].mean()), 2)
        res["m11_top3"] = round(float(100.0 * t3_arr[m11_mask].mean()), 2)
        res["m11_count"] = int(m11_mask.sum())
    return res


def sweep_zero_shot_baseline(
    base_model: MAIA3Model,
    val_loader: DataLoader,
    device: str,
    unpack_dims: tuple[int, int, int] | None = None,
) -> tuple[dict, list[dict]]:
    """Sweep elo_self offsets & fixed Maia Elos on val to find strongest zero-shot baseline."""
    sweep_rows: list[dict] = []
    for offset in [0, 100, 200, 300, 400, 500, 600]:
        m = evaluate_policy(base_model, val_loader, device, elo_offset=offset, unpack_dims=unpack_dims)
        sweep_rows.append({"kind": "offset", "elo_offset": offset, "fixed_maia_self_elo": None, **m})
        print(f"  Zero-shot offset=+{offset:<3d} -> val_nll={m['nll']:.4f} | top1={m['top1']:.2f}% | top3={m['top3']:.2f}%", flush=True)

    for fixed_elo in [1400, 1600, 1700, 1800, 1900, 2000, 2200]:
        m = evaluate_policy(base_model, val_loader, device, elo_offset=DEFAULT_ELO_OFFSET, fixed_maia_self_elo=fixed_elo, unpack_dims=unpack_dims)
        sweep_rows.append({"kind": "fixed", "elo_offset": DEFAULT_ELO_OFFSET, "fixed_maia_self_elo": fixed_elo, **m})
        print(f"  Zero-shot fixed={fixed_elo}   -> val_nll={m['nll']:.4f} | top1={m['top1']:.2f}% | top3={m['top3']:.2f}%", flush=True)

    best = min(sweep_rows, key=lambda r: r["nll"])
    return best, sweep_rows


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping an nn.Linear layer with exact weight merging."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        for p in self.base.parameters():
            p.requires_grad = False
        dev = base.weight.device
        dtype = base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + (self.lora_B @ self.lora_A).to(self.base.weight.dtype) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_A.to(x.dtype)), self.lora_B.to(x.dtype)) * self.scaling
        return out + delta


class LoRAMultiheadAttention(nn.Module):
    """Low-rank adapters on Q, K, V (in_proj_weight) and O (out_proj.weight) of nn.MultiheadAttention."""

    def __init__(self, base: nn.MultiheadAttention, rank: int, alpha: float):
        super().__init__()
        if not base.batch_first or base.in_proj_weight is None:
            raise ValueError("LoRAMultiheadAttention requires batch_first=True and joint in_proj_weight")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        for p in self.base.parameters():
            p.requires_grad = False
        d = base.embed_dim
        dev = base.in_proj_weight.device
        dtype = base.in_proj_weight.dtype
        for name in ("q", "k", "v", "o"):
            a = nn.Parameter(torch.empty((self.rank, d), device=dev, dtype=dtype))
            b = nn.Parameter(torch.zeros((d, self.rank), device=dev, dtype=dtype))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            setattr(self, f"{name}_lora_A", a)
            setattr(self, f"{name}_lora_B", b)

    def merged_in_proj_weight(self) -> torch.Tensor:
        dt = self.base.in_proj_weight.dtype
        dq = (self.q_lora_B @ self.q_lora_A).to(dt) * self.scaling
        dk = (self.k_lora_B @ self.k_lora_A).to(dt) * self.scaling
        dv = (self.v_lora_B @ self.v_lora_A).to(dt) * self.scaling
        return self.base.in_proj_weight + torch.cat([dq, dk, dv], dim=0)

    def merged_out_proj_weight(self) -> torch.Tensor:
        dt = self.base.out_proj.weight.dtype
        do = (self.o_lora_B @ self.o_lora_A).to(dt) * self.scaling
        return self.base.out_proj.weight + do

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        w_in = self.merged_in_proj_weight().to(query.dtype)
        w_out = self.merged_out_proj_weight().to(query.dtype)
        b_in = self.base.in_proj_bias.to(query.dtype) if self.base.in_proj_bias is not None else None
        b_out = self.base.out_proj.bias.to(query.dtype) if self.base.out_proj.bias is not None else None
        attn_out, attn_w = F.multi_head_attention_forward(
            query.transpose(0, 1),
            key.transpose(0, 1),
            value.transpose(0, 1),
            embed_dim_to_check=self.base.embed_dim,
            num_heads=self.base.num_heads,
            in_proj_weight=w_in,
            in_proj_bias=b_in,
            bias_k=None,
            bias_v=None,
            add_zero_attn=False,
            dropout_p=self.base.dropout if self.training else 0.0,
            out_proj_weight=w_out,
            out_proj_bias=b_out,
            training=self.training,
            need_weights=need_weights,
            attn_mask=attn_mask,
            average_attn_weights=kwargs.get("average_attn_weights", True),
            is_causal=kwargs.get("is_causal", False),
        )
        return attn_out.transpose(0, 1), attn_w


def inject_lora_adapters(model: MAIA3Model, rank: int, alpha: float | None = None) -> MAIA3Model:
    """Attach LoRA adapters to attention (Q/K/V/O) and MLP (linear1/linear2) projections of every transformer block."""
    eff_alpha = float(alpha) if alpha is not None else float(2 * rank)
    for layer in model.transformer.layers:
        if isinstance(layer.self_attn.mha, nn.MultiheadAttention):
            layer.self_attn.mha = LoRAMultiheadAttention(layer.self_attn.mha, rank=rank, alpha=eff_alpha)
        if isinstance(layer.linear1, nn.Linear):
            layer.linear1 = LoRALinear(layer.linear1, rank=rank, alpha=eff_alpha)
        if isinstance(layer.linear2, nn.Linear):
            layer.linear2 = LoRALinear(layer.linear2, rank=rank, alpha=eff_alpha)
    return model


def has_lora_adapters(model: nn.Module) -> bool:
    return any(isinstance(m, (LoRALinear, LoRAMultiheadAttention)) for m in model.modules())


@torch.no_grad()
def extract_merged_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return a pure MAIA3Model state_dict on CPU, merging any LoRA adapters into base weights."""
    if not has_lora_adapters(model):
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    raw = model.state_dict()
    merged: dict[str, torch.Tensor] = {}
    skip_prefixes: list[str] = []

    for mod_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            skip_prefixes.append(mod_name + ".")
            merged[f"{mod_name}.weight"] = mod.merged_weight().detach().cpu().clone()
            if mod.base.bias is not None:
                merged[f"{mod_name}.bias"] = mod.base.bias.detach().cpu().clone()
        elif isinstance(mod, LoRAMultiheadAttention):
            skip_prefixes.append(mod_name + ".")
            merged[f"{mod_name}.in_proj_weight"] = mod.merged_in_proj_weight().detach().cpu().clone()
            if mod.base.in_proj_bias is not None:
                merged[f"{mod_name}.in_proj_bias"] = mod.base.in_proj_bias.detach().cpu().clone()
            merged[f"{mod_name}.out_proj.weight"] = mod.merged_out_proj_weight().detach().cpu().clone()
            if mod.base.out_proj.bias is not None:
                merged[f"{mod_name}.out_proj.bias"] = mod.base.out_proj.bias.detach().cpu().clone()

    for k, v in raw.items():
        if any(k.startswith(pref) for pref in skip_prefixes):
            continue
        merged[k] = v.detach().cpu().clone()
    return merged


def _backbone_prefixes_for_arm(arm_mode: str, num_blocks: int = 8) -> tuple[str, ...] | None:
    if arm_mode == "head":
        return ()
    if arm_mode == "lora":
        return ()
    if arm_mode == "last2":
        start = max(0, num_blocks - 2)
        return tuple(f"transformer.layers.{i}." for i in range(start, num_blocks)) + ("transformer.norm.",)
    if arm_mode == "last4":
        start = max(0, num_blocks - 4)
        return tuple(f"transformer.layers.{i}." for i in range(start, num_blocks)) + ("transformer.norm.",)
    if arm_mode == "full":
        return None  # all policy-path non-head params (excludes AUX_HEAD_PREFIXES)
    raise ValueError(f"Unsupported arm_mode: {arm_mode}")


def configure_trainable_params(
    model: MAIA3Model,
    arm_mode: str,
    head_lr: float,
    backbone_lr: float | None,
    num_blocks: int = 8,
) -> tuple[list[dict], list[nn.Parameter]]:
    """Freeze/unfreeze policy-path parameters for head, lora, last2, last4, or full and return optimizer param groups."""
    if arm_mode == "lora":
        head_params: list[nn.Parameter] = []
        lora_params: list[nn.Parameter] = []
        for name, p in model.named_parameters():
            if name.startswith(POLICY_HEAD_PREFIXES):
                p.requires_grad = True
                head_params.append(p)
            elif "lora_A" in name or "lora_B" in name:
                p.requires_grad = True
                lora_params.append(p)
            else:
                p.requires_grad = False
        param_groups = [{"params": head_params, "lr": head_lr}]
        if lora_params and backbone_lr is not None:
            param_groups.append({"params": lora_params, "lr": backbone_lr})
        return param_groups, head_params + lora_params

    bb_prefixes = _backbone_prefixes_for_arm(arm_mode, num_blocks=num_blocks)
    head_params = []
    backbone_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if name.startswith(POLICY_HEAD_PREFIXES):
            p.requires_grad = True
            head_params.append(p)
        elif (
            backbone_lr is not None
            and backbone_lr > 0
            and not name.startswith(AUX_HEAD_PREFIXES)
            and (bb_prefixes is None or name.startswith(bb_prefixes))
        ):
            p.requires_grad = True
            backbone_params.append(p)
        else:
            p.requires_grad = False

    param_groups = [{"params": head_params, "lr": head_lr}]
    if backbone_params and backbone_lr is not None:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    return param_groups, head_params + backbone_params


def compute_masked_kl(
    logits_model: torch.Tensor,
    logits_ref: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-row KL(p_ref || p_model) over legal moves in FP32."""
    m_mod = logits_model.float().masked_fill(~legal_mask, -1e9)
    m_ref = logits_ref.float().masked_fill(~legal_mask, -1e9)
    log_p_ref = F.log_softmax(m_ref, dim=-1)
    log_p_mod = F.log_softmax(m_mod, dim=-1)
    p_ref = log_p_ref.exp().masked_fill(~legal_mask, 0.0)
    diff = (log_p_ref - log_p_mod).masked_fill(~legal_mask, 0.0)
    return (p_ref * diff).sum(dim=-1).clamp_min(0.0)


def compute_wdl_kl(logits_val_model: torch.Tensor, logits_val_ref: torch.Tensor) -> torch.Tensor:
    """Compute per-row KL(p_ref_wdl || p_model_wdl) in FP32."""
    log_p_ref = F.log_softmax(logits_val_ref.float(), dim=-1)
    log_p_mod = F.log_softmax(logits_val_model.float(), dim=-1)
    p_ref = log_p_ref.exp()
    return (p_ref * (log_p_ref - log_p_mod)).sum(dim=-1).clamp_min(0.0)


def compute_sparse_teacher_kl(
    logits_model: torch.Tensor,
    legal_mask: torch.Tensor,
    teacher_idx: torch.Tensor,
    teacher_probs: torch.Tensor,
) -> torch.Tensor:
    """Compute exact per-row forward KL(q_teacher || p_student) using precomputed top-K teacher legal probabilities."""
    m_mod = logits_model.float().masked_fill(~legal_mask, -1e9)
    log_p_mod = F.log_softmax(m_mod, dim=-1)
    q = teacher_probs.float().clamp_min(0.0)
    q_sum = q.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    q = q / q_sum
    log_p_k = log_p_mod.gather(1, teacher_idx.to(torch.long))
    log_q = q.clamp_min(1e-8).log()
    kl = torch.where(q > 0.0, q * (log_q - log_p_k), torch.zeros_like(q)).sum(dim=-1)
    return kl.clamp_min(0.0)


def compute_wdl_kl_from_probs(logits_val_model: torch.Tensor, teacher_wdl_probs: torch.Tensor) -> torch.Tensor:
    """Compute per-row KL(q_teacher_wdl || p_student_wdl) from cached teacher WDL probabilities in FP32."""
    q = teacher_wdl_probs.float().clamp_min(0.0)
    q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    log_p_mod = F.log_softmax(logits_val_model.float(), dim=-1)
    log_q = q.clamp_min(1e-8).log()
    return torch.where(q > 0.0, q * (log_q - log_p_mod), torch.zeros_like(q)).sum(dim=-1).clamp_min(0.0)


@torch.no_grad()
def encode_teacher_cache(
    teacher_model: MAIA3Model,
    ds: PackedMaia3Dataset,
    out_path: Path,
    *,
    device: str = "cuda",
    batch_size: int = 128,
    topk: int = 64,
    elo_offset: int = DEFAULT_ELO_OFFSET,
) -> Path:
    """Precompute top-K legal move distributions and WDL probs from a frozen teacher model (e.g. maia3-79m)."""
    teacher_model.eval()
    unpack_dims = (ds.token_dim, ds.bit_dim, ds.mask_dim)
    loader = PackedBatchLoader(ds, batch_size=batch_size, shuffle=False)
    n = len(ds)
    k = min(int(topk), ds.mask_dim)
    top_idx = np.zeros((n, k), dtype=np.uint16)
    top_probs = np.zeros((n, k), dtype=np.float16)
    wdl_probs = np.zeros((n, 3), dtype=np.float16)

    t0 = time.perf_counter()
    mass_sum = 0.0
    offset = 0
    for step, (tok_in, mask_in, _mv, raw_se, raw_oe, _w) in enumerate(loader, 1):
        bsz = len(_mv)
        se, oe = _map_elos(raw_se, raw_oe, elo_offset=elo_offset)
        tokens, legal_mask = unpack_batch_tensors(
            tok_in.to(device, non_blocking=True),
            mask_in.to(device, non_blocking=True),
            *unpack_dims,
        )
        logits_move, logits_val = forward_maia3_fast(
            teacher_model, tokens, se.to(device, non_blocking=True), oe.to(device, non_blocking=True), need_value=True
        )
        assert logits_val is not None
        masked = logits_move.float().masked_fill(~legal_mask, -1e9)
        probs = F.softmax(masked, dim=-1).masked_fill(~legal_mask, 0.0)
        tp, ti = probs.topk(k, dim=-1)
        captured = tp.sum(dim=-1)
        mass_sum += float(captured.sum().item())
        tp_norm = tp / captured.unsqueeze(-1).clamp_min(1e-8)
        wdl = F.softmax(logits_val.float(), dim=-1)

        sl = slice(offset, offset + bsz)
        top_idx[sl] = ti.cpu().numpy().astype(np.uint16)
        top_probs[sl] = tp_norm.to(torch.float16).cpu().numpy()
        wdl_probs[sl] = wdl.to(torch.float16).cpu().numpy()
        offset += bsz
        if step % 400 == 0 or offset == n:
            el = time.perf_counter() - t0
            print(
                f"[encode-teacher] {offset:,}/{n:,} rows ({offset/max(1e-6, el):.0f} rows/s, "
                f"mean top-{k} mass={mass_sum/offset:.6f})",
                flush=True,
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, top_idx=top_idx, top_probs=top_probs, wdl_probs=wdl_probs)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[encode-teacher] Saved {out_path} ({size_mb:.1f} MiB, mean top-{k} mass={mass_sum/n:.6f})", flush=True)
    return out_path


def is_better_val(metrics: dict[str, float], best_metrics: dict[str, float], select_metric: str = "m11_nll") -> bool:
    """Compare val metrics using Round 8's rule: primary m11_nll (tie-break overall nll), or overall nll."""
    if select_metric == "m11_nll" and "m11_nll" in metrics and "m11_nll" in best_metrics:
        return (metrics["m11_nll"], metrics["nll"]) < (best_metrics["m11_nll"], best_metrics["nll"])
    return metrics["nll"] < best_metrics["nll"]


def train_arm(
    model: MAIA3Model,
    train_loader: DataLoader | PackedBatchLoader,
    val_loader: DataLoader | PackedBatchLoader,
    *,
    epochs: int,
    head_lr: float,
    backbone_lr: float | None,
    weight_decay: float,
    device: str,
    label: str,
    out_dir: Path,
    arm_mode: str,
    unpack_dims: tuple[int, int, int],
    num_blocks: int = 8,
    resume_path: Path | None = None,
    run_epochs: int | None = None,
    skip_val: bool = False,
    val_m11_mask: np.ndarray | None = None,
    amp_dtype: torch.dtype | None = None,
    select_metric: str = "m11_nll",
    init_checkpoint_label: str | None = None,
    ref_model: nn.Module | None = None,
    kl_weight: float = 0.0,
    kl_m11_only: bool = False,
    kl_m11_weight: float | None = None,
    wdl_kl_weight: float = 0.0,
    grad_accum: int = 1,
) -> tuple[MAIA3Model, dict, bool]:
    """Train head/lastN/full with per-epoch state checkpoints, metrics.jsonl, and --resume support."""
    grad_accum = max(1, int(grad_accum))
    param_groups, all_params = configure_trainable_params(model, arm_mode, head_lr, backbone_lr, num_blocks=num_blocks)
    trainable_n = sum(p.numel() for p in all_params)
    total_n = sum(p.numel() for p in model.parameters())
    print(f"[{label}] Trainable params: {trainable_n:,}/{total_n:,} ({100.0 * trainable_n / total_n:.1f}%)", flush=True)

    opt = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    opt_steps_per_ep = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = max(1, epochs * opt_steps_per_ep)
    warmup = max(10, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warmup if s < warmup else 0.1 + 0.45 * (1 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup))),
    )
    ce = nn.CrossEntropyLoss(reduction="none")
    use_amp = device == "cuda" and amp_dtype is not None
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    effective_init_label = init_checkpoint_label
    if resume_path is not None:
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])
        opt.load_state_dict(state["optimizer_state_dict"])
        sched.load_state_dict(state["scheduler_state_dict"])
        if use_scaler and state.get("scaler_state_dict"):
            scaler.load_state_dict(state["scaler_state_dict"])
        start_epoch = int(state["epoch"]) + 1
        best_metrics = state["best_metrics"]
        best_epoch = int(state["best_epoch"])
        best_state = state["best_state_dict"]
        epoch_logs = list(state["epoch_logs"])
        if effective_init_label is None:
            effective_init_label = state.get("init_checkpoint")
        m11_str = f" m11_nll={best_metrics['m11_nll']:.4f}" if "m11_nll" in best_metrics else ""
        print(
            f"[{label}] Resumed from {resume_path} at epoch {start_epoch}/{epochs} "
            f"(best val_nll={best_metrics['nll']:.4f}{m11_str} @ ep{best_epoch})",
            flush=True,
        )
    else:
        start_epoch = 1
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        best_metrics = (
            {"nll": float("inf"), "top1": 0.0, "top3": 0.0}
            if skip_val
            else evaluate_policy(model, val_loader, device, unpack_dims=unpack_dims, m11_mask=val_m11_mask)
        )
        best_epoch = 0
        epoch_logs = []
        if metrics_path.exists():
            metrics_path.unlink()
        m11_str = f" | m11_nll={best_metrics['m11_nll']:.4f}" if "m11_nll" in best_metrics else ""
        print(f"[{label}] Init val_nll={best_metrics['nll']:.4f}{m11_str} | top1={best_metrics['top1']:.2f}% | top3={best_metrics['top3']:.2f}%", flush=True)

    end_epoch = epochs if run_epochs is None else min(epochs, start_epoch + run_epochs - 1)
    for epoch in range(start_epoch, end_epoch + 1):
        if hasattr(train_loader, "set_epoch"):
            train_loader.set_epoch(epoch)
        t_ep0 = time.perf_counter()
        t_win = t_ep0
        model.train()
        opt.zero_grad(set_to_none=True)
        n_batches = len(train_loader)
        for step_idx, batch in enumerate(train_loader, 1):
            t_idx_b = None
            t_prob_b = None
            t_wdl_b = None
            if len(batch) == 10:
                tok_in, mask_in, mv_idxs, raw_se, raw_oe, weights, plies_b, t_idx_b, t_prob_b, t_wdl_b = batch
                plies_b = plies_b.to(device, non_blocking=True)
                t_idx_b = t_idx_b.to(device, non_blocking=True)
                t_prob_b = t_prob_b.to(device, non_blocking=True)
                t_wdl_b = t_wdl_b.to(device, non_blocking=True)
            elif len(batch) == 7:
                tok_in, mask_in, mv_idxs, raw_se, raw_oe, weights, plies_b = batch
                plies_b = plies_b.to(device, non_blocking=True)
            else:
                tok_in, mask_in, mv_idxs, raw_se, raw_oe, weights = batch
                plies_b = None
            se, oe = _map_elos(raw_se, raw_oe, elo_offset=DEFAULT_ELO_OFFSET)
            tok_in = tok_in.to(device, non_blocking=True)
            mask_in = mask_in.to(device, non_blocking=True)
            tokens, masks = unpack_batch_tensors(tok_in, mask_in, *unpack_dims)
            mv_idxs = mv_idxs.to(device, non_blocking=True)
            se = se.to(device, non_blocking=True)
            oe = oe.to(device, non_blocking=True)
            weights = weights.to(device, non_blocking=True)

            eff_m11_kl = float(kl_m11_weight) if kl_m11_weight is not None else float(kl_weight)
            eff_open_kl = 0.0 if kl_m11_only else float(kl_weight)
            has_teacher_batch = t_idx_b is not None and t_prob_b is not None and t_wdl_b is not None
            has_kl_source = has_teacher_batch or (ref_model is not None)
            need_val_kl = has_kl_source and wdl_kl_weight > 0.0
            need_pol_kl = has_kl_source and (eff_open_kl > 0.0 or eff_m11_kl > 0.0)
            with torch.autocast(device_type="cuda", dtype=amp_dtype or torch.float16, enabled=use_amp):
                logits_move, logits_val = forward_maia3_fast(model, tokens, se, oe, need_value=need_val_kl)
                masked = logits_move.float().masked_fill(~masks, -1e9)
                w_sum = weights.sum().clamp_min(1e-6)
                loss = (ce(masked, mv_idxs) * weights).sum() / w_sum
                if need_pol_kl or need_val_kl:
                    if has_teacher_batch:
                        assert t_idx_b is not None and t_prob_b is not None and t_wdl_b is not None
                        if need_pol_kl:
                            kl_vec = compute_sparse_teacher_kl(logits_move, masks, t_idx_b, t_prob_b)
                            if plies_b is not None and (eff_open_kl != eff_m11_kl):
                                is_m11 = plies_b >= 20
                                row_kl_scale = torch.where(
                                    is_m11,
                                    torch.full_like(weights, eff_m11_kl),
                                    torch.full_like(weights, eff_open_kl),
                                )
                                loss = loss + ((kl_vec * weights * row_kl_scale).sum() / w_sum)
                            else:
                                loss = loss + eff_m11_kl * ((kl_vec * weights).sum() / w_sum)
                        if need_val_kl:
                            assert logits_val is not None
                            wdl_vec = compute_wdl_kl_from_probs(logits_val, t_wdl_b)
                            loss = loss + float(wdl_kl_weight) * ((wdl_vec * weights).sum() / w_sum)
                    else:
                        assert ref_model is not None
                        with torch.no_grad():
                            ref_logits_move, ref_logits_val = forward_maia3_fast(
                                ref_model, tokens, se, oe, need_value=need_val_kl
                            )
                        if need_pol_kl:
                            kl_vec = compute_masked_kl(logits_move, ref_logits_move, masks)
                            if plies_b is not None and (eff_open_kl != eff_m11_kl):
                                is_m11 = plies_b >= 20
                                row_kl_scale = torch.where(
                                    is_m11,
                                    torch.full_like(weights, eff_m11_kl),
                                    torch.full_like(weights, eff_open_kl),
                                )
                                loss = loss + ((kl_vec * weights * row_kl_scale).sum() / w_sum)
                            else:
                                loss = loss + eff_m11_kl * ((kl_vec * weights).sum() / w_sum)
                        if need_val_kl:
                            assert logits_val is not None and ref_logits_val is not None
                            wdl_vec = compute_wdl_kl(logits_val, ref_logits_val)
                            loss = loss + float(wdl_kl_weight) * ((wdl_vec * weights).sum() / w_sum)
            is_accum_boundary = (step_idx % grad_accum == 0) or (step_idx == n_batches)
            rem_tail = n_batches % grad_accum
            cur_accum = rem_tail if (step_idx > n_batches - rem_tail and rem_tail != 0) else grad_accum
            scaled_loss = loss / float(cur_accum)
            if use_scaler:
                scaler.scale(scaled_loss).backward()
                if is_accum_boundary:
                    scale_before = scaler.get_scale()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    if scaler.get_scale() >= scale_before:
                        sched.step()
            else:
                scaled_loss.backward()
                if is_accum_boundary:
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
            if step_idx % 200 == 0:
                now = time.perf_counter()
                sps = 200.0 / max(1e-6, now - t_win)
                t_win = now
                print(f"[{label}] Epoch {epoch}/{epochs} step {step_idx}/{len(train_loader)} loss={loss.item():.4f} ({sps:.2f} steps/s)", flush=True)

        metrics = (
            {"nll": float("inf"), "top1": 0.0, "top3": 0.0}
            if skip_val
            else evaluate_policy(model, val_loader, device, unpack_dims=unpack_dims, m11_mask=val_m11_mask)
        )
        ep_sec = round(time.perf_counter() - t_ep0, 2)
        ep_sps = round(len(train_loader) / max(1e-6, ep_sec), 2)
        m11_str = f" | m11_nll={metrics['m11_nll']:.4f}" if "m11_nll" in metrics else ""
        print(
            f"[{label}] Epoch {epoch}/{epochs} ({ep_sec:.1f}s, {ep_sps:.2f} steps/s) | val_nll={metrics['nll']:.4f}{m11_str} | "
            f"top1={metrics['top1']:.2f}% | top3={metrics['top3']:.2f}%",
            flush=True,
        )
        ep_ckpt = out_dir / f"epoch{epoch}.pt"
        cur_cpu_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        cur_merged_state = extract_merged_state_dict(model)
        torch.save(cur_merged_state, ep_ckpt)

        if skip_val or is_better_val(metrics, best_metrics, select_metric=select_metric):
            best_metrics = metrics
            best_epoch = epoch
            best_state = cur_cpu_state
            torch.save(cur_merged_state, out_dir / "best.pt")

        ep_record = {
            "epoch": epoch,
            "wall_sec": ep_sec,
            "steps_per_sec": ep_sps,
            "val": metrics,
            "checkpoint": str(ep_ckpt),
        }
        epoch_logs.append(ep_record)
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(ep_record) + "\n")

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": cur_cpu_state,
                "optimizer_state_dict": opt.state_dict(),
                "scheduler_state_dict": sched.state_dict(),
                "scaler_state_dict": scaler.state_dict() if use_scaler else None,
                "best_metrics": best_metrics,
                "best_epoch": best_epoch,
                "best_state_dict": best_state,
                "epoch_logs": epoch_logs,
                "init_checkpoint": effective_init_label,
                "select_metric": select_metric,
            },
            out_dir / "state.pt",
        )

    finished = end_epoch >= epochs
    if finished:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        torch.save(extract_merged_state_dict(model), out_dir / "best.pt")
    return (
        model,
        {
            "trainable_params": trainable_n,
            "total_params": total_n,
            "best_epoch": best_epoch,
            "best_val": best_metrics,
            "select_metric": select_metric,
            "init_checkpoint": effective_init_label,
            "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32",
            "epochs": epoch_logs,
        },
        finished,
    )


def _load_or_build_cache(
    cache_path: Path,
    jsonl_path: Path,
    cfg: SimpleNamespace,
    move_to_idx: dict[str, int],
    label: str,
) -> PackedMaia3Dataset:
    if cache_path.exists():
        print(f"Loading cached {label} tensors from {cache_path}...", flush=True)
        return PackedMaia3Dataset.load(cache_path)
    ds = PackedMaia3Dataset.from_jsonl(jsonl_path, cfg, move_to_idx, label=label)
    ds.save(cache_path)
    print(f"Saved cached {label} tensors to {cache_path} ({cache_path.stat().st_size / (1024 * 1024):.1f} MiB)", flush=True)
    return ds


def _prepare_train_dataset(
    train_ds: PackedMaia3Dataset,
    train_jsonl: Path,
    *,
    max_train_games: int | None = None,
    half_life_days: float | None = None,
    recency_floor: float = 0.25,
) -> PackedMaia3Dataset:
    if max_train_games is None and half_life_days is None:
        return train_ds

    game_ids: list[int] = []
    dates: list[str] = []
    with train_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            game_ids.append(int(row["game_idx"]))
            if half_life_days is not None:
                dates.append(row["date"])

    if len(game_ids) != len(train_ds):
        raise ValueError(f"Row mismatch: {train_jsonl} has {len(game_ids)} rows vs {len(train_ds)} in cache")

    start_idx = 0
    if max_train_games is not None:
        seen: list[int] = []
        seen_set: set[int] = set()
        for gid in game_ids:
            if gid not in seen_set:
                seen_set.add(gid)
                seen.append(gid)
        keep_gids = set(seen[-max_train_games:])
        for i, gid in enumerate(game_ids):
            if gid in keep_gids:
                start_idx = i
                break
        print(f"Sliced train cache to newest {min(max_train_games, len(seen))}/{len(seen)} games ({len(train_ds) - start_idx:,} rows)", flush=True)

    ds = train_ds.sliced(start_idx) if start_idx > 0 else train_ds
    if half_life_days is not None:
        sub_dates = dates[start_idx:]
        dts = [datetime.fromisoformat(s.replace("Z", "+00:00")) for s in sub_dates]
        latest_dt = max(dts)
        new_w = np.asarray(
            [max(recency_floor, 0.5 ** (max(0.0, (latest_dt - dt).total_seconds() / 86400.0) / half_life_days)) for dt in dts],
            dtype=np.float32,
        )
        ds = PackedMaia3Dataset(
            tok_bits=ds.tok_bits,
            mask_bits=ds.mask_bits,
            mv_idxs=ds.mv_idxs,
            self_elos=ds.self_elos,
            oppo_elos=ds.oppo_elos,
            weights=new_w,
            token_dim=ds.token_dim,
            bit_dim=ds.bit_dim,
            mask_dim=ds.mask_dim,
            plies=ds.plies,
        )
        print(f"Recomputed recency weights with half-life={half_life_days}d (mean={float(new_w.mean()):.3f})", flush=True)
    return ds


def _white_move2_keep_mask(rows: list[dict], white_move2: str) -> np.ndarray:
    """Return boolean mask dropping White moves 1-10 (ply < 20) in games whose 2nd move != white_move2."""
    target = (white_move2 or "").strip().rstrip("+#")
    if not target or target.lower() == "off":
        return np.ones(len(rows), dtype=bool)
    white_m2: dict[int, str | None] = {}
    for r in rows:
        if r["color"] == "white" and int(r["ply"]) == 2:
            b = chess.Board(r["fen"])
            mv = chess.Move.from_uci(r["move_uci"])
            white_m2[int(r["game_idx"])] = b.san(mv).rstrip("+#")
    keep = np.ones(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        if r["color"] == "white" and int(r["ply"]) < 20 and white_m2.get(int(r["game_idx"])) != target:
            keep[i] = False
    return keep


def count_trained_games(
    train_jsonl: Path,
    *,
    max_train_games: int | None = None,
    val_jsonl: Path | None = None,
    test_jsonl: Path | None = None,
    white_move2: str = "off",
) -> int | None:
    """Count distinct games with at least one training row, or None if a split's metadata is unavailable.

    Pass val_jsonl and test_jsonl for --combine-all-splits runs; white_move2 filters test as in training.
    """
    paths = [p for p in (train_jsonl, val_jsonl, test_jsonl) if p is not None]
    if not all(p.exists() for p in paths):
        return None
    games: set[int] = set()
    for path in paths:
        target = (white_move2 or "").strip().rstrip("+#")
        if path == test_jsonl and target and target.lower() != "off":
            rows = load_jsonl(path)
            keep = _white_move2_keep_mask(rows, target)
            games.update(int(r["game_idx"]) for r, k in zip(rows, keep) if k)
        else:
            with path.open("r", encoding="utf-8") as f:
                games.update(int(json.loads(line)["game_idx"]) for line in f)
    return len(games) if max_train_games is None else min(max_train_games, len(games))


def combine_splits_dataset(
    train_ds: PackedMaia3Dataset,
    val_ds: PackedMaia3Dataset,
    test_ds: PackedMaia3Dataset,
    *,
    train_jsonl: Path | None = None,
    val_jsonl: Path | None = None,
    test_jsonl: Path | None = None,
    white_move2: str = "off",
    half_life_days: float | None = None,
    recency_floor: float = 0.25,
) -> PackedMaia3Dataset:
    """Combine train+val+test for Step 6 release training, enforcing --white-move2 on test and unified recency."""
    target = (white_move2 or "").strip().rstrip("+#")
    test_rows: list[dict] | None = None
    if test_jsonl is not None and test_jsonl.exists():
        test_rows = load_jsonl(test_jsonl)
        if len(test_rows) != len(test_ds):
            raise ValueError(f"Row mismatch: {test_jsonl} has {len(test_rows)} rows vs {len(test_ds)} in cache")

    if target and target.lower() != "off":
        if test_rows is None:
            raise ValueError("--combine-all-splits with --white-move2 requires --test-jsonl to filter test moves")
        keep_mask = _white_move2_keep_mask(test_rows, target)
        dropped = int((~keep_mask).sum())
        test_ds = test_ds.select_mask(keep_mask)
        test_rows = [r for r, k in zip(test_rows, keep_mask) if k]
        print(f"[combine-all-splits white-move2={target}] dropped {dropped:,} off-repertoire test rows ({len(test_ds):,} kept)", flush=True)

    combined = PackedMaia3Dataset.concat([train_ds, val_ds, test_ds])

    # Recompute recency weights across one unified timeline anchored at the newest game
    have_train_dates = train_jsonl is not None and train_jsonl.exists()
    have_val_dates = val_jsonl is not None and val_jsonl.exists()
    if have_train_dates and have_val_dates and test_rows is not None:
        hl = float(half_life_days if half_life_days is not None else 365.0)
        tr_dates = [json.loads(line)["date"] for line in train_jsonl.open("r", encoding="utf-8")]
        va_dates = [json.loads(line)["date"] for line in val_jsonl.open("r", encoding="utf-8")]
        te_dates = [r["date"] for r in test_rows]
        all_dates = tr_dates + va_dates + te_dates
        if len(all_dates) == len(combined):
            dts = [datetime.fromisoformat(s.replace("Z", "+00:00")) for s in all_dates]
            latest_dt = max(dts)
            new_w = np.asarray(
                [max(recency_floor, 0.5 ** (max(0.0, (latest_dt - dt).total_seconds() / 86400.0) / hl)) for dt in dts],
                dtype=np.float32,
            )
            combined = PackedMaia3Dataset(
                tok_bits=combined.tok_bits,
                mask_bits=combined.mask_bits,
                mv_idxs=combined.mv_idxs,
                self_elos=combined.self_elos,
                oppo_elos=combined.oppo_elos,
                weights=new_w,
                token_dim=combined.token_dim,
                bit_dim=combined.bit_dim,
                mask_dim=combined.mask_dim,
                plies=combined.plies,
            )
            print(f"[combine-all-splits] Recomputed unified recency weights (half-life={hl}d, mean={float(new_w.mean()):.3f})", flush=True)
    return combined


ARM_LABELS = {
    "head": "Arm-HeadOnly",
    "lora": "Arm-LoRA",
    "last2": "Arm-Last2Blocks",
    "last4": "Arm-Last4Blocks",
    "full": "Arm-FullLowLR",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cached 3-way Maia-3 sweep and capacity-ladder SFT.")
    parser.add_argument("--mode", choices=["encode", "encode-teacher", "baseline", "head", "lora", "last2", "last4", "full"], required=True)
    parser.add_argument("--arm-name", type=str, default=None, help="Output arm name (defaults to --mode).")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--test-jsonl", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/encoded_cache"))
    parser.add_argument("--train-cache", type=Path, default=None)
    parser.add_argument("--val-cache", type=Path, default=None)
    parser.add_argument("--test-cache", type=Path, default=None)
    parser.add_argument("--generic-cache", type=Path, default=None)
    parser.add_argument("--model", type=str, default="maia3-5m")
    parser.add_argument("--init-checkpoint", type=Path, default=None)
    parser.add_argument("--no-head-init", action="store_true", help="Do not auto-init last2/last4/full from maia3_head_best.pt.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=None, help="Per-run output dir for epoch checkpoints, state.pt, metrics.jsonl.")
    parser.add_argument("--resume", type=Path, default=None, help="Path to state.pt to resume from.")
    parser.add_argument("--run-epochs", type=int, default=None, help="Train at most N epochs in this invocation (for short Colab jobs).")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--full-head-lr", type=float, default=1e-4)
    parser.add_argument("--full-backbone-lr", type=float, default=1.5e-5)
    parser.add_argument("--lora-rank", type=int, default=8, help="LoRA adapter rank when --mode lora.")
    parser.add_argument("--lora-alpha", type=float, default=None, help="LoRA scaling alpha (default: 2 * lora_rank).")
    parser.add_argument("--lora-lr", type=float, default=2e-4, help="Learning rate for LoRA adapter parameters.")
    parser.add_argument("--kl-weight", type=float, default=0.0, help="Forward KL(p_teacher || p_model) regularization weight on openings/all moves.")
    parser.add_argument("--kl-m11-weight", type=float, default=None, help="Optional separate policy KL weight for moves 11+ (ply >= 20) to weight teacher distillation higher post-opening.")
    parser.add_argument("--kl-m11-only", action="store_true", help="Apply policy KL regularization only on moves 11+ (ply >= 20) so openings stay unconstrained.")
    parser.add_argument("--wdl-kl-weight", type=float, default=0.0, help="Auxiliary WDL KL(p_teacher_wdl || p_model_wdl) preservation loss weight.")
    parser.add_argument("--teacher-model", type=str, default=None, help="Frozen teacher model alias for encode-teacher or distillation (e.g. maia3-79m).")
    parser.add_argument("--teacher-checkpoint", type=Path, default=None, help="Optional fine-tuned teacher checkpoint path.")
    parser.add_argument("--teacher-cache", type=Path, default=None, help="Path to precomputed sparse teacher .npz cache.")
    parser.add_argument("--teacher-topk", type=int, default=64, help="Top-K legal moves to store in precomputed teacher cache.")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (effective batch = batch_size * grad_accum).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-train-games", type=int, default=None, help="Train only on newest N games in train split.")
    parser.add_argument("--train-half-life-days", type=float, default=None, help="Recompute recency weights with this half-life.")
    parser.add_argument("--combine-all-splits", action="store_true", help="Train on train+val+test packed caches together (Step 6 release).")
    parser.add_argument("--white-move2", type=str, default="off", help="When used with --combine-all-splits, filter non-matching White moves 1-10 out of test.")
    parser.add_argument("--select-metric", choices=["m11_nll", "nll"], default="m11_nll", help="Validation metric for picking best.pt (default: Round 8 m11_nll with nll tie-break).")
    parser.add_argument("--amp-dtype", choices=["auto", "bf16", "fp16", "none"], default="auto", help="CUDA training precision (auto picks bf16 on Ampere+ else fp16).")
    parser.add_argument("--no-preload-gpu", action="store_true", help="Keep packed dataset in CPU RAM instead of preloading into CUDA VRAM.")
    parser.add_argument("--num-workers", type=int, default=None, help="Deprecated (vectorized PackedBatchLoader needs no worker processes).")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--skip-test-eval", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--mlflow", action="store_true", help="Log run params, epoch curves, and metrics to local MLflow SQLite store.")
    parser.add_argument("--mlflow-uri", type=str, default="sqlite:///artifacts/mlflow.db")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = pick_device(args.device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    amp_dtype = resolve_amp_dtype(device, args.amp_dtype)
    preload_dev = "cuda" if (device == "cuda" and not args.no_preload_gpu) else None

    all_moves = get_all_possible_moves()
    move_to_idx = {m: i for i, m in enumerate(all_moves)}
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)

    spec = resolve_model_spec(args.model)
    cfg = SimpleNamespace()
    apply_model_config(cfg, spec)

    val_cache = args.val_cache or (args.cache_dir / "val_packed.npz")
    test_cache = args.test_cache or (args.cache_dir / "test_packed.npz")
    train_cache = args.train_cache or (args.cache_dir / "train_packed.npz")
    generic_cache = args.generic_cache or (args.cache_dir / "generic_test_preds.npz")

    if args.mode == "encode":
        _load_or_build_cache(val_cache, args.val_jsonl, cfg, move_to_idx, "val")
        if args.test_jsonl.exists():
            _load_or_build_cache(test_cache, args.test_jsonl, cfg, move_to_idx, "test")
        _load_or_build_cache(train_cache, args.train_jsonl, cfg, move_to_idx, "train")
        print("Splits encoded and cached.", flush=True)
        return

    if args.mode == "encode-teacher":
        teacher_alias = args.teacher_model or "maia3-79m"
        out_teacher = args.teacher_cache or (args.cache_dir / f"teacher_{teacher_alias.replace('maia3-', '')}_train.npz")
        train_ds = _load_or_build_cache(train_cache, args.train_jsonl, cfg, move_to_idx, "train")
        if args.combine_all_splits:
            val_ds_t = _load_or_build_cache(val_cache, args.val_jsonl, cfg, move_to_idx, "val")
            test_ds_t = _load_or_build_cache(test_cache, args.test_jsonl, cfg, move_to_idx, "test")
            train_meta_jsonl = args.train_jsonl if args.train_jsonl.exists() else (args.cache_dir / "train_meta.jsonl")
            val_meta_jsonl = args.val_jsonl if args.val_jsonl.exists() else (args.cache_dir / "val_meta.jsonl")
            train_ds = combine_splits_dataset(
                train_ds,
                val_ds_t,
                test_ds_t,
                train_jsonl=train_meta_jsonl,
                val_jsonl=val_meta_jsonl,
                test_jsonl=args.test_jsonl,
                white_move2=args.white_move2,
                half_life_days=args.train_half_life_days,
            )
        teacher_model, _ = load_maia3_model(
            teacher_alias, args.teacher_checkpoint, device, local_files_only=args.local_files_only
        )
        encode_teacher_cache(
            teacher_model,
            train_ds,
            out_teacher,
            device=device,
            batch_size=min(args.batch_size, 128),
            topk=args.teacher_topk,
        )
        return

    val_ds = _load_or_build_cache(val_cache, args.val_jsonl, cfg, move_to_idx, "val")
    unpack_dims = (val_ds.token_dim, val_ds.bit_dim, val_ds.mask_dim)
    val_loader = PackedBatchLoader(val_ds, batch_size=args.batch_size, shuffle=False, preload_device=preload_dev)

    if args.mode == "baseline":
        test_ds = _load_or_build_cache(test_cache, args.test_jsonl, cfg, move_to_idx, "test")
        test_loader = PackedBatchLoader(test_ds, batch_size=args.batch_size, shuffle=False, preload_device=preload_dev)
        base_model, _ = load_maia3_model(args.model, None, device, local_files_only=args.local_files_only)
        best_zs_val, sweep_rows = sweep_zero_shot_baseline(base_model, val_loader, device, unpack_dims=unpack_dims)
        zs_200_val = next(r for r in sweep_rows if r["kind"] == "offset" and r["elo_offset"] == DEFAULT_ELO_OFFSET)
        zs_200_test = evaluate_policy(base_model, test_loader, device, elo_offset=DEFAULT_ELO_OFFSET, unpack_dims=unpack_dims)
        zs_best_test = evaluate_policy(
            base_model,
            test_loader,
            device,
            elo_offset=int(best_zs_val["elo_offset"]),
            fixed_maia_self_elo=best_zs_val["fixed_maia_self_elo"],
            unpack_dims=unpack_dims,
        )
        out = {
            "device": device,
            "model": args.model,
            "zero_shot_200_val": zs_200_val,
            "zero_shot_best_val": best_zs_val,
            "zero_shot_sweep_val": sweep_rows,
            "zero_shot_200_test": zs_200_test,
            "zero_shot_best_test": zs_best_test,
            "run_config": build_run_config(
                data_files={"val_cache": val_cache, "test_cache": test_cache, "test_jsonl": args.test_jsonl},
                seed=args.seed,
                init_checkpoint="base_maia3_5m",
                extra={"mode": "baseline", "model": args.model},
            ),
        }
        out_path = args.artifacts_dir / "eval_baseline.json"
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Baseline (+200) test -> {zs_200_test}", flush=True)
        print(f"Baseline (best on val) test -> {zs_best_test}", flush=True)
        print(f"Wrote {out_path}", flush=True)
        return

    train_ds = _load_or_build_cache(train_cache, args.train_jsonl, cfg, move_to_idx, "train")
    train_meta_jsonl = args.train_jsonl if args.train_jsonl.exists() else (args.cache_dir / "train_meta.jsonl")
    val_meta_jsonl = args.val_jsonl if args.val_jsonl.exists() else (args.cache_dir / "val_meta.jsonl")
    if args.combine_all_splits:
        test_ds = _load_or_build_cache(test_cache, args.test_jsonl, cfg, move_to_idx, "test")
        train_ds = combine_splits_dataset(
            train_ds,
            val_ds,
            test_ds,
            train_jsonl=train_meta_jsonl,
            val_jsonl=val_meta_jsonl,
            test_jsonl=args.test_jsonl,
            white_move2=args.white_move2,
            half_life_days=args.train_half_life_days,
        )
        print(f"Combined train+val+test into {len(train_ds):,} rows", flush=True)
        trained_games = count_trained_games(
            train_meta_jsonl, val_jsonl=val_meta_jsonl, test_jsonl=args.test_jsonl, white_move2=args.white_move2
        )
        skip_val = True
        skip_test = True
    else:
        train_ds = _prepare_train_dataset(
            train_ds,
            train_meta_jsonl,
            max_train_games=args.max_train_games,
            half_life_days=args.train_half_life_days,
        )
        trained_games = count_trained_games(train_meta_jsonl, max_train_games=args.max_train_games)
        skip_val = False
        skip_test = args.skip_test_eval

    teacher_arrays: dict[str, np.ndarray] | None = None
    if args.teacher_cache is not None:
        if not args.teacher_cache.exists():
            raise FileNotFoundError(f"Teacher cache not found: {args.teacher_cache} (run --mode encode-teacher first)")
        with np.load(args.teacher_cache) as tz:
            teacher_arrays = {
                "top_idx": tz["top_idx"],
                "top_probs": tz["top_probs"],
                "wdl_probs": tz["wdl_probs"],
            }
        print(
            f"[teacher-cache] Loaded {args.teacher_cache} ({len(teacher_arrays['top_idx']):,} rows, K={teacher_arrays['top_idx'].shape[1]})",
            flush=True,
        )

    train_loader = PackedBatchLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        preload_device=preload_dev,
        seed=args.seed,
        include_plies=bool(args.kl_m11_only or args.kl_m11_weight is not None),
        teacher_cache=teacher_arrays,
    )

    arm_name = args.arm_name or args.mode
    out_dir = args.out_dir or (args.artifacts_dir / f"run_{arm_name}")
    init_ckpt = args.init_checkpoint

    val_m11_mask: np.ndarray | None = None
    if not skip_val:
        if val_ds.plies is not None and len(val_ds.plies) == len(val_ds):
            val_m11_mask = val_ds.plies >= 20
        elif val_meta_jsonl.exists():
            val_rows_meta = load_jsonl(val_meta_jsonl)
            if len(val_rows_meta) == len(val_ds):
                val_m11_mask = np.array([int(r["ply"]) >= 20 for r in val_rows_meta], dtype=bool)

    amp_label = str(amp_dtype).replace("torch.", "") if amp_dtype is not None else "fp32"
    print(
        f"[{arm_name}] mode={args.mode} model={args.model} device={device} amp={amp_label} data_dev={train_loader.storage_device} "
        f"bs={args.batch_size}x{args.grad_accum} select={args.select_metric} init={init_ckpt or f'base {args.model}'} out_dir={out_dir}",
        flush=True,
    )
    model, _ = load_maia3_model(args.model, init_ckpt, device, local_files_only=args.local_files_only)
    lora_alpha_eff: float | None = None
    if args.mode == "lora":
        lora_alpha_eff = float(args.lora_alpha) if args.lora_alpha is not None else float(2 * args.lora_rank)
        inject_lora_adapters(model, rank=args.lora_rank, alpha=lora_alpha_eff)
        print(f"[{arm_name}] Injected LoRA adapters (rank={args.lora_rank}, alpha={lora_alpha_eff}, lora_lr={args.lora_lr})", flush=True)

    if args.mode == "head":
        head_lr = args.head_lr
        backbone_lr = None
    elif args.mode == "lora":
        head_lr = args.full_head_lr
        backbone_lr = args.lora_lr
    else:
        head_lr = args.full_head_lr
        backbone_lr = args.full_backbone_lr

    ref_model: nn.Module | None = None
    any_kl = args.kl_weight > 0.0 or (args.kl_m11_weight is not None and args.kl_m11_weight > 0.0) or args.wdl_kl_weight > 0.0
    if any_kl and teacher_arrays is None:
        ref_alias = args.teacher_model or args.model
        ref_model, _ = load_maia3_model(ref_alias, args.teacher_checkpoint, device, local_files_only=args.local_files_only)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad = False
        print(
            f"[{arm_name}] Loaded frozen reference model ({ref_alias}) for KL regularization "
            f"(kl_weight={args.kl_weight}, kl_m11_weight={args.kl_m11_weight}, kl_m11_only={args.kl_m11_only}, wdl_kl_weight={args.wdl_kl_weight})",
            flush=True,
        )
    elif any_kl and teacher_arrays is not None:
        print(
            f"[{arm_name}] Using precomputed teacher cache ({args.teacher_model or 'cached_teacher'}) for KL distillation "
            f"(kl_weight={args.kl_weight}, kl_m11_weight={args.kl_m11_weight}, kl_m11_only={args.kl_m11_only}, wdl_kl_weight={args.wdl_kl_weight})",
            flush=True,
        )

    model, train_info, finished = train_arm(
        model,
        train_loader,
        val_loader,
        epochs=args.epochs,
        head_lr=head_lr,
        backbone_lr=backbone_lr,
        weight_decay=args.weight_decay,
        device=device,
        label=ARM_LABELS[args.mode],
        out_dir=out_dir,
        arm_mode=args.mode,
        unpack_dims=unpack_dims,
        num_blocks=getattr(cfg, "num_blocks", 8),
        resume_path=args.resume,
        run_epochs=args.run_epochs,
        skip_val=skip_val,
        val_m11_mask=val_m11_mask,
        amp_dtype=amp_dtype,
        select_metric=args.select_metric,
        init_checkpoint_label=relativize_path_str(init_ckpt) if init_ckpt else None,
        ref_model=ref_model,
        kl_weight=args.kl_weight,
        kl_m11_only=args.kl_m11_only,
        kl_m11_weight=args.kl_m11_weight,
        wdl_kl_weight=args.wdl_kl_weight,
        grad_accum=args.grad_accum,
    )

    if not finished:
        print(f"[{arm_name}] Partial run complete; resume with --resume {out_dir / 'state.pt'}", flush=True)
        return

    best_path = args.artifacts_dir / f"maia3_{arm_name}_best.pt"
    torch.save(extract_merged_state_dict(model), best_path)
    print(f"[{arm_name}] Saved best checkpoint to {best_path}", flush=True)

    run_cfg = build_run_config(
        data_files={
            "train_jsonl": args.train_jsonl,
            "val_jsonl": args.val_jsonl,
            "test_jsonl": args.test_jsonl,
            "train_cache": train_cache,
            "val_cache": val_cache,
            "test_cache": test_cache,
        },
        white_move2=args.white_move2,
        half_life_days=float(args.train_half_life_days) if args.train_half_life_days is not None else 365.0,
        max_train_games=args.max_train_games,
        seed=args.seed,
        weight_decay=args.weight_decay,
        lr_schedule="cosine_warmup5pct_min10pct",
        epochs=args.epochs,
        init_checkpoint=init_ckpt if init_ckpt else f"base_{args.model.replace('-', '_')}",
        extra={
            "mode": args.mode,
            "model": args.model,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum if args.grad_accum > 1 else None,
            "head_lr": head_lr,
            "backbone_lr": backbone_lr,
            "lora_rank": args.lora_rank if args.mode == "lora" else None,
            "lora_alpha": lora_alpha_eff if args.mode == "lora" else None,
            "kl_weight": float(args.kl_weight) if (args.kl_weight > 0.0 or args.kl_m11_weight is not None) else None,
            "kl_m11_weight": float(args.kl_m11_weight) if args.kl_m11_weight is not None else None,
            "kl_m11_only": bool(args.kl_m11_only) if args.kl_weight > 0.0 else None,
            "wdl_kl_weight": float(args.wdl_kl_weight) if args.wdl_kl_weight > 0.0 else None,
            "teacher_model": args.teacher_model,
            "teacher_cache": relativize_path_str(args.teacher_cache) if args.teacher_cache else None,
            "select_metric": args.select_metric,
            "combine_all_splits": bool(args.combine_all_splits),
            "trained_games": trained_games,
        },
    )
    (out_dir / "run_config.json").write_text(json.dumps(run_cfg, indent=2) + "\n", encoding="utf-8")
    full_train_info = {
        "mode": args.mode,
        "device": device,
        "batch_size": args.batch_size,
        "head_lr": head_lr,
        "backbone_lr": backbone_lr,
        "lora_rank": args.lora_rank if args.mode == "lora" else None,
        "lora_alpha": lora_alpha_eff if args.mode == "lora" else None,
        "kl_weight": float(args.kl_weight),
        "kl_m11_weight": float(args.kl_m11_weight) if args.kl_m11_weight is not None else None,
        "kl_m11_only": bool(args.kl_m11_only),
        "wdl_kl_weight": float(args.wdl_kl_weight),
        "teacher_model": args.teacher_model,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "lr_schedule": "cosine_warmup5pct_min10pct",
        "run_config": run_cfg,
        **train_info,
    }
    (out_dir / "train_info.json").write_text(json.dumps(full_train_info, indent=2) + "\n", encoding="utf-8")

    if args.mlflow:
        from pipeline.mlflow_sync import OptionalMlflowLogger

        with OptionalMlflowLogger(
            enabled=True,
            experiment="chess-policy-sft",
            run_name=arm_name,
            tracking_uri=args.mlflow_uri,
            tags={"registry_run_id": arm_name, "kind": "sft_policy", "source": "live_train"},
        ) as ml_log:
            ml_log.log_params(run_cfg)
            for ep_rec in full_train_info.get("epochs") or []:
                step = int(ep_rec.get("epoch", 0))
                if isinstance(ep_rec.get("val"), dict):
                    ml_log.log_metrics(ep_rec["val"], step=step, prefix="epoch.val")
            if isinstance(full_train_info.get("best_val"), dict):
                ml_log.log_metrics(full_train_info["best_val"], prefix="val")

    if skip_test:
        return

    from pipeline.eval_suite import evaluate_arm_report

    eval_out = args.artifacts_dir / f"eval_{arm_name}.json"
    report = evaluate_arm_report(
        arm_name=arm_name,
        checkpoint_path=best_path,
        test_jsonl=args.test_jsonl,
        test_cache=test_cache,
        generic_cache=generic_cache,
        out_json=eval_out,
        model_alias=args.model,
        device=device,
        batch_size=args.batch_size,
        local_files_only=args.local_files_only,
        train_jsonl=args.train_jsonl,
        preserve_train_info=False,
    )
    report["run_config"] = run_cfg
    report["train_info"] = full_train_info
    eval_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"eval_{arm_name}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{arm_name}] Wrote unified eval report to {eval_out}", flush=True)


if __name__ == "__main__":
    main()
