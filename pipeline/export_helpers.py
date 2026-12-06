"""Shared Maia-3 model + ThinkTimeMLP loaders used by export and evaluation scripts."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import chess
import numpy as np
import torch
import torch.nn as nn
from maia3.dataset import tokenize_board
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves

from pipeline.common import DEFAULT_ELO_OFFSET

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


class Maia3ExportEngine:
    """Loads a personalized Maia-3 checkpoint and exposes board replay + move vocabulary."""

    def __init__(
        self,
        model_alias: str = "maia3-5m",
        checkpoint_path: str | Path | None = None,
        device: str = "cpu",
        elo_offset: int = DEFAULT_ELO_OFFSET,
    ):
        self.model_alias = model_alias
        self.device = device
        self.elo_offset = elo_offset

        spec = resolve_model_spec(model_alias)
        self.cfg = SimpleNamespace()
        apply_model_config(self.cfg, spec)

        if checkpoint_path and Path(checkpoint_path).expanduser().exists():
            ckpt_resolved = str(Path(checkpoint_path).expanduser().resolve())
            self.using_personal_checkpoint = True
        else:
            self.using_personal_checkpoint = False
            try:
                ckpt_resolved = resolve_checkpoint_path(spec, local_files_only=True)
            except Exception:
                ckpt_resolved = resolve_checkpoint_path(spec, local_files_only=False)

        self.checkpoint_label = ckpt_resolved
        self.model = MAIA3Model(self.cfg).to(self.device)
        ckpt = torch.load(ckpt_resolved, map_location=self.device, weights_only=True)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        renamed = {k.replace("smolgen", "gab"): v for k, v in sd.items()}
        self.model.load_state_dict(renamed, strict=True)
        self.model.eval()

        self.all_moves = get_all_possible_moves()
        self.move_to_idx = {m: i for i, m in enumerate(self.all_moves)}
        self.idx_to_move = {i: m for m, i in self.move_to_idx.items()}

    def replay_board(self, uci_moves: list[str]) -> tuple[chess.Board, deque[torch.Tensor], chess.Square | None]:
        """Replay UCI moves from startpos, building Maia-3's 8-ply board history."""
        board = chess.Board()
        history: deque[torch.Tensor] = deque(maxlen=self.cfg.history)
        history.append(tokenize_board(board))
        last_to_sq: chess.Square | None = None

        for uci in uci_moves:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise LookupError(f"Illegal move in sequence: {uci}")
            last_to_sq = move.to_square
            board.push(move)
            history.append(tokenize_board(board))

        return board, history, last_to_sq


class ThinkTimeMLP(nn.Module):
    """Mirrors pipeline/04_train_think_time.py ThinkTimeMLP (supports K=1 legacy and K>=2 MDN)."""

    def __init__(self, in_dim: int, num_components: int = 3):
        super().__init__()
        self.num_components = int(num_components)
        out_dim = 3 if self.num_components == 1 else (3 * self.num_components + 1)
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, out_dim),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(x)
        k = self.num_components
        if k == 1:
            mix_logits = torch.zeros((out.size(0), 1), device=out.device, dtype=out.dtype)
            mus = out[:, 0:1]
            log_sigmas = torch.clamp(out[:, 1:2], -2.5, 1.5)
            premove_logit = out[:, 2]
            return mix_logits, mus, log_sigmas, premove_logit
        mix_logits = out[:, :k]
        mus = out[:, k : 2 * k]
        log_sigmas = torch.clamp(out[:, 2 * k : 3 * k], -2.5, 1.5)
        premove_logit = out[:, 3 * k]
        return mix_logits, mus, log_sigmas, premove_logit


class ThinkTimeGRU(nn.Module):
    """Stateful Causal GRU + Residual Skip + K-component Log-Normal MDN + Premove head (v3)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, num_components: int = 3, dropout: float = 0.15):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_components = int(num_components)
        out_dim = 3 if self.num_components == 1 else (3 * self.num_components + 1)

        self.in_linear = nn.Linear(in_dim, hidden_dim)
        self.in_norm = nn.LayerNorm(hidden_dim)
        self.act = nn.SiLU()
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head_linear1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.head_norm1 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head_linear2 = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        x: torch.Tensor,
        h0: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Accepts [B, T, F] (sequences) or [B, F] (single-step convenience)
        squeeze_t = x.ndim == 2
        if squeeze_t:
            x = x.unsqueeze(1)
        u = self.act(self.in_norm(self.in_linear(x)))
        h_seq, h_n = self.gru(u, h0)
        cat = torch.cat([u, h_seq], dim=-1)
        z = self.dropout(self.act(self.head_norm1(self.head_linear1(cat))))
        out = self.head_linear2(z)
        if squeeze_t:
            out = out.squeeze(1)
        k = self.num_components
        if k == 1:
            mix_logits = torch.zeros((*out.shape[:-1], 1), device=out.device, dtype=out.dtype)
            mus = out[..., 0:1]
            log_sigmas = torch.clamp(out[..., 1:2], -2.5, 1.5)
            premove_logit = out[..., 2]
            return mix_logits, mus, log_sigmas, premove_logit, h_n
        mix_logits = out[..., :k]
        mus = out[..., k : 2 * k]
        log_sigmas = torch.clamp(out[..., 2 * k : 3 * k], -2.5, 1.5)
        premove_logit = out[..., 3 * k]
        return mix_logits, mus, log_sigmas, premove_logit, h_n


class TimingAssets:
    """Loads calibrated profile + ThinkTimeMLP/ThinkTimeGRU weights for export, parity fixtures, and timed rollouts."""

    def __init__(
        self,
        think_model_path: str | Path | None = None,
        profile_path: str | Path | None = None,
    ):
        self.profile: dict = {}
        if profile_path and Path(profile_path).expanduser().exists():
            self.profile = json.loads(Path(profile_path).expanduser().read_text(encoding="utf-8"))

        self.arch: str = "mlp"
        self.version: int = 1
        self.hidden_dim: int = 0
        self.mlp: ThinkTimeMLP | None = None
        self.gru: ThinkTimeGRU | None = None
        self.num_components: int = 1
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.log_eps: float = 0.05
        self.sigma_clip: float = 2.0
        self.allow_move1_premove: bool = False
        self.feature_names: list[str] | None = None

        if think_model_path and Path(think_model_path).expanduser().exists():
            ckpt = torch.load(Path(think_model_path).expanduser(), map_location="cpu", weights_only=True)
            mean = np.asarray(ckpt["mean"], dtype=np.float32)
            std = np.asarray(ckpt["std"], dtype=np.float32)
            self.mean = mean
            self.std = np.where(std < 1e-6, 1.0, std)
            self.log_eps = float(ckpt.get("log_eps", 0.05))
            self.num_components = int(ckpt.get("num_components", 1))
            self.version = int(ckpt.get("version", 2 if self.num_components > 1 else 1))
            self.arch = str(ckpt.get("arch", "mlp"))
            self.sigma_clip = float(ckpt.get("sigma_clip", 2.5 if self.arch == "gru" else 2.0))
            self.allow_move1_premove = bool(ckpt.get("allow_move1_premove", self.arch == "gru"))
            self.feature_names = list(ckpt["feature_names"]) if "feature_names" in ckpt else None
            if self.arch == "gru":
                self.hidden_dim = int(ckpt.get("hidden_dim", 64))
                self.gru = ThinkTimeGRU(len(mean), hidden_dim=self.hidden_dim, num_components=self.num_components)
                self.gru.load_state_dict(ckpt["state_dict"], strict=True)
                self.gru.eval()
            else:
                self.mlp = ThinkTimeMLP(len(mean), num_components=self.num_components)
                self.mlp.load_state_dict(ckpt["state_dict"], strict=True)
                self.mlp.eval()

    def init_game_state(self) -> dict | None:
        if self.arch == "gru":
            return {"h": torch.zeros((1, 1, self.hidden_dim), dtype=torch.float32)}
        return None

    @torch.no_grad()
    def step_model(
        self,
        features: list[float],
        state: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        assert self.mean is not None and self.std is not None
        x_np = (np.asarray(features[: len(self.mean)], dtype=np.float32) - self.mean) / self.std
        if self.arch == "gru":
            assert self.gru is not None
            h_prev = state["h"] if (state is not None and state.get("h") is not None) else None
            ml, mu, ls, pm_l, h_next = self.gru(torch.from_numpy(x_np).view(1, 1, -1), h_prev)
            if state is not None:
                state["h"] = h_next
            return ml[0, 0], mu[0, 0], ls[0, 0], pm_l[0, 0], h_next
        assert self.mlp is not None
        ml, mu, ls, pm_l = self.mlp(torch.from_numpy(x_np).unsqueeze(0))
        return ml[0], mu[0], ls[0], pm_l[0], None

    @torch.no_grad()
    def sample_think_ms(
        self,
        features: list[float],
        ply: int,
        clk_ms: float,
        rng: np.random.Generator,
        *,
        allow_flagging: bool = True,
        state: dict | None = None,
    ) -> tuple[float, bool]:
        """Runtime-faithful MDN/GRU think-time sampler matching frontend/src/engine/timing.ts."""
        mix_logits, mus, log_sigmas, pm_logit, _ = self.step_model(features, state=state)
        pm_p = float(torch.sigmoid(pm_logit).item())
        can_pm = True if self.allow_move1_premove else (ply >= 2)
        if can_pm and rng.random() < pm_p:
            raw_ms = float(rng.integers(80, 151))
            is_pm = True
        else:
            pi = torch.softmax(mix_logits, dim=-1).numpy()
            k = int(rng.choice(len(pi), p=pi)) if len(pi) > 1 else 0
            mu_v = float(mus[k].item())
            sig_v = float(np.exp(float(log_sigmas[k].item())))
            z = float(
                np.clip(
                    mu_v + sig_v * rng.standard_normal(),
                    mu_v - self.sigma_clip * sig_v,
                    mu_v + self.sigma_clip * sig_v,
                )
            )
            raw_ms = max(0.1, float(np.exp(z)) - self.log_eps) * 1000.0
            is_pm = False
        max_cap = max(150.0, float(int(0.35 * max(0.0, clk_ms))))
        if allow_flagging and clk_ms < 2500.0:
            think_ms = max(100.0, raw_ms)
        else:
            think_ms = max(100.0, min(max_cap, raw_ms))
        return think_ms, is_pm

    def scale_for_time_trouble(
        self,
        raw_self_elo: int,
        temperature: float,
        bot_clock_ms: int,
        enabled: bool = True,
    ) -> tuple[int, float]:
        if not enabled:
            return raw_self_elo, temperature
        clk_sec = bot_clock_ms / 1000.0
        for bucket in self.profile.get("clock_buckets", []):
            if float(bucket["min_clk_sec"]) < clk_sec <= float(bucket["max_clk_sec"]):
                eff_elo = max(400, min(2800, int(raw_self_elo + int(bucket.get("elo_delta", 0)))))
                eff_temp = max(0.0, min(2.0, float(temperature + float(bucket.get("temp_delta", 0.0)))))
                return eff_elo, eff_temp
        return raw_self_elo, temperature
