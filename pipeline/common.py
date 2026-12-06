"""Shared constants and helpers across training, evaluation, and ONNX export (single source of truth)."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

DEFAULT_ELO_OFFSET = 200
MAX_MAIA_ELO = 5000
REPO_ROOT = Path(__file__).resolve().parent.parent


def to_maia_elo(chesscom_elo: int, offset: int = DEFAULT_ELO_OFFSET) -> int:
    """Convert raw Chess.com blitz Elo into Maia-3's Lichess-aligned Elo scale."""
    return max(0, min(MAX_MAIA_ELO, int(chesscom_elo) + int(offset)))


def relativize_path_str(val: str | Path | None) -> str | None:
    """Normalize repo paths to relative POSIX strings so absolute host paths never enter tracked outputs."""
    if val is None:
        return None
    s = str(val)
    if not s:
        return s
    try:
        p = Path(s)
        if p.is_absolute():
            rel = p.resolve().relative_to(REPO_ROOT)
            return rel.as_posix()
        return p.as_posix()
    except Exception:
        # Non-repo path or plain CLI token (e.g. flags, numbers, names)
        return s.replace("\\", "/")


@lru_cache(maxsize=64)
def sha256_file(path_str: str) -> str | None:
    """Return full lowercase SHA-256 hex digest of a file, or None if missing."""
    p = Path(path_str)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def get_git_info() -> dict[str, Any]:
    """Return current git HEAD commit hash and working-tree dirty flag."""
    commit: str | None = None
    dirty: bool | None = None
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if r.returncode == 0:
            commit = r.stdout.strip()
        s = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if s.returncode == 0:
            dirty = bool(s.stdout.strip())
    except Exception:
        pass
    return {"git_commit": commit, "git_dirty": dirty}


def sanitize_argv(argv: list[str] | None = None) -> list[str]:
    """Convert CLI argv tokens to safe repo-relative POSIX strings."""
    raw = list(sys.argv if argv is None else argv)
    out: list[str] = []
    for i, tok in enumerate(raw):
        if i == 0:
            out.append(relativize_path_str(tok) or tok)
            continue
        p = Path(tok)
        if p.is_absolute():
            try:
                out.append(p.resolve().relative_to(REPO_ROOT).as_posix())
            except Exception:
                out.append(p.name)
        else:
            out.append(tok.replace("\\", "/"))
    return out


def build_run_config(
    *,
    data_files: dict[str, Path | str | None] | None = None,
    white_move2: str | None = None,
    half_life_days: float | None = None,
    max_train_games: int | None = None,
    seed: int | None = None,
    weight_decay: float | None = None,
    lr_schedule: str | None = None,
    epochs: int | None = None,
    init_checkpoint: Path | str | None = None,
    argv: list[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build standardized run_config metadata block (Round 9 Step 8a)."""
    git_info = get_git_info()
    hashes: dict[str, str] = {}
    if data_files:
        for label, fp in sorted(data_files.items()):
            if fp is None:
                continue
            p = Path(fp)
            digest = sha256_file(str(p.resolve())) if p.is_file() else None
            if digest is not None:
                hashes[label] = digest
    cfg: dict[str, Any] = {
        "git_commit": git_info["git_commit"],
        "git_dirty": git_info["git_dirty"],
        "command": sanitize_argv(argv),
        "data_sha256": hashes,
        "white_move2": white_move2,
        "half_life_days": half_life_days,
        "max_train_games": max_train_games,
        "seed": seed,
        "weight_decay": weight_decay,
        "lr_schedule": lr_schedule,
        "epochs": epochs,
        "init_checkpoint": relativize_path_str(init_checkpoint),
    }
    if extra:
        for k, v in extra.items():
            cfg[k] = relativize_path_str(v) if isinstance(v, Path) else v
    return cfg
