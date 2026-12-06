#!/usr/bin/env python3
"""Local Colab job watcher: polls log + output directory every N seconds and downloads new/updated files."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def _colab_exec(session: str, code: str) -> str:
    proc = subprocess.run(
        ["colab", "exec", "-s", session],
        input=code,
        text=True,
        capture_output=True,
        timeout=90,
    )
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"colab exec failed ({proc.returncode}): {msg}")
    return proc.stdout


def _colab_download(session: str, remote_path: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["colab", "download", "-s", session, remote_path, str(local_path)],
        text=True,
        capture_output=True,
        timeout=300,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"colab download {remote_path} failed ({proc.returncode}): {proc.stderr.strip()}")


def _poll_once(
    session: str,
    remote_dir: str,
    log_path: str,
    rc_path: str,
    tail_lines: int,
) -> tuple[str | None, list[tuple[str, int, int]], list[str]]:
    probe_code = f"""
import os, json
remote_dir = {remote_dir!r}
log_path = {log_path!r}
rc_path = {rc_path!r}
files = []
if os.path.isdir(remote_dir):
    for name in sorted(os.listdir(remote_dir)):
        fp = os.path.join(remote_dir, name)
        if os.path.isfile(fp):
            st = os.stat(fp)
            files.append([name, int(st.st_size), int(st.st_mtime)])
rc = None
if os.path.isfile(rc_path):
    with open(rc_path, "r", encoding="utf-8", errors="replace") as f:
        rc = f.read().strip()
tail = []
if os.path.isfile(log_path):
    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        tail = f.read().splitlines()[-{tail_lines}:]
print("__WATCH_JSON__" + json.dumps({{"rc": rc, "files": files, "tail": tail}}))
""".strip()
    out = _colab_exec(session, probe_code)
    for line in out.splitlines():
        if line.startswith("__WATCH_JSON__"):
            payload = json.loads(line[len("__WATCH_JSON__") :])
            files = [(str(n), int(s), int(m)) for n, s, m in payload["files"]]
            return payload["rc"], files, list(payload["tail"])
    raise RuntimeError(f"Unexpected probe output:\n{out}")


def watch_session(
    *,
    session: str,
    remote_dir: str,
    local_dir: Path,
    log_path: str | None = None,
    rc_path: str | None = None,
    interval: int = 60,
    tail_lines: int = 12,
    skip_files: set[str] | None = None,
) -> int:
    remote_dir = remote_dir.rstrip("/")
    log_file = log_path or f"{remote_dir}/run.log"
    rc_file = rc_path or f"{remote_dir}/run.rc"
    state_file = local_dir / ".watch_state.json"
    local_dir.mkdir(parents=True, exist_ok=True)
    fetched: dict[str, list[int]] = json.loads(state_file.read_text()) if state_file.exists() else {}
    skip = skip_files or set()

    consec_errors = 0
    while True:
        try:
            rc_str, files, tail = _poll_once(session, remote_dir, log_file, rc_file, tail_lines)
            consec_errors = 0
        except Exception as exc:
            consec_errors += 1
            print(f"[{time.strftime('%H:%M:%S')}] poll error ({consec_errors}/3): {exc}", flush=True)
            if "not found" in str(exc).lower() or consec_errors >= 3:
                raise
            time.sleep(min(interval, 15))
            continue
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] remote_dir={remote_dir} rc={rc_str} files={len(files)}", flush=True)
        for line in tail:
            print(f"  | {line}", flush=True)

        for name, size, mtime in files:
            if name in skip:
                continue
            local_fp = local_dir / name
            prev = fetched.get(name)
            if prev == [size, mtime] and local_fp.exists() and local_fp.stat().st_size == size:
                continue
            remote_fp = f"{remote_dir}/{name}"
            print(f"  -> downloading {remote_fp} ({size:,} bytes)...", flush=True)
            _colab_download(session, remote_fp, local_fp)
            fetched[name] = [size, mtime]
            state_file.write_text(json.dumps(fetched, indent=2) + "\n", encoding="utf-8")

        if rc_str is not None:
            rc = int(rc_str) if rc_str.lstrip("-").isdigit() else 1
            print(f"[{ts}] Remote job finished with rc={rc}.", flush=True)
            for mf in sorted(local_dir.glob("eval_*.json")):
                print(f"  eval file: {mf}", flush=True)
            metrics_fp = local_dir / "metrics.jsonl"
            if metrics_fp.exists():
                print("  metrics.jsonl:", flush=True)
                for ml in metrics_fp.read_text().splitlines()[-5:]:
                    print(f"    {ml}", flush=True)
            return rc

        time.sleep(interval)


def main() -> None:
    parser = argparse.ArgumentParser(description="Poll a Colab output directory and sync artifacts locally.")
    parser.add_argument("-s", "--session", required=True, help="Colab session name")
    parser.add_argument("--remote-dir", required=True, help="Remote output directory on Colab VM")
    parser.add_argument("--local-dir", type=Path, required=True, help="Local destination directory")
    parser.add_argument("--log-path", default=None, help="Remote log file (default: <remote-dir>/run.log)")
    parser.add_argument("--rc-path", default=None, help="Remote exit-code file (default: <remote-dir>/run.rc)")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds")
    parser.add_argument("--tail-lines", type=int, default=12)
    args = parser.parse_args()
    sys.exit(
        watch_session(
            session=args.session,
            remote_dir=args.remote_dir,
            local_dir=args.local_dir,
            log_path=args.log_path,
            rc_path=args.rc_path,
            interval=args.interval,
            tail_lines=args.tail_lines,
        )
    )


if __name__ == "__main__":
    main()
