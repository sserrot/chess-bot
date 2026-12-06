#!/usr/bin/env python3
"""Phase 1: Export standard Chess.com blitz PGNs and PubAPI JSON metadata."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_USERNAME = "your_username"
DEFAULT_EMAIL = ""


def build_headers(email: str = "") -> dict[str, str]:
    """Build HTTP headers with a custom User-Agent (contact email optional)."""
    ua = "Maia3BlitzClone/1.0"
    if email.strip():
        ua = f"{ua} (contact: {email.strip()})"
    return {"User-Agent": ua}


def fetch_json(url: str, headers: dict[str, str], retries: int = 4) -> dict:
    """Fetch JSON from Chess.com API with exponential backoff on HTTP 429."""
    req = urllib.request.Request(url, headers=headers)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < retries - 1:
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else float(2**attempt)
                time.sleep(wait)
                continue
            raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
        except urllib.error.URLError as exc:
            if attempt < retries - 1:
                time.sleep(float(2**attempt))
                continue
            raise RuntimeError(f"Network error fetching {url}: {exc.reason}") from exc
    raise RuntimeError(f"Failed to fetch {url} after {retries} retries.")


def extract_pgn_usernames(pgns: list[str], target_username: str) -> set[str]:
    """Return exact username capitalizations found in White/Black PGN tags."""
    pattern = re.compile(r'^\[(?:White|Black)\s+"([^"]+)"\]$', re.MULTILINE)
    target_lower = target_username.lower()
    return {name for pgn in pgns for name in pattern.findall(pgn) if name.lower() == target_lower}


def export_blitz_archive(
    username: str,
    email: str,
    output_pgn: Path,
    output_meta: Path | None = None,
    delay: float = 0.2,
) -> int:
    """Download all standard blitz games, deduplicate by uuid/url, sort by end_time, and save PGN + JSONL."""
    headers = build_headers(email)
    archives_url = f"https://api.chess.com/pub/player/{username.lower()}/games/archives"
    archives = fetch_json(archives_url, headers).get("archives", [])
    print(f"Found {len(archives)} monthly archives for '{username}'.")

    seen_ids: set[str] = set()
    records: list[tuple[int, str, dict]] = []

    for idx, url in enumerate(archives, 1):
        data = fetch_json(url, headers)
        for game in data.get("games", []):
            if game.get("time_class") != "blitz" or game.get("rules") != "chess" or not game.get("pgn"):
                continue
            gid = str(game.get("uuid") or game.get("url") or "")
            if gid and gid in seen_ids:
                continue
            if gid:
                seen_ids.add(gid)

            meta = {
                "uuid": game.get("uuid"),
                "url": game.get("url"),
                "end_time": int(game.get("end_time", 0) or 0),
                "rated": bool(game.get("rated", True)),
                "time_control": game.get("time_control", ""),
                "time_class": game.get("time_class", ""),
                "rules": game.get("rules", ""),
                "eco": game.get("eco", ""),
                "accuracies": game.get("accuracies"),
                "white": game.get("white", {}),
                "black": game.get("black", {}),
            }
            records.append((meta["end_time"], game["pgn"].strip(), meta))
        if idx % 10 == 0 or idx == len(archives):
            print(f"[{idx}/{len(archives)}] Deduplicated blitz games: {len(records)}")
        if idx < len(archives) and delay > 0:
            time.sleep(delay)

    records.sort(key=lambda r: (r[0], r[2].get("url") or ""))
    pgns = [r[1] for r in records]

    output_pgn.parent.mkdir(parents=True, exist_ok=True)
    output_pgn.write_text("\n\n".join(pgns) + ("\n" if pgns else ""), encoding="utf-8")

    if output_meta is not None:
        output_meta.parent.mkdir(parents=True, exist_ok=True)
        with output_meta.open("w", encoding="utf-8") as f:
            for _, _, meta in records:
                f.write(json.dumps(meta) + "\n")

    names = extract_pgn_usernames(pgns, username)
    print(f"Saved {len(pgns)} games to {output_pgn}" + (f" and {output_meta}" if output_meta else ""))
    print(f"PGN username(s): {sorted(names)}")
    return len(pgns)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export standard Chess.com blitz PGNs + metadata JSONL.")
    parser.add_argument("-u", "--username", default=DEFAULT_USERNAME)
    parser.add_argument("-e", "--email", default=DEFAULT_EMAIL)
    parser.add_argument("-o", "--output", type=Path, default=Path("data/raw_blitz.pgn"))
    parser.add_argument("-m", "--meta-output", type=Path, default=Path("data/raw_blitz_meta.jsonl"))
    parser.add_argument("--delay", type=float, default=0.2)
    args = parser.parse_args()
    export_blitz_archive(args.username, args.email, args.output, args.meta_output, delay=args.delay)


if __name__ == "__main__":
    main()
