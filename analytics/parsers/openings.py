"""Normalize Chess.com ECO codes and ECOUrl slugs into (opening_family, opening_variation)."""

from __future__ import annotations

import re

MOVE_TOKEN_RE = re.compile(r"^\d+\.")


def parse_opening_slug(eco: str, eco_url: str) -> tuple[str, str]:
    """Parse ECO + Chess.com ECOUrl into (opening_family, opening_variation)."""
    eco_clean = (eco or "").strip()
    url = (eco_url or "").strip()
    if "/openings/" not in url:
        label = eco_clean or "Unknown"
        return label, label

    slug = url.split("/openings/", 1)[1].split("?", 1)[0]
    raw_words = [w for w in slug.split("-") if w]

    # Strip move notation suffix like "1.e4" or "2...g6"
    clean_words: list[str] = []
    for w in raw_words:
        if MOVE_TOKEN_RE.match(w) or "..." in w:
            break
        clean_words.append(w)

    if not clean_words:
        clean_words = raw_words[:3]

    full_name = " ".join(clean_words).strip()
    # Extract broad family cleanly around common Chess.com delimiters
    if "Defense" in clean_words:
        idx = clean_words.index("Defense")
        family = " ".join(clean_words[: idx + 1])
    elif "Gambit" in clean_words and clean_words.index("Gambit") <= 2:
        idx = clean_words.index("Gambit")
        family = " ".join(clean_words[: idx + 1])
    elif "Opening" in clean_words:
        idx = clean_words.index("Opening")
        family = " ".join(clean_words[: idx + 1])
    elif "Game" in clean_words:
        idx = clean_words.index("Game")
        family = " ".join(clean_words[: idx + 1])
    elif "Attack" in clean_words:
        idx = clean_words.index("Attack")
        family = " ".join(clean_words[: idx + 1])
    elif "System" in clean_words:
        idx = clean_words.index("System")
        family = " ".join(clean_words[: idx + 1])
    else:
        family = " ".join(clean_words[:2])

    family = family.strip() or (eco_clean or "Unknown")
    variation = f"{eco_clean}: {full_name}" if eco_clean and full_name else (full_name or family)
    return family, variation
