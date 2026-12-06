"""Unit tests for the --white-move2 opening filter in pipeline/02_prepare_dataset.py."""

import importlib.util
import json
from pathlib import Path


def _load_prep():
    spec = importlib.util.spec_from_file_location("prep", Path("pipeline/02_prepare_dataset.py"))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _make_pgn(white: str, black: str, date: str, moves: list[str]) -> str:
    move_tokens = []
    for idx in range(0, len(moves), 2):
        mnum = idx // 2 + 1
        w = moves[idx]
        if idx + 1 < len(moves):
            b = moves[idx + 1]
            move_tokens.append(f"{mnum}. {w} {b}")
        else:
            move_tokens.append(f"{mnum}. {w}")
    return (
        f'[Event "Live Chess"]\n'
        f'[UTCDate "{date}"]\n'
        f'[UTCTime "12:00:00"]\n'
        f'[White "{white}"]\n'
        f'[Black "{black}"]\n'
        f'[WhiteElo "1500"]\n'
        f'[BlackElo "1500"]\n'
        f'[TimeControl "180"]\n'
        f'[Result "1/2-1/2"]\n\n'
        + " ".join(move_tokens)
        + " 1/2-1/2\n"
    )


# 12 full moves (24 plies: plies 0..23)
NC3_MOVES = [
    "e4", "e5",
    "Nc3", "Nf6",
    "Bc4", "Bc5",
    "d3", "d6",
    "f4", "Nc6",
    "Nf3", "Bg4",
    "h3", "Bxf3",
    "Qxf3", "Nd4",
    "Qg3", "Qe7",
    "fxe5", "dxe5",
    "Bb3", "Nxb3",
    "axb3", "O-O",
]

D4_MOVES = [
    "d4", "d5",
    "c4", "e6",
    "Nc3", "Nf6",
    "Bg5", "Be7",
    "e3", "O-O",
    "Nf3", "h6",
    "Bh4", "b6",
    "cxd5", "Nxd5",
    "Bxe7", "Qxe7",
    "Nxd5", "exd5",
    "Rc1", "Be6",
    "Qa4", "c5",
]


def test_white_move2_nc3_filter(tmp_path: Path):
    prep = _load_prep()
    pgn_path = tmp_path / "games.pgn"
    pgns = [
        # Train: 1 Nc3 game (kept whole), 1 d4 game (loses moves 1-10), 1 Black game (kept whole)
        _make_pgn("test_player", "opp1", "2024.01.01", NC3_MOVES),
        _make_pgn("test_player", "opp2", "2024.01.02", D4_MOVES),
        _make_pgn("opp3", "test_player", "2024.01.03", D4_MOVES),
        # Val: 1 d4 game (loses moves 1-10)
        _make_pgn("test_player", "opp4", "2024.01.04", D4_MOVES),
        # Test: 1 d4 game (must stay untouched by filter)
        _make_pgn("test_player", "opp5", "2024.01.05", D4_MOVES),
    ]
    pgn_path.write_text("\n".join(pgns), encoding="utf-8")

    out_dir = tmp_path / "out"
    summary = prep.prepare_dataset(
        pgn_path,
        player_name="test_player",
        out_dir=out_dir,
        val_games=1,
        test_games=1,
        white_move2="Nc3",
    )

    train_rows = [json.loads(line) for line in (out_dir / "train.jsonl").read_text().splitlines()]
    val_rows = [json.loads(line) for line in (out_dir / "val.jsonl").read_text().splitlines()]
    test_rows = [json.loads(line) for line in (out_dir / "test.jsonl").read_text().splitlines()]

    # Train game 0 (Nc3): all 12 White moves kept (plies 0, 2, ..., 22)
    g0_plies = [r["ply"] for r in train_rows if r["game_idx"] == 0]
    assert g0_plies == list(range(0, 24, 2))

    # Train game 1 (d4): moves 1-10 (plies 0..18) dropped; moves 11-12 (plies 20, 22) kept
    g1_plies = [r["ply"] for r in train_rows if r["game_idx"] == 1]
    assert g1_plies == [20, 22]

    # Train game 2 (Black): all 12 Black moves kept (plies 1, 3, ..., 23)
    g2_plies = [r["ply"] for r in train_rows if r["game_idx"] == 2]
    assert g2_plies == list(range(1, 24, 2))

    # Val game 3 (d4): only plies 20, 22 kept
    assert [r["ply"] for r in val_rows] == [20, 22]

    # Test game 4 (d4): untouched -> all 12 White moves kept
    assert [r["ply"] for r in test_rows] == list(range(0, 24, 2))

    # Summary reports removed counts accurately (10 moves from train d4 + 10 from val d4 = 20)
    assert summary["white_move2"] == "Nc3"
    assert summary["white_move2_games_trimmed"] == 2
    assert summary["white_move2_games_removed"] == 0
    assert summary["white_move2_moves_removed"] == 20


def test_drop_newest_games_rolling_window(tmp_path: Path):
    prep = _load_prep()
    pgn_path = tmp_path / "games.pgn"
    pgns = [
        _make_pgn("test_player", f"opp{i}", f"2024.01.0{i + 1}", NC3_MOVES)
        for i in range(6)
    ]
    pgn_path.write_text("\n".join(pgns), encoding="utf-8")

    out_dir = tmp_path / "rolling"
    summary = prep.prepare_dataset(
        pgn_path,
        player_name="test_player",
        out_dir=out_dir,
        val_games=1,
        test_games=1,
        drop_newest_games=2,
    )
    assert summary["games_total"] == 4
    assert summary["drop_newest_games"] == 2
    assert summary["train_games"] == 2
    assert summary["min_test_date"] == "2024-01-04T12:00:00Z"
