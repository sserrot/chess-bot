"""Per-game style features for the player and (as a same-rating control group) their opponents."""
import os
import io, json, re, sys
from multiprocessing import Pool
from pathlib import Path

import chess, chess.pgn

REPO = Path(os.environ.get("CHESS_REPO") or Path(__file__).resolve().parents[2])
PGN = REPO / "data/raw_blitz.pgn"
ME = os.environ.get("CHESS_PLAYER", "").lower()
if not ME:
    sys.exit("Set CHESS_PLAYER to the Chess.com username whose games are being analysed.")
VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PT = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K"}


def side_stats():
    return {"moves": 0, "capt": 0, "check": 0, "castle_ply": None, "castle_side": None,
            "BxN": 0, "NxB": 0, "q_first_ply": None, "h_push_20": 0, "piece": {k: 0 for k in "PNBRQK"},
            "piece_mid": {k: 0 for k in "PNBRQK"}, "pawn_capt_toward_center": 0, "retreats": 0,
            "sac": 0, "promo": 0}


def one(text):
    g = chess.pgn.read_game(io.StringIO(text))
    if g is None:
        return None
    h = g.headers
    w, b = h.get("White", "").lower(), h.get("Black", "").lower()
    if ME not in (w, b):
        return None
    me = chess.WHITE if w == ME else chess.BLACK
    try:
        elo_me = int(h["WhiteElo" if me else "BlackElo"]); elo_op = int(h["BlackElo" if me else "WhiteElo"])
    except Exception:
        return None
    res = h.get("Result", "*")
    if res not in ("1-0", "0-1", "1/2-1/2"):
        return None
    score = 0.5 if res == "1/2-1/2" else float((res == "1-0") == (me == chess.WHITE))
    term = h.get("Termination", "")
    board = g.board()
    st = {True: side_stats(), False: side_stats()}  # True = me
    run = {}      # consecutive-ply counters for sustained states
    flag = {}     # first ply a sustained state was reached
    q_off_ply = None
    ply = 0
    mat_at = {}
    for mv in g.mainline_moves():
        mine = board.turn == me
        s = st[mine]
        p = board.piece_type_at(mv.from_square)
        cap = board.is_capture(mv)
        victim = board.piece_type_at(mv.to_square) if cap and not board.is_en_passant(mv) else (chess.PAWN if cap else None)
        s["moves"] += 1; s["piece"][PT[p]] += 1
        if 20 <= ply < 80:
            s["piece_mid"][PT[p]] += 1
        if cap:
            s["capt"] += 1
            if p == chess.BISHOP and victim == chess.KNIGHT: s["BxN"] += 1
            if p == chess.KNIGHT and victim == chess.BISHOP: s["NxB"] += 1
            # crude sacrifice: capture a less valuable piece with a more valuable one on a defended square (ignoring recapture depth)
            if VAL[p] - VAL[victim] >= 2 and board.is_attacked_by(not board.turn, mv.to_square): s["sac"] += 1
        if board.is_castling(mv):
            s["castle_ply"] = ply; s["castle_side"] = "K" if board.is_kingside_castling(mv) else "Q"
        if p == chess.QUEEN and s["q_first_ply"] is None: s["q_first_ply"] = ply
        if p == chess.PAWN and chess.square_file(mv.from_square) == 7 and ply < 40: s["h_push_20"] += 1
        if mv.promotion: s["promo"] += 1
        if p != chess.PAWN and p != chess.KING:
            fr, to = chess.square_rank(mv.from_square), chess.square_rank(mv.to_square)
            if (to < fr) if board.turn == chess.WHITE else (to > fr): s["retreats"] += 1
        if board.gives_check(mv): s["check"] += 1
        board.push(mv); ply += 1

        cnt = lambda c, t: len(board.pieces(t, c))
        mB, mN, oB, oN = cnt(me, chess.BISHOP), cnt(me, chess.KNIGHT), cnt(not me, chess.BISHOP), cnt(not me, chess.KNIGHT)
        mat = lambda c: sum(VAL[t] * cnt(c, t) for t in VAL)
        diff = mat(me) - mat(not me)
        states = {
            "bpair_me": mB == 2 and oB < 2 and abs(diff) <= 1,
            "bpair_op": oB == 2 and mB < 2 and abs(diff) <= 1,
            "B_me_vs_N_op": mB > oB and mN < oN and mB + mN == oB + oN and abs(diff) <= 1,
            "N_me_vs_B_op": mN > oN and mB < oB and mB + mN == oB + oN and abs(diff) <= 1,
            "up3": diff >= 3, "down3": diff <= -3, "up1": diff >= 1 and diff < 3, "down1": diff <= -1 and diff > -3,
            "opp_colour_B": mB == 1 and oB == 1 and mN == 0 and oN == 0 and cnt(me, chess.QUEEN) + cnt(not me, chess.QUEEN) == 0
                            and (chess.BB_LIGHT_SQUARES & int(board.pieces(chess.BISHOP, me)) > 0) != (chess.BB_LIGHT_SQUARES & int(board.pieces(chess.BISHOP, not me)) > 0),
            "rook_end": all(cnt(c, t) == 0 for c in (True, False) for t in (chess.QUEEN, chess.BISHOP, chess.KNIGHT)) and cnt(me, chess.ROOK) >= 1 and cnt(not me, chess.ROOK) >= 1,
            "minor_end": all(cnt(c, t) == 0 for c in (True, False) for t in (chess.QUEEN, chess.ROOK)) and (mB + mN + oB + oN) >= 1,
            "pawn_end": all(cnt(c, t) == 0 for c in (True, False) for t in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)),
            "queenless": cnt(me, chess.QUEEN) + cnt(not me, chess.QUEEN) == 0,
        }
        need = {"up3": 4, "down3": 4, "up1": 4, "down1": 4}
        for k, v in states.items():
            run[k] = run.get(k, 0) + 1 if v else 0
            if run[k] >= need.get(k, 6) and k not in flag:
                flag[k] = ply
        if ply in (20, 40, 60):
            mat_at[ply] = diff
    return {"score": score, "white": me == chess.WHITE, "elo_me": elo_me, "elo_op": elo_op, "plies": ply,
            "term": term, "flag": flag, "me": st[True], "op": st[False], "mat_at": mat_at,
            "date": h.get("UTCDate", h.get("Date", ""))}


if __name__ == "__main__":
    txt = PGN.read_text(encoding="utf-8", errors="replace")
    games = ["[Event " + t for t in re.split(r"(?:^|\n)\[Event ", txt) if t.strip()]
    print(len(games), "games in file", flush=True)
    with Pool(9) as p:
        out = [r for r in p.imap(one, games, chunksize=200) if r]
    json.dump(out, open(sys.argv[1], "w"))
    print("parsed", len(out))
