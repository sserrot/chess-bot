import os
import io, json, re, sys, math
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median
import chess, chess.pgn
REPO = Path(os.environ.get("CHESS_REPO") or Path(__file__).resolve().parents[2])
PGN = REPO / "data/raw_blitz.pgn"
ME = os.environ.get("CHESS_PLAYER", "").lower()
if not ME:
    sys.exit("Set CHESS_PLAYER to the Chess.com username whose games are being analysed.")
VAL = {chess.PAWN:1, chess.KNIGHT:3, chess.BISHOP:3, chess.ROOK:5, chess.QUEEN:9, chess.KING:0}
def one(text):
    g = chess.pgn.read_game(io.StringIO(text)); h = g.headers
    w = h.get("White","").lower()
    me = chess.WHITE if w == ME else chess.BLACK
    if h.get("TimeControl") != "180": return None
    res = h.get("Result")
    if res not in ("1-0","0-1","1/2-1/2"): return None
    score = 0.5 if res == "1/2-1/2" else float((res=="1-0")==(me==chess.WHITE))
    t = h.get("Termination","").lower()
    term = "time" if "on time" in t else "resign" if "resignation" in t else "mate" if "checkmate" in t else "abandon" if "abandon" in t else "draw" if "drawn" in t else "other"
    board = g.board(); clk = {True:180.0, False:180.0}; ply = 0
    snaps = {}; used = {"open":0.0,"mid":0.0,"end":0.0}; opp_used = {"open":0.0,"mid":0.0,"end":0.0}
    thinks = []; run_up = run_dn = 0; up3 = None; dn3 = None; white2 = None; diff = 0
    blunder_clk = []
    for node in g.mainline():
        mv = node.move; mine = board.turn == me
        c = node.clock()
        if ply == 2 and me == chess.WHITE: white2 = board.san(mv)
        board.push(mv); ply += 1
        if c is not None:
            spent = max(0.0, clk[mine] - c); clk[mine] = c
            mvno = (ply+1)//2
            ph = "open" if mvno <= 10 else "mid" if mvno <= 30 else "end"
            (used if mine else opp_used)[ph] += spent
            if mine: thinks.append((mvno, spent, c))
        if ply in (20, 40, 60, 80): snaps[ply] = (clk[True], clk[False])
        diff = sum(VAL[p.piece_type]*(1 if p.color==me else -1) for p in board.piece_map().values())
        run_up = run_up+1 if diff>=3 else 0; run_dn = run_dn+1 if diff<=-3 else 0
        if run_up>=4 and up3 is None and dn3 is None: up3 = (ply, clk[True], clk[False])
        if run_dn>=4 and dn3 is None and up3 is None: dn3 = (ply, clk[True], clk[False])
    return dict(score=score, term=term, plies=ply, white=me==chess.WHITE, snaps=snaps, used=used, opp_used=opp_used,
                n10=sum(s>=10 for _,s,_ in thinks), n20=sum(s>=20 for _,s,_ in thinks), maxthink=max([s for _,s,_ in thinks] or [0]),
                maxthink_mv=max(thinks or [(0,0,0)], key=lambda x:x[1])[0], end_clk=(clk[True],clk[False]), final_diff=diff,
                up3=up3, dn3=dn3, white2=white2, nmoves=len(thinks), date=h.get("UTCDate",""))
if __name__ == "__main__":
    txt = PGN.read_text(encoding="utf-8", errors="replace")
    games = ["[Event "+t for t in re.split(r"(?:^|\n)\[Event ", txt) if t.strip()]
    with Pool(9) as p: G = [r for r in p.imap(one, games, chunksize=200) if r]
    N = len(G); S = lambda gs: f"n={len(gs):>5} score {100*mean(g['score'] for g in gs):5.1f}%" if len(gs)>=30 else f"n={len(gs)} few"
    print("games", N, "overall", S(G))
    W=[g for g in G if g["score"]==1]; L=[g for g in G if g["score"]==0]; D=[g for g in G if g["score"]==.5]
    print(f"W {len(W)} L {len(L)} D {len(D)}")
    for lab,gs in (("my wins",W),("my losses",L)):
        print(lab, {k: f"{100*sum(g['term']==k for g in gs)/len(gs):.1f}%" for k in ("resign","mate","time","abandon")})
    lt=[g for g in L if g["term"]=="time"]; wt=[g for g in W if g["term"]=="time"]
    print(f"Lost on time: {len(lt)} ({100*len(lt)/N:.1f}% of games). Of those: material ahead >=3: {100*mean(g['final_diff']>=3 for g in lt):.1f}%, roughly level (-2..2): {100*mean(abs(g['final_diff'])<=2 for g in lt):.1f}%, behind >=3: {100*mean(g['final_diff']<=-3 for g in lt):.1f}%")
    print(f"Won on time: {len(wt)} ({100*len(wt)/N:.1f}%). Of those I was behind >=3: {100*mean(g['final_diff']<=-3 for g in wt):.1f}%, level: {100*mean(abs(g['final_diff'])<=2 for g in wt):.1f}%, ahead >=3: {100*mean(g['final_diff']>=3 for g in wt):.1f}%")
    print("\n== Clock at move N (me / opp, median seconds; share of games where I'm behind on clock by >15s / ahead by >15s) ==")
    for p in (20,40,60,80):
        gs=[g for g in G if str(p) in g["snaps"] or p in g["snaps"]]
        a=[g["snaps"][p] for g in gs]
        print(f"move {p//2}: n={len(gs)} me {median(x[0] for x in a):.0f}s opp {median(x[1] for x in a):.0f}s | behind>15s {100*mean(x[0]-x[1]<-15 for x in a):.0f}% ahead>15s {100*mean(x[0]-x[1]>15 for x in a):.0f}%")
    print("\n== Score by clock difference at move 20 / move 30 (me minus opp) ==")
    for p in (40,60):
        for lo,hi in ((-999,-30),(-30,-15),(-15,-5),(-5,5),(5,15),(15,30),(30,999)):
            gs=[g for g in G if p in g["snaps"] and lo<g["snaps"][p][0]-g["snaps"][p][1]<=hi]
            print(f"  move {p//2} clock diff {lo:>4}..{hi:<4}: {S(gs)}  lost on time {100*mean(g['term']=='time' and g['score']==0 for g in gs):.0f}%")
    print("\n== Time used by phase (median seconds), me vs opp; games reaching move 30 ==")
    gs=[g for g in G if g["plies"]>=60]
    for ph in ("open","mid","end"):
        print(f"  {ph}: me {median(g['used'][ph] for g in gs):.0f}s opp {median(g['opp_used'][ph] for g in gs):.0f}s")
    print("\n== Long thinks ==")
    print(f"thinks >=10s per game: mean {mean(g['n10'] for g in G):.2f}; games with at least one >=20s think: {100*mean(g['n20']>0 for g in G):.1f}%; median move number of longest think: {median(g['maxthink_mv'] for g in G)}")
    for lo,hi in ((0,0),(1,1),(2,3),(4,99)):
        print(f"  {lo}-{hi} thinks >=10s: {S([g for g in G if lo<=g['n10']<=hi and g['plies']>=40])}  lost on time {100*mean(g['term']=='time' and g['score']==0 for g in [g for g in G if lo<=g['n10']<=hi and g['plies']>=40]):.0f}%")
    for lo,hi in ((0,8),(8,15),(15,25),(25,40),(40,999)):
        gs=[g for g in G if lo<=g["maxthink"]<hi and g["plies"]>=40]
        print(f"  longest think {lo}-{hi}s: {S(gs)}")
    print("\n== Converting a +3 lead: by my clock when I got it ==")
    up=[g for g in G if g["up3"]]
    print("all:", S(up), {k: f"{100*sum(g['term']==k and g['score']==0 for g in up)/len(up):.1f}%" for k in ("time","mate","resign")}, "<- how I lose them")
    for lo,hi in ((0,20),(20,40),(40,70),(70,110),(110,181)):
        gs=[g for g in up if lo<=g["up3"][1]<hi]
        print(f"  my clock {lo}-{hi}s: {S(gs)}  lost on time {100*mean(g['term']=='time' and g['score']==0 for g in gs):.0f}%" if len(gs)>=30 else "few")
    for lo,hi in ((-999,-20),(-20,0),(0,20),(20,999)):
        gs=[g for g in up if lo<g["up3"][1]-g["up3"][2]<=hi]
        print(f"  clock diff at that moment {lo}..{hi}: {S(gs)}")
    dn=[g for g in G if g["dn3"]]
    print("down 3 first:", S(dn), "of my saves, won on time:", f"{100*mean(g['term']=='time' for g in dn if g['score']==1):.0f}%")
    print("\n== Low clock ==")
    for lo,hi in ((0,5),(5,15),(15,30),(30,60),(60,181)):
        gs=[g for g in G if lo<=g["end_clk"][0]<hi]
        print(f"  my clock at game end {lo}-{hi}s: {S(gs)}")
    print("\n== White 2nd move ==")
    from collections import Counter
    for mvv,_ in Counter(g["white2"] for g in G if g["white"]).most_common(3):
        print(f"  2.{mvv}: {S([g for g in G if g['white2']==mvv])}")
    rec=[g for g in G[-750:] if g["white"]]
    for mvv in ("d4","Nc3"): print(f"  newest 750, 2.{mvv}: {S([g for g in rec if g['white2']==mvv])}")
    print("\n== by year ==")
    for y in sorted({g["date"][:4] for g in G}):
        gs=[g for g in G if g["date"][:4]==y]
        print(f"  {y}: n={len(gs)} lost-on-time {100*mean(g['term']=='time' and g['score']==0 for g in gs):.1f}% of games; thinks>=10s/game {mean(g['n10'] for g in gs):.2f}; median clock at move 20 {median([g['snaps'][40][0] for g in gs if 40 in g['snaps']] or [0]):.0f}s")
