import json, sys, math
from statistics import mean, median
G = json.load(open(sys.argv[1]))
N = len(G)
exp = lambda g: 1/(1+10**(-(g["elo_me"]-g["elo_op"])/400))
def perf(gs):
    n=len(gs)
    if n<30: return f"n={n} (too few)"
    s=mean(g["score"] for g in gs); e=mean(exp(g) for g in gs); se=0.47/math.sqrt(n)
    return f"n={n:>5}  score {100*s:5.1f}%  expected {100*e:5.1f}%  diff {100*(s-e):+5.1f} (±{100*1.96*se:.1f})"
print("ALL:", perf(G), "| elo median", median(g["elo_me"] for g in G))
print("white:", perf([g for g in G if g["white"]])); print("black:", perf([g for g in G if not g["white"]]))

print("\n== Minor-piece imbalances (material within 1 pawn, state held >=6 plies) ==")
for k,lab in (("bpair_me","I have bishop pair, opp doesn't"),("bpair_op","Opp has bishop pair, I don't"),
              ("B_me_vs_N_op","My bishop(s) vs their knight(s)"),("N_me_vs_B_op","My knight(s) vs their bishop(s)")):
    print(f"{lab:>34}: {perf([g for g in G if k in g['flag']])}")
both=lambda a,b:[g for g in G if a in g['flag'] and b not in g['flag']]
print("  exclusive B-vs-N:", perf(both("B_me_vs_N_op","N_me_vs_B_op"))); print("  exclusive N-vs-B:", perf(both("N_me_vs_B_op","B_me_vs_N_op")))

print("\n== Trades: bishop takes knight / knight takes bishop, per 100 games ==")
for who in ("me","op"):
    print(who, "BxN", round(100*mean(g[who]["BxN"] for g in G),1), "NxB", round(100*mean(g[who]["NxB"] for g in G),1))

print("\n== Move mix (share of moves by piece), me vs opponents ==")
for key,lab in (("piece","all moves"),("piece_mid","moves 11-40")):
    for who in ("me","op"):
        tot={p:sum(g[who][key][p] for g in G) for p in "PNBRQK"}; t=sum(tot.values())
        print(f"{lab:>12} {who}: "+"  ".join(f"{p} {100*v/t:4.1f}%" for p,v in tot.items()))
for who in ("me","op"):
    m=sum(g[who]["moves"] for g in G)
    print(f"{who}: captures {100*sum(g[who]['capt'] for g in G)/m:.1f}% of moves, checks {100*sum(g[who]['check'] for g in G)/m:.1f}%, "
          f"piece retreats {100*sum(g[who]['retreats'] for g in G)/m:.1f}%, down-trades/sacs per 100 games {100*mean(g[who]['sac'] for g in G):.0f}, "
          f"h-pawn pushes by move 20 per game {mean(g[who]['h_push_20'] for g in G):.2f}, promotions/100 games {100*mean(g[who]['promo'] for g in G):.0f}")

print("\n== Castling ==")
for who in ("me","op"):
    c=[g[who] for g in G]; n=len(c)
    k=sum(x["castle_side"]=="K" for x in c); q=sum(x["castle_side"]=="Q" for x in c)
    pl=[x["castle_ply"]//2+1 for x in c if x["castle_ply"] is not None]
    print(f"{who}: kingside {100*k/n:.1f}%  queenside {100*q/n:.1f}%  never {100*(n-k-q)/n:.1f}%  median castle move {median(pl)}")
for lab,f in (("I castle K",lambda g:g["me"]["castle_side"]=="K"),("I castle Q",lambda g:g["me"]["castle_side"]=="Q"),("I never castle (game >=20 moves)",lambda g:g["me"]["castle_side"] is None and g["plies"]>=40),
              ("opposite-side castling",lambda g:g["me"]["castle_side"] and g["op"]["castle_side"] and g["me"]["castle_side"]!=g["op"]["castle_side"]),
              ("same-side castling",lambda g:g["me"]["castle_side"] and g["me"]["castle_side"]==g["op"]["castle_side"])):
    print(f"{lab:>34}: {perf([g for g in G if f(g)])}")

print("\n== Queens ==")
for who in ("me","op"):
    q=[g[who]["q_first_ply"]//2+1 for g in G if g[who]["q_first_ply"] is not None]
    print(f"{who}: median first queen move = move {median(q)}; queen out by move 6 in {100*sum(x<=6 for x in q)/N:.1f}% of games")
ql=lambda g:g["flag"].get("queenless")
print(f"{'queens off by move 20':>34}: {perf([g for g in G if ql(g) and ql(g)<=40])}")
print(f"{'queens off move 21-40':>34}: {perf([g for g in G if ql(g) and 40<ql(g)<=80])}")
print(f"{'queens stay on (game>=30 moves)':>34}: {perf([g for g in G if not ql(g) and g['plies']>=60])}")

print("\n== Material swings (held >=4 plies) ==")
up=[g for g in G if "up3" in g["flag"] and ("down3" not in g["flag"] or g["flag"]["up3"]<g["flag"]["down3"])]
dn=[g for g in G if "down3" in g["flag"] and ("up3" not in g["flag"] or g["flag"]["down3"]<g["flag"]["up3"])]
print(f"I get +3 first: n={len(up)}, I score {100*mean(g['score'] for g in up):.1f}% (win {100*mean(g['score']==1 for g in up):.1f}%)")
print(f"Opp gets +3 first: n={len(dn)}, opp scores {100*mean(1-g['score'] for g in dn):.1f}% (I still win {100*mean(g['score']==1 for g in dn):.1f}%)")
print(f"Who wins material first: me {100*len(up)/(len(up)+len(dn)):.1f}% of decisive-material games; median move I go +3: {median(g['flag']['up3']//2+1 for g in up)}, opp: {median(g['flag']['down3']//2+1 for g in dn)}")
for p in ("20","40","60"):
    gs=[g for g in G if p in g["mat_at"]]
    print(f"material diff at ply {p} (move {int(p)//2}): mean {mean(g['mat_at'][p] for g in gs):+.2f}, ahead {100*mean(g['mat_at'][p]>0 for g in gs):.0f}% / behind {100*mean(g['mat_at'][p]<0 for g in gs):.0f}%")

print("\n== Endgame types reached (held >=6 plies) ==")
for k,lab in (("rook_end","rook endgame"),("minor_end","minor-piece endgame"),("pawn_end","pawn endgame"),("opp_colour_B","opposite-colour bishops")):
    print(f"{lab:>34}: {perf([g for g in G if k in g['flag']])}")

print("\n== Game length ==")
for lo,hi in ((0,20),(21,30),(31,40),(41,60),(61,999)):
    print(f"{f'moves {lo}-{hi}':>34}: {perf([g for g in G if lo<=(g['plies']+1)//2<=hi])}")
print("\n== Opponent strength ==")
for lo,hi in ((-999,-100),(-100,-25),(-25,25),(25,100),(100,999)):
    print(f"{f'opp elo diff {lo}..{hi}':>34}: {perf([g for g in G if lo<g['elo_op']-g['elo_me']<=hi])}")
