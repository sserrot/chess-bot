import json, itertools
from collections import Counter, defaultdict
from pathlib import Path
import chess
import os
R = Path(os.environ.get("CHESS_REPO") or Path(__file__).resolve().parents[2]) / "data"
key = lambda f: " ".join(f.split()[:4])
hist = defaultdict(Counter); by_era = defaultdict(lambda: defaultdict(Counter))
for line in itertools.chain((R/"train.jsonl").open(), (R/"val.jsonl").open()):
    r = json.loads(line)
    if r["ply"] > 11: continue
    hist[key(r["fen"])][r["move_uci"]] += 1
    by_era[key(r["fen"])][r["game_idx"] // 1000][r["move_uci"]] += 1
test = defaultdict(Counter); fen_of = {}; ply_of = {}
for line in (R/"test.jsonl").open():
    r = json.loads(line)
    if r["ply"] > 11: continue
    k = key(r["fen"]); test[k][r["move_uci"]] += 1; fen_of[k] = r["fen"]; ply_of[k] = r["ply"]
rowsout = []
for k, c in test.items():
    h = hist.get(k)
    if not h or sum(h.values()) < 20: continue
    top = h.most_common(1)[0][0]
    miss = sum(c.values()) - c[top]
    rowsout.append((miss, k, top))
rowsout.sort(reverse=True)
for miss, k, top in rowsout[:6]:
    h, c = hist[k], test[k]
    b = chess.Board(fen_of[k])
    san = lambda u: b.san(chess.Move.from_uci(u))
    print(f"\nply {ply_of[k]} {k}")
    print("  history:", ", ".join(f"{san(m)} {100*v/sum(h.values()):.0f}%" for m, v in h.most_common(3)), f"(n={sum(h.values())})")
    print("  newest 750:", ", ".join(f"{san(m)} {100*v/sum(c.values()):.0f}%" for m, v in c.most_common(3)), f"(n={sum(c.values())}, {miss} off-modal)")
    eras = by_era[k]
    print("  by 1000-game era, share of", san(c.most_common(1)[0][0]) + ":", " ".join(f"{e}k:{100*eras[e][c.most_common(1)[0][0]]/max(1,sum(eras[e].values())):.0f}%" for e in sorted(eras)))
