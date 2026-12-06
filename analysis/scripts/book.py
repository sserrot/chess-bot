"""Self-consistency ceiling from repeated positions + opening-book test on held-out games."""
import os
import json, math, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

REPO = Path(os.environ.get("CHESS_REPO") or Path(__file__).resolve().parents[2])
OUT = Path(sys.argv[1])


def key(fen):
    return " ".join(fen.split()[:4])


def bucket(ply):
    mv = ply // 2 + 1
    for lo, hi in ((1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 40), (41, 999)):
        if lo <= mv <= hi:
            return f"{lo}-{hi}" if hi < 999 else f"{lo}+"


ORDER = ["1-5", "6-10", "11-15", "16-20", "21-30", "31-40", "41+"]

book = defaultdict(Counter)          # all train games
book_recent = defaultdict(Counter)   # last 3000 train games
wbook = defaultdict(Counter)         # recency-weighted
n_train = 0
train_meta = []
import itertools
for line in itertools.chain((REPO / "data/train.jsonl").open(), (REPO / "data/val.jsonl").open()):
    r = json.loads(line)
    k = key(r["fen"])
    book[k][r["move_uci"]] += 1
    wbook[k][r["move_uci"]] += r.get("recency_weight", 1.0)
    if r["game_idx"] >= 12280 - 3000:
        book_recent[k][r["move_uci"]] += 1
    train_meta.append((k, r["move_uci"], r["ply"]))
    n_train += 1
print(f"train rows {n_train:,}; distinct positions {len(book):,}")

# ---- 1. In-sample self-consistency (leave-one-out) on positions seen >= 20 times
print("\n== Self-consistency on train positions seen >=20x (leave-one-out) ==")
agg = defaultdict(lambda: [0, 0, 0.0])
tot_by_b = Counter()
for k, mv, ply in train_meta:
    b = bucket(ply)
    tot_by_b[b] += 1
    c = book[k]
    n = sum(c.values())
    if n < 20:
        continue
    rest = c.copy(); rest[mv] -= 1
    top = max(rest.items(), key=lambda x: x[1])[0]
    p = (rest[mv] + 0.5) / (n - 1 + 0.5 * max(2, len(c)))
    a = agg[b]; a[0] += 1; a[1] += top == mv; a[2] += -math.log(p)
print(f"{'moves':>7} {'rows':>8} {'%repeat':>8} {'self-top1':>9} {'self-nll':>8}")
for b in ORDER:
    n, hit, nll = agg[b]
    if n:
        print(f"{b:>7} {tot_by_b[b]:>8,} {100*n/tot_by_b[b]:>7.1f}% {100*hit/n:>8.1f}% {nll/n:>8.3f}")

# ---- 2. Book on held-out games
val = [json.loads(l) for l in (REPO / "data/test.jsonl").open()]
print(f"\nval rows {len(val):,}")
per_row = []
for r in val:
    k = key(r["fen"])
    out = {}
    for name, bk in (("all", book), ("recent", book_recent), ("w", wbook)):
        c = bk.get(k)
        if c:
            n = sum(c.values()); top = max(c.items(), key=lambda x: x[1])[0]
            out[name] = (n, top == r["move_uci"], (c[r["move_uci"]] + 0.5) / (n + 0.5 * max(2, len(c))))
        else:
            out[name] = (0, False, None)
    per_row.append(out)

for name in ("all", "recent"):
    print(f"\n== Book ({name} train games) on held-out moves: coverage / top-1 where covered ==")
    print(f"{'moves':>7} {'rows':>6} | " + " | ".join(f"n>={t:<3} cov   acc" for t in (1, 5, 20, 50)))
    for b in ORDER + ["ALL"]:
        idx = [i for i, r in enumerate(val) if b == "ALL" or bucket(r["ply"]) == b]
        cells = []
        for t in (1, 5, 20, 50):
            cov = [i for i in idx if per_row[i][name][0] >= t]
            acc = 100 * sum(per_row[i][name][1] for i in cov) / len(cov) if cov else float("nan")
            cells.append(f"{100*len(cov)/len(idx):>9.1f}% {acc:>5.1f}%")
        print(f"{b:>7} {len(idx):>6} | " + " | ".join(cells))

# ---- 3. How deep do held-out games stay in book (count >= 5)?
depth = {}
for i, r in enumerate(val):
    g = r["game_idx"]
    if g in depth and depth[g][1]:
        continue
    if per_row[i]["all"][0] >= 5:
        depth[g] = (r["ply"] // 2 + 1, False)
    else:
        depth[g] = (depth.get(g, (0, False))[0], True)
ds = sorted(d for d, _ in depth.values())
print(f"\nLast full move still in book (n>=5), per held-out game: median {median(ds)}, "
      f"p25 {ds[len(ds)//4]}, p75 {ds[3*len(ds)//4]}, max {ds[-1]}")

# ---- 4. Repertoire
START = key("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
c = book[START]; n = sum(c.values())
print("\nAs White, move 1:", ", ".join(f"{m} {100*v/n:.1f}%" for m, v in c.most_common(4)), f"(n={n})")
for nm, fen in (("vs 1.e4", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"),
                ("vs 1.d4", "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1")):
    c = book[key(fen)]; n = sum(c.values())
    print(f"As Black {nm}:", ", ".join(f"{m} {100*v/n:.1f}%" for m, v in c.most_common(4)), f"(n={n})")
# has the repertoire shifted? compare all-time vs last-3000 at move 1
for nm, k in (("White move 1", START),):
    c = book_recent[k]; n = sum(c.values())
    print(f"  last 3000 games, {nm}:", ", ".join(f"{m} {100*v/n:.1f}%" for m, v in c.most_common(4)), f"(n={n})")

pickle.dump({"per_row": per_row, "meta": [{k: r[k] for k in ("game_idx", "ply", "color", "self_clk_sec", "is_premove", "is_capture", "is_recapture", "in_check", "num_legal_moves", "think_time_sec", "result", "total_material")} for r in val]}, OUT.open("wb"))
print("saved", OUT)
