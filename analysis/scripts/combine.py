import pickle, sys
import numpy as np

S = sys.argv[1]
sc = np.load(f"{S}/scores.npz")
bk = pickle.load(open(f"{S}/book.pkl", "rb"))
keep = sc["keep"]
meta = [bk["meta"][i] for i in keep]
pr = [bk["per_row"][i] for i in keep]
N = len(keep)

b1, p1 = sc["base_200_top1"], sc["pers_200_top1"]
blp, plp = sc["base_200_lp"], sc["pers_200_lp"]
pmax = sc["pers_200_pmax"]
book_n = np.array([r["all"][0] for r in pr])
book_hit = np.array([r["all"][1] for r in pr])
mv = np.array([m["ply"] // 2 + 1 for m in meta])
clk = np.array([m["self_clk_sec"] for m in meta])
think = np.array([m["think_time_sec"] for m in meta])
f = lambda k: np.array([bool(m[k]) for m in meta])
legal = np.array([m["num_legal_moves"] for m in meta])


def row(name, mask):
    n = int(mask.sum())
    if n < 30:
        return
    print(f"{name:>22} {n:>6} {100*b1[mask].mean():>7.1f} {100*p1[mask].mean():>7.1f} "
          f"{100*(p1[mask].mean()-b1[mask].mean()):>+6.1f} {-blp[mask].mean():>7.3f} {-plp[mask].mean():>7.3f} {100*pmax[mask].mean():>8.1f}")


def table(title, items):
    print(f"\n== {title} ==")
    print(f"{'slice':>22} {'n':>6} {'generic':>7} {'person':>7} {'gain':>6} {'nll_g':>7} {'nll_p':>7} {'conf_p':>8}")
    for name, mask in items:
        row(name, mask)


table("Overall", [("all", np.ones(N, bool))])
table("By move number", [(f"moves {lo}-{hi}", (mv >= lo) & (mv <= hi)) for lo, hi in
                         ((1, 5), (6, 10), (11, 15), (16, 20), (21, 30), (31, 40), (41, 999))])
table("By clock remaining", [(n, (clk > lo) & (clk <= hi)) for n, lo, hi in
                              ((">120s", 120, 1e9), ("60-120s", 60, 120), ("30-60s", 30, 60), ("15-30s", 15, 30), ("5-15s", 5, 15), ("<5s", -1, 5))])
table("By think time", [(n, (think > lo) & (think <= hi)) for n, lo, hi in
                         (("<=0.2s (premove-ish)", -1, 0.2), ("0.2-1s", 0.2, 1), ("1-3s", 1, 3), ("3-8s", 3, 8), (">8s", 8, 1e9))])
table("By position type", [("capture", f("is_capture")), ("recapture", f("is_recapture")), ("in check", f("in_check")),
                            ("quiet (no capt/check)", ~f("is_capture") & ~f("in_check")),
                            ("<=10 legal moves", legal <= 10), ("11-30 legal", (legal > 10) & (legal <= 30)), (">30 legal", legal > 30)])
table("By colour", [("white", np.array([m["color"] == "white" for m in meta])), ("black", np.array([m["color"] == "black" for m in meta]))])
inb = book_n >= 5
table("In own-games book (n>=5) vs out", [("in book", inb), ("out of book", ~inb)])
print(f"\nBook top-1 where in book: {100*book_hit[inb].mean():.1f}%  (coverage {100*inb.mean():.1f}%)")
for t in (1, 3, 5, 10, 20):
    m = book_n >= t
    hyb = np.where(m, book_hit, p1)
    print(f"Hybrid (book if n>={t}, else personal model): top-1 {100*hyb.mean():.2f}%   [coverage {100*m.mean():.1f}%]")
# oracle upper bound of picking the better of the two per position (not achievable, just headroom)
print(f"Personal & generic agree on top move: {100*np.mean((b1 == p1) & True):.1f}% of rows same correctness; "
      f"either-correct oracle {100*np.mean(b1 | p1):.1f}%")

print("\n== Elo sweep (self Elo offset vs Chess.com rating; oppo fixed +200) ==")
for name in ("base", "pers"):
    print(name, " ".join(f"{off:+d}: {100*sc[f'{name}_{off}_top1'].mean():.2f}%/{-sc[f'{name}_{off}_lp'].mean():.4f}" for off in (-200, 0, 200, 400, 600)))

# calibration of the personal model: accuracy by confidence bin
print("\n== Personal model calibration (confidence in top move -> actual hit rate) ==")
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    m = (pmax >= lo) & (pmax < hi)
    print(f"  conf {lo:.1f}-{hi:.1f}: n={m.sum():>6} share={100*m.mean():>5.1f}% mean conf={100*pmax[m].mean():.1f}% hit={100*p1[m].mean():.1f}%")

# per-game spread
g = np.array([m["game_idx"] for m in meta])
accs = np.array([p1[g == x].mean() for x in np.unique(g)])
print(f"\nPer-game personal top-1: median {100*np.median(accs):.1f}%, p10 {100*np.percentile(accs,10):.1f}%, p90 {100*np.percentile(accs,90):.1f}% over {len(accs)} games")
# bootstrap CI over games for the gain
rng = np.random.default_rng(0)
ug = np.unique(g); per_g = [(p1[g == x].sum(), b1[g == x].sum(), (g == x).sum()) for x in ug]
per_g = np.array(per_g, float)
bs = []
for _ in range(2000):
    s = per_g[rng.integers(0, len(ug), len(ug))]
    bs.append((s[:, 0].sum() - s[:, 1].sum()) / s[:, 2].sum())
print(f"Gain personal-generic: {100*(p1.mean()-b1.mean()):.2f} pts, 95% CI [{100*np.percentile(bs,2.5):.2f}, {100*np.percentile(bs,97.5):.2f}] (bootstrap over games)")
