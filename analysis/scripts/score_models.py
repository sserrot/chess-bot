"""Score generic vs personal Maia-3 on every held-out move; save per-row results."""
import os
import json, sys, time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import chess, numpy as np, torch
from maia3.dataset import get_historical_tokens, get_legal_moves_mask, tokenize_board
from maia3.model_registry import apply_model_config, resolve_checkpoint_path, resolve_model_spec
from maia3.models import MAIA3Model
from maia3.utils import get_all_possible_moves, mirror_move

REPO = Path(os.environ.get("CHESS_REPO") or Path(__file__).resolve().parents[2])
OUT = Path(sys.argv[1])
torch.set_num_threads(8)


def load(ckpt=None):
    spec = resolve_model_spec("maia3-5m")
    cfg = SimpleNamespace()
    apply_model_config(cfg, spec)
    f = str(ckpt) if ckpt else resolve_checkpoint_path(spec, local_files_only=True)
    m = MAIA3Model(cfg)
    sd = torch.load(f, map_location="cpu", weights_only=True)
    sd = sd["model_state_dict"] if isinstance(sd, dict) and "model_state_dict" in sd else sd
    m.load_state_dict({k.replace("smolgen", "gab"): v for k, v in sd.items()}, strict=True)
    return m.eval(), cfg


base, cfg = load()
pers, _ = load(REPO / "artifacts/maia3_5m_personal.pt")
move_to_idx = {m: i for i, m in enumerate(get_all_possible_moves())}

rows = [json.loads(l) for l in (REPO / "data/test.jsonl").open()]
tok_cache = {}


def tok(fen):
    t = tok_cache.get(fen)
    if t is None:
        t = tok_cache[fen] = tokenize_board(chess.Board(fen))
    return t


toks, masks, tgt, se, oe, keep = [], [], [], [], [], []
t0 = time.time()
for i, r in enumerate(rows):
    b = chess.Board(r["fen"])
    mv = r["move_uci"] if b.turn == chess.WHITE else mirror_move(r["move_uci"])
    idx = move_to_idx.get(mv)
    if idx is None:
        continue
    hd = deque(maxlen=cfg.history)
    for hf in r["history_fens"][-cfg.history:]:
        hd.append(tok(hf))
    toks.append(get_historical_tokens(hd, cfg, 0.0, 0.0, 0.0, 0.0))
    masks.append(get_legal_moves_mask(b, move_to_idx))
    tgt.append(idx); se.append(r["self_elo"]); oe.append(r["oppo_elo"]); keep.append(i)
print(f"encoded {len(keep)} rows in {time.time()-t0:.0f}s", flush=True)

toks = torch.stack(toks); masks = torch.stack(masks)
tgt = torch.tensor(tgt); se = torch.tensor(se); oe = torch.tensor(oe)


@torch.no_grad()
def run(model, self_off, oppo_off=200):
    p_mv, top1, pmax, ent = [], [], [], []
    for i in range(0, len(tgt), 512):
        s = slice(i, i + 512)
        lm, _, _ = model(toks[s], (se[s] + self_off).clamp(0, 5000), (oe[s] + oppo_off).clamp(0, 5000))
        lp = torch.log_softmax(lm.float().masked_fill(~masks[s], -1e9), dim=-1)
        p = lp.exp()
        p_mv.append(lp.gather(1, tgt[s, None])[:, 0])
        top1.append(lp.argmax(-1) == tgt[s])
        pmax.append(p.max(-1).values)
        ent.append(-(p * lp.clamp_min(-50)).sum(-1))
    return [torch.cat(x).numpy() for x in (p_mv, top1, pmax, ent)]


res = {"keep": np.array(keep)}
for name, model in (("base", base), ("pers", pers)):
    for off in (-200, 0, 200, 400, 600):
        t0 = time.time()
        lp, t1, pm, en = run(model, off)
        res[f"{name}_{off}_lp"], res[f"{name}_{off}_top1"] = lp, t1
        res[f"{name}_{off}_pmax"], res[f"{name}_{off}_ent"] = pm, en
        print(f"{name} self_off={off:+d}: top1={100*t1.mean():.2f}% nll={-lp.mean():.4f} meanPmax={100*pm.mean():.2f}% ({time.time()-t0:.0f}s)", flush=True)
np.savez(OUT, **res)
print("saved", OUT)
