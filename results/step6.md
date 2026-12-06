# Step 6: Release Checkpoint, Temperature Fit (Addendum B), and Release Checks

**Shipped model & sampling settings:**
- **Checkpoint:** `artifacts/maia3_release_best.pt` (copied to `artifacts/maia3_5m_personal.pt`; pure `state_dict`, 156 tensors, `maia3-uci` compatible).
- **Training recipe:** `full_nc3_base` on all 13,047 games (`train + val + test` combined = `473,244` rows after `--white-move2 Nc3` dropped `2,681` off-repertoire test opening rows; unified 365-day recency weights anchored at the newest game, mean weight `0.358`; 3 epochs, head LR `1e-4`, backbone LR `1.5e-5`, cosine decay, `batch_size=512`, `bf16` train).
- **Shipped temperature:** **`T = 1.03`** (fitted on held-out `val` per Round 6 Addendum B), with `top_p = 0.95`. Every Step 6 release gate passes with `T = 1.03`, whereas the legacy hardcoded `T = 0.35` fails the 46–54% strength guardrail.

---

## 1. Temperature Fit & Top-P Check on Held-Out Validation (Addendum B)

Fitted on `data/encoded_cache/val_packed.npz` (`n = 27,986` moves) using `artifacts/maia3_full_nc3_base_best.pt` (which never trained on `val`):

| Setting | Val NLL | Val Top-1 (argmax) | Target in nucleus % |
| --- | ---: | ---: | ---: |
| **Fitted `T = 1.03` (`top_p` off / `1.00`)** | **1.0310** | 65.90% | 100.00% |
| `T = 1.00` (`top_p` off / `1.00`) | 1.0314 | 65.90% | 100.00% |
| `T = 1.05` (`top_p = 1.00` off vs `0.95` on) | 1.0312 vs 2.7576* | 65.90% vs 65.90% | 100.00% vs **92.60%** |
| Legacy `T = 0.35` (`top_p = 1.00` off vs `0.95` on) | 1.7074 vs 8.0544* | 65.90% vs 65.90% | 100.00% vs **71.24%** |

*\*Nucleus NLL penalizes moves truncated outside `top_p` with a `1e-12` probability floor; `target_in_nucleus_pct` shows how often the player's actual move survives truncation (`92.6%` at `T=1.05` vs `71.2%` at `T=0.35`).*

---

## 2. Step 6 Release Checks (1,000 Sampled Startpos Games vs. Generic `maia3-5m`, Elo 1650)

Alternating colors (500 White / 500 Black), matched Elo `1650` (`+200` offset), `top_p = 0.95`, `seed = 42`:

| Check / Metric | Gate | Fitted `T = 1.03` *(shipped)* | Legacy `T = 0.35` *(reference)* |
| --- | --- | --- | --- |
| White `1.e4` rate | — | 100.0% (500/500) | 100.0% (500/500) |
| **White `2.Nc3` after `1.e4`** | **>= 85%** | **100.0% [100.0, 100.0]** (500/500) — **PASS** | 100.0% (500/500) — PASS |
| Black `1...g6` vs `1.e4` | — | 100.0% (316/316) | 100.0% (500/500) |
| Black `1...g6` vs `1.d4` | — | 100.0% (127/127) | — (0 `1.d4` games at `T=0.35`) |
| **Black `1...g6` vs `1.e4` or `1.d4`** | **>= 85%** | **100.0% [100.0, 100.0]** (443/443) — **PASS** | 100.0% (500/500) — PASS |
| **Match score vs. generic `maia3-5m`** | **46%–54%** | **48.10% [45.30, 50.90]** (405W / 152D / 443L) — **PASS** | 38.70% [36.15, 41.15] (272W / 230D / 498L) — **FAIL** |
| White / Black score vs. generic | — | 49.8% / 46.4% | 43.2% / 34.2% |
| Median / mean game length (plies) | — | 101.0 / 102.3 | 99.0 / 101.1 |
| Wall clock (1,000 games on RTX 3080) | — | 104.1s | 103.2s |

**Why `T = 1.03` passes while `T = 0.35` fails:** At `T = 0.35`, softmax approaches deterministic argmax — collapsing generic Maia to `1.e4` 500/500 times and boosting generic Maia's tactical strength while locking the personal clone into repetitive lower-Elo habits (`38.7%`). At the val-fitted calibration temperature **`T = 1.03`**, both sides sample realistic human distributions, opening compliance stays `100.0%`, and the clone matches generic Maia at `48.10%` (95% CI includes 50%).
