# Step 4: Capacity Ladder Results (Round 8)

**Chosen arm:** **`full_nc3_base`** (full policy-path fine-tune from base `maia3-5m`, 3 epochs, cosine LR decay with head `1e-4` and backbone `1.5e-5`), chosen strictly on validation because it achieves the lowest validation moves-11+ NLL (`1.2000`) and lowest overall validation NLL (`1.0314`), outperforming all partial-unfreeze arms, two-stage head-init (`full_nc3`), and the 5-epoch check (`full_nc3_base_ep5`, which peaked at epoch 2 and overfitted in epochs 4–5).

---

## Run Setup

- **Hardware & precision:** Local NVIDIA GeForce RTX 3080 (10 GiB VRAM), PyTorch `2.11.0+cu128`, `bfloat16` training (TF32 enabled) with FP32 validation/test evaluation and GPU-resident bit-packed tensors (`batch_size=512`, `seed=42`, `weight_decay=0.01`, `select_metric=m11_nll`).
- **Dataset snapshot:** 13,047 blitz games (fresh export; +17 games vs. the earlier 13,030-game snapshot), chronological split with `--white-move2 Nc3` applied to train/val only (trimmed 485 games, removed 29 games and 4,772 moves):
  - `train`: 11,518 games, 419,455 moves (365-day recency half-life, 0.25 floor)
  - `val`: 750 games, 27,986 moves (`20,577` moves 11+)
  - `test`: 750 games, 28,484 all moves (`25,803` headline moves across 745 games; `21,034` moves 11+ across 736 games; `104` White 2.Nc3 games / `1,036` moves 1–10; `376` Black games / `3,733` moves 1–10)
- **Trainable parameter counts:** Excludes unused value/ponder heads (`last_ln`, `fc_value*`, `fc_ponder*`, 133,124 params) that receive zero gradient under policy-only SFT.

---

## Main Capacity Ladder Table

| arm | init | trainable params | epochs (best) | s/epoch | val NLL | val NLL moves 11+ | test headline top-1 [CI] | test NLL | moves 11+ gain over generic [CI] | paired diff vs `head_nc3` (moves 11+) [CI] | White 2.Nc3 moves 1-10 | Black moves 1-10 |
| --- | --- | ---: | :---: | ---: | ---: | ---: | --- | ---: | --- | --- | ---: | ---: |
| `generic` *(ref)* | base `maia3-5m` | 0 | — | — | 1.2851 | 1.2861 | 57.78% [57.11, 58.42] | 1.2815 | +0.00pp [0.00, 0.00] | — | 53.28% (1.3677) | 63.51% (1.2346) |
| `head` *(pre-rule ref, 13,030g, not under 2.Nc3)* | base `maia3-5m` | 132,096 | 3 (3) | ~83 | — | — | 62.24% | — | +0.94pp [0.52, 1.36] | — | — | — |
| `full` *(pre-rule ref, 13,030g, not under 2.Nc3)* | pre-rule `head` | ~5.1M | 3 (3) | ~180 | 1.036 | — | 62.98% | — | +1.63pp [1.13, 2.12] | — | — | — |
| `head_nc3` | base `maia3-5m` | 132,096 | 3 (3) | 22.1 | 1.0777 | 1.2383 | 62.26% [61.58, 62.91] | 1.1400 | +0.97pp [0.54, 1.38] | ref (0.00pp / 0.0000) | 76.93% (0.7866) | 82.48% (0.5874) |
| `last2_nc3` | `head_nc3` | 1,285,504 | 3 (3) | 33.9 | 1.0535 | 1.2230 | 62.53% [61.84, 63.23] | 1.1208 | +1.20pp [0.77, 1.66] | +0.23pp [-0.02, 0.52] / -0.0142 [-0.0163, -0.0122] | 77.03% (0.7545) | 83.04% (0.5434) |
| `last4_nc3` | `head_nc3` | 2,438,400 | 3 (3) | 45.9 | 1.0433 | 1.2137 | 62.75% [62.08, 63.42] | 1.1121 | +1.37pp [0.94, 1.81] | +0.40pp [0.10, 0.73] / -0.0229 [-0.0261, -0.0197] | 77.61% (0.7486) | 83.42% (0.5340) |
| `full_nc3` | `head_nc3` | 5,096,960 | 3 (2) | 72.6 | 1.0361 | 1.2064 | 62.93% [62.27, 63.60] | 1.1095 | +1.57pp [1.09, 2.06] | +0.61pp [0.24, 0.99] / -0.0258 [-0.0302, -0.0216] | 76.93% (0.7470) | 83.69% (0.5329) |
| **`full_nc3_base`** *(chosen)* | **base `maia3-5m`** | **5,096,960** | **3 (3)** | **72.8** | **1.0314** | **1.2000** | **63.12% [62.42, 63.82]** | **1.1037** | **+1.73pp [1.27, 2.20]** | **+0.76pp [0.41, 1.15] / -0.0325 [-0.0374, -0.0280]** | **77.90% (0.7494)** | **83.90% (0.5296)** |
| `full_nc3_base_ep5` *(5-ep check)* | base `maia3-5m` | 5,096,960 | 5 (2) | 77.4 | 1.0328 | 1.2012 | 63.09% [62.38, 63.76] | 1.1068 | +1.66pp [1.21, 2.12] | +0.69pp [0.28, 1.10] / -0.0287 [-0.0337, -0.0239] | 78.38% (0.7474) | 83.90% (0.5308) |

*All-moves test reference (including off-repertoire White moves 1–10): `generic` 57.51% (NLL 1.2973), `head_nc3` 61.22% (1.2122), `last2_nc3` 61.43% (1.2194), `last4_nc3` 61.68% (1.2162), `full_nc3` 61.86% (1.2179), `full_nc3_base` 61.92% (1.2261), `full_nc3_base_ep5` 61.91% (1.2221).*

---

## Paired Comparisons (2,000 Game-Clustered Bootstrap Resamples)

| Comparison (`A - B`) | Headline Δ Top-1 [95% CI] | Headline Δ NLL [95% CI] | Moves 11+ Δ Top-1 [95% CI] | Moves 11+ Δ NLL [95% CI] |
| --- | --- | --- | --- | --- |
| `last2_nc3` vs `head_nc3` | +0.28pp [0.04, 0.51] | -0.0192 [-0.0214, -0.0171] | +0.23pp [-0.02, 0.52] | -0.0142 [-0.0163, -0.0122] |
| `last4_nc3` vs `head_nc3` | +0.49pp [0.22, 0.75] | -0.0279 [-0.0312, -0.0247] | +0.40pp [0.10, 0.73] | -0.0229 [-0.0261, -0.0197] |
| `full_nc3` vs `head_nc3` | +0.67pp [0.36, 0.98] | -0.0305 [-0.0347, -0.0264] | +0.61pp [0.24, 0.99] | -0.0258 [-0.0302, -0.0216] |
| **`full_nc3_base` vs `head_nc3`** | **+0.86pp [0.53, 1.18]** | **-0.0363 [-0.0408, -0.0318]** | **+0.76pp [0.41, 1.15]** | **-0.0325 [-0.0374, -0.0280]** |
| `full_nc3` vs `full_nc3_base` | -0.19pp [-0.41, 0.03] | +0.0058 [0.0039, 0.0077] | -0.15pp [-0.40, 0.10] | +0.0067 [0.0046, 0.0088] |
| `full_nc3_base_ep5` vs `full_nc3_base` | -0.03pp [-0.24, 0.18] | +0.0032 [0.0015, 0.0046] | -0.07pp [-0.31, 0.17] | +0.0038 [0.0020, 0.0056] |

Key takeaways:
1. **Backbone adaptation is real and monotonic:** every step from `head_nc3` → `last2_nc3` → `last4_nc3` → `full_nc3` → `full_nc3_base` improves both validation and test moves-11+ NLL with CIs strictly excluding zero.
2. **One-stage from base beats two-stage head-init:** `full_nc3_base` beats `full_nc3` by `-0.0067 [-0.0088, -0.0046]` on moves-11+ NLL (`-0.0058` headline NLL), showing that warming the head first at `3e-4` slightly hurts full-network co-adaptation.
3. **LoRA skipped (revisited in Round 9 Step 9) & 3 epochs confirmed optimal for full fine-tune:** `full_nc3_base` improved monotonically across epochs 1–3 (`m11_nll`: `1.2097 → 1.2003 → 1.2000`; overall `val NLL`: `1.0414 → 1.0319 → 1.0314`), and beat `last4_nc3` by `-0.0137` on `val m11_nll`. In the 5-epoch check (`full_nc3_base_ep5`), validation was best at epoch 2 (`m11_nll`: `1.2113 → 1.2012 → 1.2018 → 1.2060 → 1.2069`; overall `val NLL`: `1.0428 → 1.0328 → 1.0330 → 1.0371 → 1.0362`) and worsened clearly at epochs 4–5, favoring the tighter 3-epoch cosine decay.

---

## Per-Move-Number Test Table (Headline Positions, `n = 25,803`)

| Moves | Positions | Generic Top-1 (NLL) | `head_nc3` Top-1 (Δ vs Gen) | `full_nc3_base` Top-1 (Δ vs Gen) | `full_nc3_base` NLL (Δ vs Gen) |
| --- | ---: | --- | --- | --- | --- |
| 1–5 | 2,394 | 68.30% (1.1849) | 94.61% (+26.31) | **95.28% (+26.98)** | 0.2036 (-0.9813) |
| 6–10 | 2,375 | 54.23% (1.3427) | 67.83% (+13.60) | **69.81% (+15.58)** | 0.9540 (-0.3887) |
| 11–15 | 3,647 | 53.55% (1.4135) | 54.98% (+1.43) | **57.20% (+3.65)** | 1.2835 (-0.1300) |
| 16–20 | 3,472 | 55.01% (1.3385) | 55.85% (+0.84) | **57.00% (+1.99)** | 1.2745 (-0.0640) |
| 21–30 | 5,685 | 56.82% (1.3029) | 57.31% (+0.49) | **57.68% (+0.86)** | 1.2598 (-0.0431) |
| 31–40 | 3,837 | 58.30% (1.2246) | 59.58% (+1.28) | **59.94% (+1.64)** | 1.1769 (-0.0477) |
| 41+ | 4,393 | 60.44% (1.1682) | 61.46% (+1.02) | **61.55% (+1.11)** | 1.1247 (-0.0435) |

---

## WDL Value-Head Drift Check (vs. Generic `maia3-5m` on Headline Test Positions)

Because `ThinkTimeMLP` consumes `wdl_win_prob` and resignation triggers at `wdl_win_prob < 0.03`, we monitored WDL drift across backbone unfreezing:

| arm | mean `|Δwin_prob|` | p95 `|Δwin_prob|` | Pearson `r` | `<0.03` disagree % |
| --- | ---: | ---: | ---: | ---: |
| `head_nc3` | 0.00014 | 0.00032 | 1.0000 | 0.00% |
| `last2_nc3` | 0.01595 | 0.03942 | 0.9960 | 0.06% |
| `last4_nc3` | 0.02804 | 0.07167 | 0.9904 | 0.07% |
| `full_nc3` | 0.03537 | 0.09460 | 0.9839 | 0.07% |
| `full_nc3_base` | 0.03685 | 0.10013 | 0.9767 | 0.08% |
| `full_nc3_base_ep5` | 0.04184 | 0.10887 | 0.9766 | 0.07% |

Drift remains small even on full fine-tuning (`r = 0.977`, `0.08%` disagreement at the `<0.03` resignation threshold), so no auxiliary value-preservation loss is required.
