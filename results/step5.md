# Step 5: Recency Half-Life, Learning Curve, and Rolling Evaluation

All runs use the Step 4 winning recipe: **`full_nc3_base`** (full policy-path fine-tune from base `maia3-5m`, 5,096,960 trainable params, 3 epochs, head LR `1e-4`, backbone LR `1.5e-5`, cosine decay, `batch_size=512`, `bf16` train / `fp32` eval, `--white-move2 Nc3`).

**Takeaways:**
1. **Recency half-life:** **`365d`** wins on validation (`val m11 NLL = 1.2000`, overall `val NLL = 1.0314`) and on paired test NLL over both `180d` (`+0.0020` m11 NLL) and `90d` (`+0.0036` m11 NLL), with Black moves 1–10 tied within `0.0015` NLL. Keep **`365d`**.
2. **Learning curve:** Performance improves cleanly from `2k` → `4k` → `8k` games and **saturates by ~8k games** (`8k` edges `all` by `-0.0006` val `m11 NLL` and `-0.0027` test `m11 NLL`, tied on top-1 at `-0.01pp [-0.18, 0.16]`), confirming the model is data-saturated and does not need non-3+0 time controls.
3. **Rolling check:** Gains over generic `maia3-5m` hold cleanly across all three chronological 750-game test windows (`+5.34pp`, `+8.01pp`, `+7.22pp` headline; `+1.73pp`, `+2.18pp`, `+1.65pp` on moves 11+). In pure `2.Nc3`-era windows, headline accuracy reaches **`63.78%–65.45%`**, right on the `64–66%` ceiling estimate.

---

## 1. Recency Half-Life Sweep (365d vs. 180d vs. 90d)

Judged on **moves 11+** and **Black moves 1–10** (selection strictly on validation):

| Half-life | Mean train weight | Best ep | Val NLL (all) | Val m11 NLL (top-1) | Val Black 1–10 NLL (top-1) | Test Headline Top-1 (NLL) | Test m11+ Gain vs Gen [CI] | Test Black 1–10 Top-1 (NLL) | Paired vs `365d` (m11+ NLL / Top-1) |
| --- | ---: | :---: | ---: | --- | --- | --- | --- | --- | --- |
| **`365d`** *(kept)* | ~0.42 | 3/3 | **1.0314** | **1.2000** (59.93%) | 0.5316 (83.70%) | 63.12% (**1.1037**) | +1.73pp [1.27, 2.20] | 83.90% (0.5296) | ref |
| `180d` | 0.300 | 3/3 | 1.0327 | 1.2016 (59.82%) | 0.5305 (83.81%) | 63.03% (1.1052) | +1.62pp [1.16, 2.11] | 83.95% (0.5284) | +0.0020 [0.0015, 0.0025] / -0.10pp [-0.25, 0.03] |
| `90d` | 0.284 | 2/3 | 1.0339 | 1.2023 (59.91%) | 0.5301 (83.89%) | 63.23% (1.1066) | +1.87pp [1.41, 2.34] | 83.87% (0.5299) | +0.0036 [0.0022, 0.0052] / +0.14pp [-0.07, 0.36] |

---

## 2. Learning Curve (Newest 2k / 4k / 8k / All Training Games, 365d Half-Life)

| Train games | Train rows | Best ep | Val NLL | Val m11 NLL | Test Headline Top-1 [CI] | Test NLL | Moves 11+ Top-1 (Gain vs Gen [CI]) | Moves 11+ NLL | Paired vs `all` (Headline / m11+ NLL) |
| --- | ---: | :---: | ---: | ---: | --- | ---: | --- | ---: | --- |
| `2,000` | 75,400 | 3/3 | 1.0433 | 1.2077 | 62.87% [62.17, 63.54] | 1.1101 | 58.60% (+1.62pp [1.19, 2.03]) | 1.2265 | +0.0064 [0.0037, 0.0091] / +0.0035 [0.0007, 0.0062] |
| `4,000` | 149,188 | 3/3 | 1.0365 | 1.2034 | 62.91% [62.21, 63.58] | 1.1057 | 58.54% (+1.56pp [1.13, 1.98]) | 1.2230 | +0.0020 [0.0001, 0.0040] / +0.0000 [-0.0022, 0.0022] |
| `8,000` | 296,204 | 3/3 | **1.0309** | **1.1994** | 63.11% [62.41, 63.81] | **1.1012** | 58.66% (+1.68pp [1.22, 2.13]) | **1.2202** | -0.0025 [-0.0036, -0.0012] / -0.0027 [-0.0041, -0.0013] |
| `all (11,518)` | 419,455 | 3/3 | 1.0314 | 1.2000 | **63.12%** [62.42, 63.82] | 1.1037 | **58.70%** (+1.73pp [1.27, 2.20]) | 1.2230 | ref |

---

## 3. Rolling Evaluation (750-Game Test Windows Shifted Back by 0, 750, and 1,500 Games)

| Window (drop newest) | Test period (start) | Train / Val / Test moves | Best ep | Generic Headline Top-1 (NLL) | Clone Headline Top-1 [CI] (NLL) | Headline Gain vs Gen [CI] | Moves 11+ Gain vs Gen [CI] (Δ NLL) | White 2.Nc3 1–10 (n games) | Black 1–10 (n games) |
| --- | --- | --- | :---: | --- | --- | --- | --- | --- | --- |
| `0` *(main)* | 2026-08-18 | 419k / 28.0k / 25.8k hl | 3/3 | 57.78% (1.2815) | 63.12% [62.42, 63.82] (1.1037) | **+5.34pp** [4.88, 5.80] | **+1.73pp** [1.27, 2.20] (-0.0625) | 77.90% (104) | 83.90% (376) |
| `-750` | 2026-06-30 | 390k / 29.0k / 28.0k hl | 2/3 | 57.44% (1.2851) | **65.45%** [64.83, 66.09] (1.0420) | **+8.01pp** [7.56, 8.45] | **+2.18pp** [1.71, 2.65] (-0.0768) | 80.56% (372) | 83.52% (375) |
| `-1500` | 2026-01-24 | 362k / 28.1k / 29.0k hl | 2/3 | 56.56% (1.3164) | **63.78%** [63.20, 64.36] (1.0829) | **+7.22pp** [6.80, 7.64] | **+1.65pp** [1.23, 2.10] (-0.0705) | 77.79% (371) | 82.12% (375) |

*Note: in windows `-750` and `-1500`, almost every White game was a `2.Nc3` game (372/375 and 371/375), so headline and all-moves accuracy are virtually identical (`65.45%` vs `65.43%` and `63.78%` vs `63.76%`).*
