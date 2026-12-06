# Accuracy Ceiling Math & Maia-3 Scaling Learnings (`5M` vs. `23M` vs. `79M`)

This document captures two key research learnings from evaluating the personal 3+0 blitz clone on the 13,047-game archive (`25,803` untouched headline test moves):

1. **Zero-shot scaling (`maia3-5m` → `maia3-23m` → `maia3-79m`):** How much extra move-prediction signal larger base Maia-3 checkpoints contain, why they cannot ship directly to a static browser bundle (`< 25 MiB`), and why they are strong candidates for **offline teacher distillation** into the `20.16 MiB` `5M` browser student.
2. **Mathematical Bayes Accuracy Ceiling ($A^*$):** Four independent statistical / information-theoretic estimators of the irreducible blitz randomness floor and the true upper bound on single-move top-1 accuracy.

All runs are tracked in `results/runs.json` and `results/RUNS.md`.

---

## 1. Zero-Shot Scaling Ladder (`maia3-5m` → `maia3-23m` → `maia3-79m`)

All three upstream `CSSLab/maia3` checkpoints share the exact same 8-ply board tokenization (`history=8`, `4,352` move-logit schema), so they were scored zero-shot on the identical bit-packed untouched `test.jsonl` cache at the pipeline's standard `+200` rating offset (`pipeline/common.py`), alongside our fine-tuned `5M` champion (`full_nc3_kl010_all`).

### 1.1 Browser Feasibility Audit

| Model | Total Params | FP32 ONNX | FP16 ONNX | Dynamic INT8 (est.) | 1-Pos CPU Latency | Static Browser Hosting (`<= 25 MiB` cap) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`maia3-5m`** *(shipped)* | `5,096,960` | **`20.16 MiB`** | `10.08 MiB` | `6.47 MiB` *(missed 99% parity)* | **`9.7 ms`** | **Ships FP32 cleanly** |
| `maia3-23m` *(skipped for shipping)* | `22,936,580` (`4.5×`) | `87.5 MiB` | `43.7 MiB` | `~27.1 MiB` | `18.8 ms` (`~2×`) | Exceeds `25 MiB` cap even in INT8 |
| `maia3-79m` *(skipped for shipping)* | `78,899,716` (`15.5×`) | `301.0 MiB` | `150.5 MiB` | `~85–149 MiB` | **`47.4 ms`** (`4.9×`) | Impossible as a single static file (`12×` cap) |

### 1.2 Zero-Shot Accuracy & NLL on Untouched `test.jsonl` (`+200` Offset)

*(Val Elo-offset sanity check: `23M` peaked at `+0/+100` (`58.83%` / `1.2426` NLL vs. `58.18%` / `1.2499` at `+200`), and `79M` peaked at `+0/+100` (`59.39%` / `1.2260` NLL vs. `58.58%` / `1.2340` at `+200`); on test, `79M` at `+0` scored `59.41%` / `1.2273` vs. `59.47%` / `1.2282` at `+200`.)*

| Slice (`n` moves) | `maia3-5m` Zero-Shot | `maia3-23m` Zero-Shot | **`maia3-79m` Zero-Shot** | Δ `79M − 5M` | Δ `79M − 23M` [95% CI] | Fine-Tuned `5M KL+WDL` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Headline (`25,803`)** | `57.78%` (`1.2814`) | `58.87%` (`1.2447`) | **`59.47%`** (`1.2282`) | `+1.69pp` | `+0.60pp [+0.29, +0.90]` | **`63.28%`** (`1.1013`) |
| **All moves (`28,484`)** | `57.52%` (`1.2973`) | `58.56%` (`1.2627`) | **`59.08%`** (`1.2475`) | `+1.56pp` | `+0.51pp [+0.23, +0.80]` | **`62.07%`** (`1.1536`) |
| **Moves 11+ (`21,034`)** | `56.98%` (`1.2855`) | `58.19%` (`1.2425`) | **`58.90%`** (`1.2242`) | `+1.92pp` | `+0.71pp [+0.37, +1.09]` | `58.89%` (`1.2183`) |
| **Opening 1–10 (`4,769`)** | `61.29%` (`1.2634`) | `61.90%` (`1.2542`) | `62.00%` (`1.2459`) | `+0.71pp` | `+0.10pp [-0.29, +0.55]` | **`82.64%`** (`0.5851`) |
| **Middlegame (`11,469`)** | `54.84%` (`1.3673`) | `55.63%` (`1.3235`) | **`56.60%`** (`1.3049`) | `+1.75pp` | `+0.97pp [+0.54, +1.44]` | **`56.94%`** (`1.2863`) |
| **Endgame (`9,565`)** | `59.55%` (`1.1874`) | `61.25%` (`1.1454`) | **`61.66%`** (`1.1275`) | **`+2.11pp`** | `+0.41pp [-0.12, +0.94]` | `61.23%` (`1.1368`) |
| **Seen `>=5` (`2,683`)** | `63.81%` (`1.2259`) | `64.78%` (`1.2195`) | `64.74%` (`1.2115`) | `+0.93pp` | `-0.04pp [-0.48, +0.42]` | **`94.41%`** (`0.2413`) |
| **Novel `<5` (`23,120`)** | `57.08%` (`1.2879`) | `58.19%` (`1.2476`) | **`58.86%`** (`1.2302`) | `+1.78pp` | `+0.67pp [+0.34, +1.01]` | **`59.67%`** (`1.2011`) |
| **Think `>8s` (`2,222`)** | `33.93%` (`1.9932`) | `34.88%` (`1.9467`) | **`36.14%`** (`1.9157`) | **`+2.21pp`** | `+1.26pp [+0.13, +2.40]` | `36.54%` (`1.9303`) |

### 1.3 Per-Move-Number Zero-Shot Scaling (`5M` → `23M` → `79M`)

| Moves | `maia3-5m` Zero-Shot | `maia3-23m` Zero-Shot | `maia3-79m` Zero-Shot (NLL) | Fine-Tuned `5M KL+WDL` |
| --- | ---: | ---: | ---: | ---: |
| 1–5 | `68.30%` | `69.76%` | `69.38%` (`1.1683`) | **`95.41%`** |
| 6–10 | `54.23%` | `53.98%` | `54.57%` (`1.3240`) | **`69.77%`** |
| 11–15 | `53.52%` | `54.40%` | `54.57%` (`1.3741`) | **`57.09%`** |
| 16–20 | `55.01%` | `55.99%` | `56.94%` (`1.2783`) | **`57.11%`** |
| 21–30 | `56.83%` | `57.38%` | **`58.50%`** (`1.2348`) | `57.98%` |
| 31–40 | `58.33%` | `60.05%` | `60.23%` (`1.1587`) | **`60.39%`** |
| **41+** | `60.44%` | `62.49%` | **`63.40%`** (`1.1006`) | `61.67%` |

### 1.4 Orthogonal Signal Check (Untrained Teacher Blend With `5M KL+WDL`)

Blending `(1 - w) * logP(5M KL+WDL) + w * logP(zero-shot teacher)` with **zero fine-tuning** on the larger models measures how much complementary general chess knowledge they add on top of the personalized `5M` student:

| Blend | Headline Top-1 (NLL) | Moves 11+ Top-1 (NLL) | Novel `<5` Top-1 (NLL) |
| --- | ---: | ---: | ---: |
| `5M KL+WDL` alone (`w=0.0`) | `63.28%` (`1.1013`) | `58.89%` (`1.2183`) | `59.67%` (`1.2011`) |
| `+ 23M zero-shot` (`w=0.3` / `w=0.5`) | `63.77%` (`1.0930` @ `w=0.2`) | `59.55%` / `59.73%` (`1.1951`) | `60.25%` / `60.36%` (`1.1823`) |
| **`+ 79M zero-shot`** (`w=0.3` / `w=0.5`) | **`63.94%`** @ `w=0.4` (**`1.0877`** @ `w=0.3`) | `59.75%` / **`59.94%`** (**`1.1826`**) | `60.42%` / **`60.60%`** (**`1.1720`**) |

**Key scaling learnings:**
- Scaling from `5M → 23M → 79M` has **not plateaued**: `+1.09pp` (`4.5×` params) and another `+0.60pp` (`3.4×` params), with the biggest gains past move 20 and on deep thinks (`>8s`: `+2.21pp`, `1.9157` NLL beating fine-tuned `5M`'s `1.9303`).
- Zero-shot `79M` **ties fine-tuned `5M` on Moves 11+ (`58.90%` vs. `58.89%`)** and **beats it in endgames (`61.66%` vs. `61.23%`) and Moves 41+ (`63.40%` vs. `61.67%`)** without seeing a single game from the player — because general human tactical/endgame understanding dominates late-game accuracy once out of opening repertoire.
- Blending untrained `79M` with fine-tuned `5M` adds **`+0.66pp` headline / `+1.05pp` Moves 11+ / `+0.93pp` novel `<5`** (`-0.0357` NLL on Moves 11+), showing `maia3-79m` carries real orthogonal late-game chess knowledge.

### 1.5 `79M → 5M` Knowledge Distillation Test (Strict Validation-Only Selection)

Tested whether precomputing `maia3-79m`'s exact top-64 legal move & WDL distributions across all `419,455` training rows (`data/encoded_cache/teacher_79m_train.npz`, `104.8 MiB`, `1.000000` mean probability mass captured) and distilling into the `5M` student could transfer `79M`'s late-game lift without increasing browser size. All 5 distillation arms were evaluated strictly on `val.jsonl` using the repaired fail-closed validation-only `pipeline/benchmark_arm.py` harness (zero locked `test.jsonl` access):

| Arm (`teacher = maia3-79m`, `wdl_kl = 0.5`) | `kl_open` / `kl_m11` | **Val m11 NLL** | **Val NLL** | Paired Val m11 Δ vs. `full_nc3_kl010_all` | 2k Startpos [CI] | 1k Val Move-11 (Δ Champ) | Startpos / Val Move-11 `\|c-1\|` | Verdict |
| --- | :---: | ---: | ---: | --- | --- | --- | :---: | :---: |
| **`full_nc3_kl010_all`** *(5M base anchor, champ)* | `0.10 / 0.10` | `1.1976` | `1.0344` | ref | `47.98% [46.02, 50.02]` | `46.95%` (ref) | `0.310` / — | **`chosen`** |
| `full_nc3_distill79m_kl010` | `0.10 / 0.10` | `1.1976` | `1.0343` | *(tied val)* | — | — | — | `rejected` |
| `full_nc3_distill79m_kl015` | `0.15 / 0.15` | `1.1974` | `1.0373` | `-0.01pp` / `-0.0002` NLL | `47.85% [45.75, 49.80]` | `48.70%` (`+1.75pp`) | `0.288` / `0.498` *(med `0.502`)* | `rejected` |
| `full_nc3_distill79m_op005_m20` | `0.05 / 0.20` | `1.1975` | `1.0313` | `+0.00pp` / `-0.0000` NLL | `47.50% [45.42, 49.43]` | `49.80%` (`+2.85pp`) | `0.347` / `0.346` *(med `0.654`)* | `rejected` |
| `full_nc3_distill79m_op005_m45` | `0.05 / 0.45` | `1.1999` | `1.0333` | *(worse val m11)* | — | — | — | `rejected` |
| `full_nc3_distill79m_op005_m90` | `0.05 / 0.90` | `1.2070` | `1.0391` | *(worse val m11)* | — | — | — | `rejected` |

**Why frozen `79M → 5M` distillation failed to beat `full_nc3_kl010_all`:**
1. **Capacity bottleneck, not missing data:** `maia3-5m` (`dim_vit=256`) was already pretrained on millions of games. Its endgame/deep-think gap to `maia3-79m` (`dim_vit=1024`) reflects 16× smaller hidden/attention width — 3 epochs of soft labels on 419k personal positions cannot compress a 79M Chessformer's lookahead into 5M parameters (`val m11 NLL` moved at most `-0.0002`, statistical noise).
2. **Generic teacher pulls away from personal style:** Higher `kl_m11` (`0.45`, `0.90`) degraded `val m11 NLL` monotonically (`1.1974 → 1.1999 → 1.2070`), and even at light weights (`kl015`, `op005_m20`) the `79M` teacher raised `val_move11` playing strength (`+1.75pp` to `+2.85pp`, up to `49.80%`) **by pulling post-opening style halfway back toward generic Maia** (val move-11 closeness dropped to `0.502` and `0.654`).
3. **Locked test set stayed untouched:** All 5 rejected arms were eliminated strictly on validation without ever evaluating `data/test.jsonl`.

### 1.6 Full `Maia3-79M` Server-Scale Fine-Tuning (`full79m_nc3_kl010`)

To separate the `5M` capacity ceiling from the intrinsic blitz ceiling, we fine-tuned the full **`maia3-79m`** model (`76,794,368` trainable / `78,899,716` total params, `bs=128×4=512`, `bf16` AMP on local RTX 3080, `~7.4 min/epoch`) with KL+WDL anchoring against the precomputed frozen `79M` teacher cache (`--white-move2 Nc3`). Strictly on validation, `full79m_nc3_kl010` (`kl=0.10`, `backbone_lr=7.5e-6`, `head_lr=5e-5`, best ep2: **`val_nll 0.9797`**, **`val m11_nll 1.1279`**, `val top1 67.28%`) beat the stronger-KL 2-epoch tuning arm `full79m_nc3_kl020_ep2` (`kl=0.20`, `backbone_lr=5e-6`: `val_nll 0.9953`, `val m11_nll 1.1356`, `val top1 66.90%`, `rejected` on val).

Scoring the validation winner **`full79m_nc3_kl010`** once on untouched locked `data/test.jsonl` (`25,803` headline moves):

| Slice (`test.jsonl`) | Browser `5M` (`full_nc3_kl010_all`) | **Server `79M` (`full79m_nc3_kl010`)** | Paired `79M − 5M` [95% CI] |
| --- | ---: | ---: | ---: |
| **Headline (`n = 25,803`)** | `63.28%` (`1.1013` NLL) | **`65.07%`** (`1.0433` NLL) | **`+1.79pp [+1.41, +2.19]`** / **`-0.0580` NLL** |
| **Moves 11+ (`n = 21,034`)** | `58.89%` (`1.2183` NLL) | **`60.97%`** (`1.1495` NLL) | **`+2.08pp [+1.63, +2.54]`** / **`-0.0688` NLL** |
| **Opening (`1–10`)** | `82.64%` (`0.5851` NLL) | **`83.16%`** (`0.5747` NLL) | `+0.52pp [+0.04, +1.00]` / `-0.0104` NLL |
| **Middlegame** | `56.94%` (`1.2863` NLL) | **`58.91%`** (`1.2142` NLL) | **`+1.97pp [+1.34, +2.59]`** / **`-0.0721` NLL** |
| **Endgame** | `61.23%` (`1.1367` NLL) | **`63.45%`** (`1.0718` NLL) | **`+2.22pp [+1.52, +2.90]`** / **`-0.0649` NLL** |
| **Familiar (`seen >= 5`)** | `94.41%` (`0.2412` NLL) | **`94.71%`** (`0.2429` NLL) | `+0.30pp [-0.04, +0.67]` *(already solved by 5M)* |
| **Novel (`seen < 5`)** | `59.67%` (`1.2011` NLL) | **`61.63%`** (`1.1361` NLL) | **`+1.97pp [+1.51, +2.38]`** / **`-0.0650` NLL** |
| **Deep thinks (`>8s`)** | `36.54%` (`1.9303` NLL) | **`37.80%`** (`1.8343` NLL) | `+1.26pp [-0.27, +2.79]` / **`-0.0960` NLL** |

- **Proof of capacity wall:** Fine-tuning `79M` itself improved `val m11 NLL` by **`-0.0697`** (`1.1976 → 1.1279`) — **`350×`** larger than distilling `79M → 5M` (`-0.0002`) — confirming that `5M`'s post-opening plateau was a genuine representation-capacity limit, not missing training data.
- **Browser vs. Server tradeoff:** `5M` (`20.16 MiB`, `9.7 ms` CPU, `$0` server cost) already captures **75%** of the total accuracy jump (`+5.50pp` of `+7.30pp`) and **99%** of opening repertoire memorization (`94.41%` vs. `94.71%`). Server `79M` (`301.0 MiB` FP32, `47.4 ms` CPU) doubles post-opening personalization (`+1.91pp → +3.99pp` moves 11+), closes ~`30%` of the remaining distance to the `~69%` blitz Bayes ceiling, plays `55.60%` startpos / `54.60%` move-11 vs. generic `5M` (`43.50%` vs. generic `79M`), and keeps move-11 style cleanly `IN_BAND` (`1.228`, `0` overshoots) with natural `99.2%` `2.Nc3` and `94.7%` `1...g6`.

---

## 2. Mathematical Upper Bound on Blitz Accuracy (Bayes Ceiling $A^*$)

In any board position $x$, a human blitz player does not play deterministically — they draw from an unknown personal move distribution $p^*(m \mid x)$. Even an **omniscient Bayes-optimal oracle** that knows $p^*(\cdot \mid x)$ exactly can at best output $\arg\max_m p^*(m \mid x)$, achieving:

$$A^* = \mathbb{E}_X\!\left[\max_m p^*(m \mid X)\right]$$

Because most middlegame/endgame positions occur only once, $p^*(m \mid x)$ cannot be read off directly everywhere. We bound and estimate $A^*$ using **four independent methods** on the 13,047-game archive (under the same `--white-move2 Nc3` headline scope).

### Method 1 — Exact Self-Agreement Collision Theorem (Distribution-Free Sandwich Bound)

Whenever the player reached the exact same canonical 4-field FEN $n \ge 2$ times, the **unbiased pairwise self-agreement (collision) probability** — the chance the player plays the same move as *themselves* on two separate visits — is:

$$\hat{C}_2(x) = \frac{\sum_m c_m(c_m - 1)}{n(n - 1)}, \qquad \mathbb{E}\!\left[\hat{C}_2(x)\right] = \sum_m p^*(m \mid x)^2 = C_2(x)$$

For **any** discrete probability distribution on any number of legal moves, a distribution-free sandwich inequality holds:

$$C_2(x) \le \max_m p^*(m \mid x) \le \sqrt{C_2(x)}$$

Taking the square root of the group average $\mathbb{E}[\hat{C}_2]$ remains a strict upper bound even at $n=2$ by Cauchy–Schwarz ($\mathbb{E}[p_{\max}] \le \mathbb{E}[\sqrt{C_2}] \le \sqrt{\mathbb{E}[C_2]}$). When probability mass splits mainly across 2 candidate moves, the exact peak is tighter:

$$p_{\max}^{\text{bin}} = \frac{1 + \sqrt{\max(0, 2 C_2 - 1)}}{2}$$

To avoid downward bias from 2021-to-2026 rating growth (650 → 1660 Elo), we compute both **modern-era repeats (last 3,000 games, ~1550–1660 Elo)** and **all-archive repeats (13,047 games)**:

| Repeat-Position Slice | Modern 3k: $C_2$ / 2-Move Peak / $\sqrt{C_2}$ | All 13k: $C_2$ / 2-Move Peak / $\sqrt{C_2}$ | `full_nc3_kl010_all` (Test) |
| --- | ---: | ---: | ---: |
| **Opening repeats** | `88.77%` / `94.03%` / `94.22%` | `81.88%` / `89.92%` / `90.49%` | `82.64%` *(all openings, incl. novel)* |
| **Middlegame repeats** | `47.81%` / `69.15%` / `69.15%` | `45.47%` / `67.43%` / `67.43%` | `56.94%` |
| **Endgame repeats** | `54.35%` / `64.74%` / `73.72%` | `48.85%` / `69.90%` / `69.90%` | `61.23%` |
| **Moves 11+ `<=0.2s` reflex** | `83.33%` / `90.82%` / `91.29%` | `77.01%` / `86.75%` / `87.76%` | `90.37%` |
| **Moves 11+ `0.2–1s` instinct** | `62.90%` / `75.40%` / `79.31%` | `59.52%` / `71.82%` / `77.15%` | `80.02%` |
| **Moves 11+ `1–3s` blitz flow** | `53.41%` / `63.06%` / `73.08%` | `47.83%` / `69.16%` / `69.16%` | `66.50%` |
| **Moves 11+ `3–8s` calculation** | `42.25%` / `65.00%` / `65.00%` | `36.00%` / `60.00%` / `60.00%` | `50.35%` |
| **Moves 11+ `>8s` deep think** | **`23.08%`** / **`48.04%`** / **`48.04%`** | **`21.43%`** / **`46.29%`** / **`46.29%`** | `36.54%` |
| **Moves 11+ (think-time matched)** | `48.84%` / **`64.72%`** / **`69.25%`** | `43.68%` / **`64.73%`** / **`65.42%`** | **`58.89%`** |
| **Full Headline (combined)** | `56.22%` / **`70.14%`** / **`73.87%`** | `50.74%` / **`69.38%`** / **`70.05%`** | **`63.28%`** |

*(Caveat: post-move-10 boards that repeat identically tend to be slightly more forcing than one-off chaotic middlegames, and $\sqrt{C_2}$ is the loose Cauchy–Schwarz extreme. Restricting to rare `n=2..4` repeats gives almost identical bounds: `69.39%` moves 11+ / `73.98%` headline in the modern era. Real $A^*$ on unseen blitz moves therefore sits tightly around **`~68–71%` headline** and **`~64–66%` moves 11+**.)*

### Method 2 — Out-of-Sample Empirical Past-Self Oracle (`train+val → test`)

On untouched test positions that already appeared $n \ge k$ times in `train+val`, predicting the player's literal historical modal move requires zero neural-network generalization and converges to the Bayes ceiling as $k$ grows:

| Train+Val Familiarity Bucket | Test Positions ($n$) | Past-Self Oracle (Mode) | Pair-Match $C_2$ ($\sqrt{C_2}$) | `full_nc3_kl010_all` | Gap (Oracle − Model) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `n == 1` | `310` | `63.23%` | `63.23%` (`79.51%`) | **`70.00%`** | `-6.77pp` *(model generalizes)* |
| `n in 2..4` | `358` | `72.35%` | `69.58%` (`83.41%`) | **`79.05%`** | `-6.70pp` *(model generalizes)* |
| **`n >= 5` (`seen_ge5`)** | `2,717` | **`94.30%`** | `89.00%` (`94.34%`) | **`94.15%`** | **`+0.15pp`** |
| **`n >= 10`** | `2,456` | **`95.68%`** | `90.58%` (`95.17%`) | **`95.64%`** | **`+0.04pp`** |
| **`n >= 20`** | `2,185` | **`96.66%`** | `92.18%` (`96.01%`) | **`96.61%`** | **`+0.05pp`** |
| **`n >= 50`** | `1,777` | `98.03%` | `94.31%` (`97.12%`) | **`98.31%`** | **`-0.28pp`** *(recency wins)* |

**Key learning:** On familiar positions (`seen >= 5`), `full_nc3_kl010_all` is already at **99.8% of the Bayes limit** (`0.04–0.15pp` gap). Virtually **100% of remaining accuracy headroom lives in novel/post-opening positions**.

### Method 3 — Calibrated Model Lower Bound & Effective Branching Factor

On headline test moves (`n = 25,803`), `full_nc3_kl010_all` has an Expected Calibration Error (**ECE**) of just **`1.090%`**:
- Predicted $\mathbb{E}[\max_m \hat{p}] = \mathbf{63.84\%}$ vs. measured Top-1 **`63.28%`** (by Jensen's inequality on convex $\max$, a calibrated model's $\mathbb{E}[\max \hat{p}]$ is a lower bound on $A^*$).
- Measured NLL **`1.1013`** vs. predicted Shannon entropy $\mathbb{E}[H(\hat{p})] = \mathbf{1.0950}$ nats $\implies$ effective branching factor $e^{1.095} = \mathbf{2.99}$ equally plausible moves per position (`2.02` opening, `3.48` middlegame, `3.04` endgame, **`4.54`** on `>8s` deep thinks).
- Top-K coverage: **Top-1 `63.28%`**, **Top-2 `79.67%`**, **Top-3 `87.01%`**, **Top-5 `93.91%`** (only `0.74%` of positions are forced 1-legal-move turns; median `32` legal moves).

### Method 4 — Power-Law Data Asymptote ($N \to \infty$)

Fitting $A(N) = A_\infty - c N^{-\alpha}$ and $\text{NLL}(N) = H_\infty + c N^{-\alpha}$ to the measured learning curve (`2k → 4k → 8k → 11.5k` games in `results/runs.json`):
- `val m11 NLL`: `1.2077 → 1.2034 → 1.1994 → 1.2000` $\implies$ asymptote **$1.1970$** (`0.0030` remaining).
- `test headline Top-1`: `62.87% → 62.91% → 63.11% → 63.12%` $\implies$ asymptote **`~63.63%`** (`+0.51pp` remaining).

**Key learning:** Collecting tens of thousands more games from the same player will barely move a `5M` SFT model. The remaining **~5–8pp** gap between `63.3%` and the `~68–71%` Bayes ceiling splits into:
1. **Stronger general chess / endgame representation** (demonstrated directly by zero-shot `23M` / `79M` scaling and blending).
2. **Unobservable human state** not present in an 8-ply board tensor (in-game clock pressure, tilt/momentum, mouse premove intent, and multi-move calculation plans carried over from earlier turns).

---

## 3. Strategic Engineering Takeaways

1. **Familiar positions are solved** (`94.2%` vs. `94.3%` Past-Self Oracle). Don't chase more opening memorization or more training epochs.
2. **Do not ship `23M` or `79M` directly in the browser:** Even aggressive quantization breaks the `25 MiB` Cloudflare Pages limit (`27.1 MiB` for `23M` INT8, `>80 MiB` for `79M`) and slows single-threaded mobile WASM by `2×–6×`.
3. **Frozen `79M → 5M` distillation hit the 5M capacity wall (`-0.0002` val m11 NLL), whereas fine-tuning `79M` directly unlocked `-0.0697` val m11 NLL (`65.07%` headline, `+3.99pp` moves 11+, `63.45%` endgame).** Keep `full_nc3_kl010_all` (`5M` KL+WDL, `20.2 MiB`, `75%` of total gain) as the browser champion, and report `full79m_nc3_kl010` (`301 MiB`) as the server-scale benchmark.
4. **Behavioral fidelity delivered the biggest browser-friendly jump:**
   - **Sequential human timing (`ThinkTimeGRU` v3 — DONE in v2.1):** Fixing the move-1 train/inference mismatch and upgrading to a stateful 32-feature Causal GRU + `K=3` MDN cut held-out test NLL from `0.0410 → 0.0146`, collapsed validation Player-vs-Clone AUC from `0.9429 → 0.5846`, and slashed locked-test PvC AUC from `0.9523 → 0.7477` (`-0.2046`).
   - **Opening diversity audit:** Modern `val.jsonl` actually has `100.0%` `2.Nc3` (`~93%` is a 6-year average), matching the clone's `99.7%` and `AGENTS.md`'s standing `--white-move2 Nc3` rule unless the owner chooses to relax it.
   - **Next frontier:** Clock-conditioned move policy (feeding own/opponent clock directly during training rather than only shifting Elo/temperature post-hoc at low clocks).
