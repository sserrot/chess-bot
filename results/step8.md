# Step 8: Style Fingerprint Evaluation, Batched Rollouts, Timed 3+0, and Timing Fingerprinter Turing Test

Evaluated style fidelity beyond move-match accuracy at the shipped Step 6 sampling settings (`T = 1.03`, `top_p = 0.95`, matched Elo `1650`, `+200` offset — no temperature/top-p tuning for style) using:
- `pipeline/style_fingerprint.py` (ported from `analysis/scripts/style.py` & `style_agg.py`, dropping the crude `sac` counter, verified to reproduce `analysis/REPORT.md` Section 4 reference values to 0.1%).
- `pipeline/eval_rollouts.py` (12,000 batched GPU rollout games on RTX 3080: 2,000 startpos each for generic control, `release`, and `head_nc3`; 1,000 paired Move-11 games each for generic control, held-out `full_nc3_base`, held-out `head_nc3`, and `release`; plus 2,000 timed 3+0 games on `release` with the Step 7 26-feature `K=3` MDN think-time model).
- `pipeline/eval_timing_fingerprint.py` (Healey-inspired clock-timing sequence fingerprinter Turing test).

---

## 1. Headline Verdict & Release Gate Summary

| Evaluation Axis | Target Gate | `head_nc3` | Held-out `full_nc3_base` | **Shipped `release`** | Status |
| --- | --- | ---: | ---: | ---: | --- |
| Test headline top-1 / moves 11+ gain *(Step 4)* | — | 62.26% / +0.97pp | 63.12% / +1.73pp | *(trained on all)* | — |
| **Startpos match score vs. generic (2,000 games)** | **46%–54% band** | **45.23% [43.23, 47.25]** *(below band)* | — | **47.48% [45.52, 49.38]** *(CI dips below 46%)* | **Measured (~17 Elo softer)** |
| **Startpos high-signal median closeness / `\|c-1\|`** (`n=6` traits `>=3 SE`) | **1.0 target** (`>1.5` = overshoot) | 1.082 / `\|c-1\|` 0.239 *(IN_BAND)* | — | **1.449 [1.24, 1.64] / `\|c-1\|` 0.449** (`retreat` 1.80) | **OVERSHOOT** *(see `step9.md` Step 5)* |
| **Paired Move-11 post-opening median closeness / `\|c-1\|`** (`n=3` traits `>=3 SE`) | **1.0 target** (`>1.5` = overshoot) | 0.884 / `\|c-1\|` 0.326 *(IN_BAND)* | **0.940 / `\|c-1\|` 0.091** *(IN_BAND)* | **1.025 / `\|c-1\|` 0.139** *(IN_BAND)* | **IN_BAND** |
| **Timed 3+0 self-flagging rate (2,000 games, pooled opp clock)** | Realistic vs. real `11.7%–13.2%` | — | — | **14.75%** *(opp 9.10%, total 23.85% vs real 24.93%)* | **Measured (`step9.md` Step 3)** |
| **Direct Player vs. Clone Timing Discriminator** | `0.50` = indistinguishable | — | — | **Test ROC-AUC `0.9537 [0.941, 0.965]`** *(shuffled `0.560`)* | **Distinguishable (`step9.md` Step 4)** |

*\*Updated in Round 9 Steps 5–6 (`results/step9.md`): (1) Repertoire-matching the player reference to `2.Nc3` + `1...g6` (`n=2,714`) barely shifts startpos overshoot (`1.449 -> 1.428`, `retreat_pct` still `1.803`), so startpos overshoot reflects full-game mode amplification rather than repertoire mismatch; starting cold at move 11 lands close to `1.0` (`\|c-1\| = 0.091` held-out, `0.139` release). (2) On strength, the release clone is slightly weaker than generic Maia at matched rating (`47.48% [45.52, 49.38]` startpos; `46.35%` vs. `53.20%` generic control on paired move-11), mostly after the opening.*

---

## 2. Reference Tables: All Games (`n=13,047`) vs. Last 3,000 `2.Nc3`-Filtered (`n=2,721`)

Artifacts: `artifacts/style_reference.json`. All-games column reproduces `analysis/REPORT.md` Section 4 exactly (17 newer games exported since Nov 30; every rounded digit matches). Last-3,000 excludes White games where move 2 != `Nc3` (`1,217` White + `1,504` Black = `2,721` games), per Round 5 item 5.

| Trait | All games: Player (Opp) | Last-3k `2.Nc3`-filtered: Player [95% CI] | Last-3k: Opponents |
| --- | ---: | ---: | ---: |
| `B×N` per 100 games | 64.5 (54.1) | **69.64** [67.37, 72.07] | 56.78 |
| `N×B` per 100 games | 29.9 (26.4) | 30.32 [28.52, 32.23] | 26.02 |
| Castles kingside (%) | 86.1% (64.2%) | **87.95%** [86.70, 89.16] | 66.15% |
| Castles queenside (%) | 7.0% (16.7%) | 6.03% [5.15, 6.91] | 17.82% |
| Never castled (%) | 7.0% (19.1%) | **6.03%** [5.18, 6.95] | 16.02% |
| Median castling move | 7.0 (10.0) | **6.0** [6.0, 7.0] | 9.0 |
| Queen share, moves 11–40 (%) | 17.1% (14.6%) | **18.87%** [18.33, 19.39] | 15.58% |
| Pawn share, moves 11–40 (%) | 21.3% (22.7%) | 21.07% [20.70, 21.45] | 22.87% |
| Piece retreats (% of moves) | 12.0% (10.4%) | **12.37%** [12.15, 12.59] | 10.79% |
| Captures (% of moves) | 24.2% (23.0%) | 23.41% [23.21, 23.60] | 22.15% |
| Checks (% of moves) | 7.3% (6.9%) | 7.11% [6.84, 7.36] | 6.65% |
| h-pawn pushes before move 20 / game | 0.18 (0.69) | 0.23 [0.22, 0.25] | 0.77 |
| Queen moved by move 6 (%) | 12.7% (14.7%) | 9.74% [8.60, 10.81] | 12.64% |

---

## 3. High-Signal Style Closeness: Full Startpos Rollouts (2,000 Games)

Closeness `= (clone - generic_maia) / (player - generic_maia)` is computed only when `|player - generic_maia| >= 3 * bootstrap_SE`. Artifacts: `artifacts/style_startpos_release.json`, `artifacts/style_startpos_head.json`.

| High-signal trait | Group | Player (last-3k) | Opponents (last-3k) | Generic Maia (`control`) | `z` (`>=3`) | `head_nc3` (closeness [CI]) | **`release` (closeness [CI])** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Castles kingside (%) | Opening | 87.95% | 66.15% | 77.75% | 9.19 | 91.15% (1.31 [1.13, 1.55]) | **92.30% (1.43 [1.25, 1.69])** |
| Never castled (%) | Opening | 6.03% | 16.02% | 11.40% | 6.60 | 3.35% (1.50 [1.25, 1.89]) | **3.50% (1.47 [1.23, 1.88])** |
| Median castling move | Opening | 6.0 | 9.0 | 9.0 | 6.03 | 6.0 (1.00 [0.67, 1.50]) | **7.0 (0.67 [0.67, 1.50])** |
| `B×N` per 100 games | Post-open | 69.64 | 56.78 | 56.20 | 7.43 | 71.85 (1.16 [0.90, 1.52]) | **76.15 (1.48 [1.19, 1.91])** |
| Queen share, moves 11–40 (%) | Post-open | 18.87% | 15.58% | 17.06% | 4.59 | 18.17% (0.61 [0.18, 1.11]) | **19.27% (1.22 [0.79, 1.97])** |
| Piece retreats (% of moves) | Post-open | 12.37% | 10.79% | 11.68% | 3.95 | 12.35% (0.98 [0.54, 1.69]) | **12.91% (1.80 [1.23, 3.16])** |
| Pawn share, moves 11–40 (%) | Post-open | 21.07% | 22.87% | 21.74% | 2.35 *(ungated)* | 20.84% *(ungated)* | 20.30% *(ungated)* |
| **Median closeness (6 gated)** | **All** | — | — | — | — | **1.082 [0.97, 1.42]** | **1.449 [1.24, 1.64]** |
| **Match score vs. generic** | **46%–54% band** | — | — | 49.80% | — | **45.23% [43.23, 47.25]** *(below band)* | **47.48% [45.52, 49.38]** *(CI dips below 46%)* |

---

## 4. Unconfounded Post-Opening Style: Paired Move-11 Rollouts (1,000 Games)

Starting from the exact same `data/test.jsonl` ply-20/21 positions (`736` unique real continuations cycled to `1,000` rollouts; clone plays the player's color). This strips out opening-repertoire confounding completely. Held-out `full_nc3_base` and `head_nc3` **never trained on `test.jsonl`**. Artifacts: `artifacts/style_move11_{full,head,release}.json`.

| Post-opening trait (`ply >= 20`) | Player (`test` actual, `n=736`) | Opponents (`test`) | Generic Maia (`n=1,000`) | `z` (`>=3`) | Held-out `head_nc3` (close [CI]) | **Held-out `full_nc3_base` (close [CI])** | **Shipped `release` (close [CI])** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Queen share, moves 11–40 (%) | 18.54% | 15.00% | 16.28% | 3.38 | 18.28% (0.88 [0.40, 1.85]) | **18.33% (0.91 [0.45, 1.82])** | **18.60% (1.03 [0.53, 2.12])** |
| Piece retreats (% of moves) | 15.23% | 13.33% | 13.50% | 5.01 | 14.67% (0.67 [0.38, 1.08]) | **15.13% (0.94 [0.61, 1.51])** | **14.99% (0.86 [0.53, 1.33])** |
| Pawn share, moves 11–40 (%) | 20.36% | 22.54% | 22.48% | 4.69 | 19.53% (1.39 [0.98, 2.17]) | **19.93% (1.20 [0.83, 1.93])** | **19.89% (1.22 [0.82, 1.92])** |
| `B×N` per 100 games *(moves 11+)* | 43.61 | 41.17 | 42.30 | 0.48 *(ungated)* | 47.70 *(ungated)* | 46.40 *(ungated)* | 48.20 *(ungated)* |
| **Post-opening median closeness (3 gated)** | — | — | — | — | **0.884 [0.54, 1.60]** (min 0.674) | **0.940 [0.71, 1.52]** (min **0.909**) | **1.025 [0.67, 1.58]** (min **0.861**) |
| Paired Move-11 match score vs. generic | — | — | 53.20%* | — | 46.15% [43.3, 49.1] | 49.70% [46.9, 52.4] | 46.35% [43.5, 49.1] |

*\*Generic control scores `53.20%` from the player's ply-20/21 test positions because the player reached slightly better average positions at move 11. On paired bootstrap across identical move-11 starts (`results/step9.md` Step 5), `full_nc3_base` minus `head_nc3` is `+3.55pp [-0.05, +7.05]` on match score and `-0.235 [-0.417, +0.216]` on median `|closeness - 1|` — directionally favoring `full_nc3_base`, though both paired style/score CIs slightly cross zero (unlike Step 4's paired test move-prediction gain `+0.76pp [0.41, 1.15]` / `-0.0325 NLL`, which cleanly excludes zero).*

---

## 5. Remaining Behavior & Raw Outcome Metrics (Startpos, With 95% Bootstrap CIs)

Reported without normalized closeness per Round 4 Part B:

| Remaining behavior metric | Player (last-3k) [95% CI] | Opponents | Generic Maia [95% CI] | `release` [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| `N×B` per 100 games | 30.32 [28.5, 32.2] | 26.02 | 31.30 [29.1, 33.7] | 32.45 [30.3, 34.6] |
| Castles queenside (%) | 6.03% [5.1, 6.9] | 17.82% | 10.85% [9.5, 12.3] | 4.20% [3.4, 5.2] |
| Captures (% of moves) | 23.41% [23.2, 23.6] | 22.15% | 21.60% [21.4, 21.9] | 21.34% [21.1, 21.6] |
| Checks (% of moves) | 7.11% [6.8, 7.4] | 6.65% | 9.91% [9.5, 10.3] | 9.43% [9.1, 9.8] |
| h-pawn pushes `<` move 20 / game | 0.23 [0.22, 0.25] | 0.77 | 0.54 [0.51, 0.57] | 0.21 [0.19, 0.23] |
| Queen moved by move 6 (%) | 9.74% [8.6, 10.8] | 12.64% | 13.05% [11.6, 14.5] | 6.75% [5.7, 7.9] |
| Promotions per 100 games | 12.90 [11.3, 14.6] | 7.57 | 28.75 [26.0, 31.5] | 42.50 [39.2, 45.9] |
| All-move piece share (P/N/B/R/Q/K %) | 24.2 / 18.5 / 14.6 / 15.7 / 13.8 / 13.3 | 27.8 / 14.3 / 15.8 / 16.4 / 11.8 / 13.9 | 25.4 / 14.2 / 12.9 / 15.6 / 13.4 / 18.6 | 22.2 / 15.4 / 11.7 / 16.8 / 14.2 / 19.7 |
| Moves 11–40 N/B/R/K share (%) | 15.9 / 14.1 / 20.2 / 9.8 | 13.8 / 15.5 / 21.2 / 11.0 | 15.1 / 13.9 / 20.2 / 12.0 | 14.6 / 12.6 / 21.7 / 11.5 |
| Untimed game length (mean / median plies) | 76.1 / 72.0 | 76.1 / 72.0 | 94.8 / 91.0 | 104.4 / 104.0 |

| Raw outcome score (no gating) | Player (last-3k) [95% CI] | Generic Maia (`control`) | `release` [95% CI] |
| --- | ---: | ---: | ---: |
| Overall / White / Black score | 51.2% / 48.7% / 53.2% | 49.8% / 50.8% / 48.8% | 47.5% [45.5, 49.5] / 48.0% / 47.0% |
| Exclusive B vs. N / N vs. B (mat `<=1`) | 49.4% / 48.5% | 51.8% / 49.6% | 49.9% [45.4, 54.5] / 46.3% [42.9, 49.5] |
| Has bishop pair / Opp has bishop pair | 49.2% / 49.6% | 54.2% / 49.2% | 51.0% [45.6, 56.1] / 45.9% [42.2, 49.5] |
| Queens off by move 20 / Queens stay on (`>=30`) | 53.8% / 48.9% | 53.0% / 50.8% | 47.1% [42.4, 51.7] / 42.3% [38.5, 46.0] |
| Same-side / Opposite-side castling | 50.9% / 48.0% | 50.5% / 48.5% | 47.7% [45.4, 50.1] / 42.7% [37.6, 47.9] |
| Game length `<=20` / `21–40` / `>60` moves | 59.2% / 50.3% / 57.1% | 37.2% / 51.2% / 48.8% | 45.5% / 38.6% / 52.9% [49.9, 56.1] |
| **First to go `+3` material (share)** | **58.1%** [55.7, 60.7] | 49.6% | **55.0%** [52.6, 57.3] |
| **Conversion after `+3` first (self / opp)** | **75.7% / 81.2%** | 84.5% / 83.7% | **80.2% [78.0, 82.4] / 87.2% [85.1, 89.4]** |
| Opposite-coloured bishop endings | 50.0% [41.2, 58.4] | 50.8% | 49.4% [40.1, 58.6] |

Notice that even on secondary outcome patterns, the clone reproduces the player's structural signature: winning material first (`55.0%` vs. `49.6%` generic), converting less reliably than opponents (`80.2%` vs. `87.2%`), and performing markedly better in queenless/long grinds (`52.9%` after move 60 vs. `42.3%` with queens on).

---

## 6. Timed 3+0 Rollout (2,000 Games) & Healey-Inspired Timing Fingerprinter Turing Test

Artifacts: `artifacts/rollout_release_timed.json`, `artifacts/timing_fingerprint_report.json`.

### 6.1 Timed 3+0 Flagging & Game Length (`release` + Step 7 MDN + `T=1.03` profile vs. Real 3+0 Games)

| Metric | Real Player (last 3k) | Real Player (test 750) | Legacy Step 8 timed (shared player clock, `n=2,000`) | **Round 9 Step 3 timed (pooled opponent clock, `n=2,000`)** |
| --- | ---: | ---: | ---: | ---: |
| Self-flagging rate (loss on time) | 11.67% | 13.20% | 12.20% | **14.75%** |
| Opponent flagging rate (win on time) | 11.93% | 11.73% | 24.05%* | **9.10%** |
| Any timeout rate | 23.60% | 24.93% | 36.25%* | **23.85%** |
| Any resignation rate | 50.40% | 51.20% | 22.95% *(conservative bot rule)* | **28.65%** *(12.40% clone / 16.25% opp)* |
| Game length (median / mean plies) | 72.0 / 75.8 | 71.0 / 76.0 | 82.0 / 82.3 | **90.0 / 88.9** |
| Premove rate (`<=0.15s`) | 6.5%–7.1% | 6.53% | 4.63% *(4.74% quantized `<=0.15s`)* | **4.89%** *(opp 3.89%)* |
| Median think time (sec) | 2.0s | 2.0s | 2.2s | **1.92s** *(opp 1.71s vs real opp 1.8s)* |
| Match score vs. generic (timed 3+0) | — | — | 54.97% [52.9, 57.0]* | **45.50% [43.43, 47.53]** |

*\*Corrected in Round 9 Step 3 (`results/step9.md`): the original Step 8 timed rollout applied the player's own think-time model to both sides, inflating generic Maia's flagging rate (`24.05%`) and timed score (`54.97%`). With generic Maia using a pooled opponent think-time MDN (`artifacts/think_time_opp_model.pt`, test NLL `0.0710`), opponent flagging drops to `9.10%` (total timeouts `23.85%` vs. real `24.93%`) and timed score aligns with untimed strength at `45.50% [43.43, 47.53]` (`0 / 178,257` illegal sampled moves).*

### 6.2 Timing Fingerprinter Turing Test (`pipeline/eval_timing_fingerprint.py`)

Trained a 1D-CNN + BiGRU + attention sequence classifier (`TimingFingerprintNet`) strictly on `0.1s`-quantized per-move think-time sequences (no moves, no board positions) across a chronological split (`train=11,109`, `val=724`, `test=733` 3+0 games with `>=12` moves/side).

| Cohort | Games | Mean `P(player)` [95% CI] | Classified as Player (`>=0.5`) [95% CI] | Median / p75 / p90 think | Lag-1 / Lag-2 log autocorr |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Real Player (`test`, untouched)** | 733 | **0.682 [0.657, 0.706]** | **70.80% [67.39, 74.08]** | 2.0s / 4.3s / 7.4s | **0.419 / 0.363** |
| Real Opponents (`test`, untouched) | 733 | 0.126 [0.113, 0.142] | 6.68% [4.91, 8.60] | 1.8s / 3.7s / 6.9s | 0.293 / 0.256 |
| **Clone Timed 3+0 (`release` + K=3 MDN)** | **1,993** | **0.705 [0.691, 0.719]** | **74.66% [72.76, 76.42]** | **2.2s / 4.7s / 8.0s** | **0.452 / 0.383** |
| *Shuffled-order clone control (ablation)* | *1,993* | *0.066* | *1.66%* | *(identical marginal)* | *(~0.00)* |

- **Held-out fingerprinter accuracy on real games:** `val ROC-AUC = 0.9747` (`92.6%` acc), untouched `test ROC-AUC = 0.9160` (`82.06%` acc) — confirming the player has a strong, measurable clock-timing fingerprint.
- **Clone Turing test result:** The clone's timed games achieve mean `P(player) = 0.705` (`74.66%` pass rate, relative Turing closeness **`1.041`** between opponents and real player), closely matching the real player's own held-out test pass rate (`70.80%`). Shuffling the exact same think times within each clone game collapses `P(player)` from `0.705` to `0.066` (`1.66%` pass rate), proving the upgraded 26-feature causal-rhythm `K=3` MDN genuinely captures move-to-move blitz pacing rather than merely matching average move speed.
