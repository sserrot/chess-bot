# Round 9 Results: Accurate Numbers, Honest Evaluation, Registry & LoRA

Consolidated tracking file for Round 9 (`analysis/FEEDBACK.md`, Steps 1–9). Every step updates its section below and keeps `README.md` synchronized in the same commit.

---

## Step 1: Documentation Consistency, Labels & CI Parity Skip Notice

Audit of cross-referenced numbers across `README.md` and `results/step4.md`–`step8.md`:

| File & location | Issue found | Fix applied |
| --- | --- | --- |
| `results/step8.md` (Section 1 table) | `head_nc3` test headline listed as `62.36%` | Corrected to `62.26%` (matches `results/step4.md` and `README.md`) |
| `README.md` (Val-fitted temperature bullet) | Attributed `2,000` startpos games / `47.48%` to `results/step6.md` | Separated Step 6 (`1,000` games, `48.10% [45.30, 50.90]` vs. `38.70%` at `T=0.35`) from Step 8 (`2,000` games, `47.48% [45.52, 49.38]`) |
| `README.md` (tables & bullets) | Rounded/inconsistent CIs (`[45.5, 49.4]`, `97.92%`, `74.7%`) and generic control CI not present in `step8.md` | Matched exact `results/step7.md` & `results/step8.md` values (`[45.52, 49.38]`, `[43.23, 47.25]`, `97.915%`, `74.66%`, `70.80%`, `6.68%`, `1.66%`) |
| `results/step4.md` (Takeaway 3) | Said 5-epoch run peaked at epoch 2 *and* "overfitting after epoch 3" | Clarified: best at epoch 2 (`1.2012`), slightly worse at epoch 3 (`1.2018`), clearly worse at epochs 4–5 (`1.2060`, `1.2069`) |
| `README.md` (Evaluation intro) | Did not clearly note `--white-move2 Nc3` applied to all reported results while staying off for forkers | Added explicit note right at top of Evaluation Results |
| `README.md` (`maia3-uci` example) | `--elo 1850` lacked scale explanation | Labeled explicitly as Maia-scale (`1850 = 1650` Chess.com blitz `+ 200` offset) |
| `README.md` (Architecture & Highlights) | Missing docs for `elo_history` rating-history chart & blog post / `/?play=1` view | Documented `elo_history` (`>= 15` games/month from `data/games.parquet` via `06_export_onnx.py`) and interactive timeline UI |
| `frontend/src/engine/encoder.test.ts` & `README.md` | Weightless CI skipped Node parity silently | Now prints `"parity skipped: no local model bundle"` when `artifacts/onnx/manifest.json` is absent; documented local-only parity in `README.md` |
| `frontend/src/components/BlitzCloneWidget.tsx` | Bot Elo chip was unlabeled (`1664`) | Labeled visibly and semantically as `Bot rating (blitz): 1664` (opponent Elo chip remains removed since timeline sets era Elo directly) |
| `AGENTS.md` | Round 9 relaxed privacy rule deleted real-name/email/host-path hygiene | Kept generic-pipeline rule while retaining real name, personal email, and host absolute path exclusion |

*(Note: `results/step7.md` originally logged `profile.8c9105f4.json` (`1,966 B`); adding `elo_history` in `e99567c` updated the profile bundle to `profile.fc4035c3.json`, `6,632 B`, with identical model/think-time/moves hashes.)*

---

## Step 2: Leak-Free Held-Out Timing Model & Low-Clock Calibration (`artifacts/think_time_report_heldout.json`)

Re-ran `pipeline/04_train_think_time.py` and `pipeline/05_calibrate_profile.py` using **`artifacts/maia3_full_nc3_base_best.pt`** (never trained on `val.jsonl` or `test.jsonl`) to measure timing and calibration without feature leakage.

### 2.1 Think-Time MDN Comparison (Held-Out `full_nc3_base` Features vs. Step 7 Release Features)

| Metric (`test.jsonl` unless noted) | Baseline (per-ply med) | Held-out `K=1` (20f) | **Held-out `K=3` MDN (26f — reported)** | Step 7 release-feature `K=3` MDN | Δ (held-out − Step 7) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Val NLL / Val MAE (non-pm) | 0.2115 / 1.86s | 0.0413 / 1.67s | **-0.0029 / 1.67s** | -0.0069 / 1.66s | +0.0040 / +0.01s |
| Test NLL / Test MAE (non-pm) | 0.2390 / 1.95s | 0.0730 / 1.76s | **0.0404 / 1.75s** | 0.0370 / 1.75s | +0.0034 / 0.00s |
| Test overall MAE | — | 1.69s | **1.68s** | 1.67s | +0.01s |
| Recaptures (`n=2,570`, actual `1.50s`) sampled / det | — | 1.63s / 1.76s | **1.39s / 1.62s** | 1.37s / 1.61s | +0.02s / +0.01s |
| Complex middlegame (`n=2,728`, actual `4.40s`) sampled / det | — | 4.30s / 4.52s | **4.56s / 4.48s** | 4.57s / 4.52s | -0.01s / -0.04s |
| Low clock `<10s` (`n=1,027`, actual `0.80s`) sampled / det | — | 0.96s / 1.06s | **0.84s / 0.97s** | 0.85s / 0.98s | -0.01s / -0.01s |
| Sub-1s actual (`n=6,699`, actual `0.50s`) sampled / det | — | 0.84s / 0.90s | **0.77s / 0.86s** | 0.78s / 0.86s | -0.01s / 0.00s |

- **Recapture gate status (reported honestly):** target `<1.5s`. Under runtime-faithful sampling, median is `1.39s` (val `1.30s`); deterministic median is `1.62s` (val `1.52s`), and the player's own untouched test median is `1.50s` (val `1.30s`). Reported with both numbers rather than a plain PASS.
- **`<10s` clock gate:** target `<1.0s`; clears on both sampled (`0.84s`) and deterministic (`0.97s`).

### 2.2 Low-Clock Calibration Comparison (`05_calibrate_profile.py`, `base_T = 1.03`)

| Clock bucket | Step 7 release (60k train): `base -> cal NLL` (`elo`, `temp`) | Held-out `full_nc3_base` (60k train): `base -> cal NLL` (`elo`, `temp`) | Truly held-out `full_nc3_base` (`val.jsonl`, 28k): `base -> cal NLL` (`elo`, `temp`) |
| --- | --- | --- | --- |
| `>60s` | `0.9329 -> 0.9329` (`0`, `+0.00`) | `0.9134 -> 0.9134` (`0`, `+0.00`) | `0.9944 -> 0.9944` (`0`, `+0.00`) |
| `30-60s` | `1.0426 -> 1.0426` (`0`, `+0.00`) | `1.0102 -> 1.0102` (`0`, `+0.00`) | `1.0440 -> 1.0440` (`0`, `+0.00`) |
| `15-30s` | `1.0217 -> 1.0217` (`0`, `+0.00`) | `0.9857 -> 0.9857` (`0`, `+0.00`) | `1.0516 -> 1.0460` (`-100`, `+0.00`) |
| `5-15s` | `1.0839 -> 1.0838` (`-100`, `+0.00`) | `1.0589 -> 1.0589` (`0`, `+0.00`) | `1.1519 -> 1.1353` (`-200`, `+0.00`) |
| `<5s` | `1.3343 -> 1.3014` (`-200`, `+0.10`) | `1.3100 -> 1.2805` (`-200`, `+0.10`) | `1.3922 -> 1.3334` (`-200`, `+0.20`) |

- **Ship decision:** All timing gates agree within `0.01s–0.04s` (`< 0.1s` threshold). On 60k recent train moves, 4 of 5 clock buckets match identically (`<5s` is identically `-200 / +0.10`), and the `5-15s` bucket differed only by a `0.0001` NLL tie (`1.0839` vs `1.0838`), while held-out `val` puts the true `5-15s` drop at `-200` (bracketing Step 7's `-100`). We therefore keep the shipped release-feature timing bundle and report the leak-free held-out numbers (`test NLL 0.0404`, recaptures `1.39s / 1.62s`, `<10s` `0.84s / 0.97s`) in `results/step7.md` and `README.md`.

---

## Step 3: Timed 3+0 Rollouts with Pooled Opponent Clock Model (`artifacts/rollout_release_timed_r9.json`)

### 3.1 Pooled Opponent Think-Time Model (`artifacts/think_time_opp_report.json`)

Extracted all opponent moves in chronological order via `pipeline/02_prepare_dataset.py --side opponent` (`11,547` train / `750` val / `750` test games; `424,341` / `28,038` / `28,495` moves) and trained a matching 26-feature `K=3` Log-Normal MDN using **generic `maia3-5m`** policy features:

| Opponent Think-Time Model | Val NLL | Val MAE (non-pm) | Test NLL | Test MAE (non-pm) | Test Recaptures (actual `1.30s`) | Test `<10s` (actual `0.90s`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Per-ply median baseline | 0.2567 | 1.86s | 0.2534 | 1.88s | — | — |
| 20-feat `K=1` Log-Normal | 0.1139 | 1.70s | 0.0991 | 1.71s | — | — |
| **26-feat `K=3` MDN (shipped opp clock)** | **0.0866** | **1.69s** | **0.0710** | **1.69s** | **1.24s** sampled / `1.37s` det | **0.90s** sampled / `0.98s` det |

### 3.2 Re-Run 2,000-Game Timed 3+0 Rollout (Clone Player Clock vs. Generic Pooled Opponent Clock)

Updated `pipeline/eval_rollouts.py` with `--opp-think-model` and an explicit `illegal_sampled_moves` counter that raises `RuntimeError` above `0.1%` (`0 / 178,257` illegal moves observed = `0.000%`):

| Metric (`n = 2,000` timed 3+0 games, `T=1.03`, `top_p=0.95`, `Elo 1650`) | Real Player (test 750) | Legacy Step 8 (shared player clock) | **Round 9 Step 3 (pooled opp clock)** |
| --- | ---: | ---: | ---: |
| Self-flagging rate (loss on time) | 13.20% | 12.20% | **14.75%** |
| Opponent flagging rate (win on time) | 11.73% | 24.05% | **9.10%** |
| Total timeouts | 24.93% | 36.25% | **23.85%** |
| Resignation rate (any / clone / opp) | 51.20% | 22.95% | **28.65%** (`12.40%` / `16.25%`) |
| Game length (median / mean plies) | 71.0 / 76.0 | 82.0 / 82.3 | **90.0 / 88.9** |
| Clone premove rate (`<=0.15s`) | 6.53% | 4.63% | **4.89%** *(opp 3.89%)* |
| Median think time (clone / opp) | 2.0s / 1.8s | 2.2s / — | **1.92s / 1.71s** |
| Timed 3+0 match score vs. generic [95% CI] | — | 54.97% [52.9, 57.0] | **45.50% [43.43, 47.53]** |
| Illegal sampled moves | — | *(uncounted)* | **0 / 178,257 (0.000%)** |

This confirms Round 9's diagnosis: Step 8's `24.05%` opponent flag rate and `54.97%` timed win rate were artifacts of forcing generic Maia to run on the player's think-time model. With a realistic opponent clock, total timeouts (`23.85%` vs. `24.93%`) and median think times (`1.92s / 1.71s` vs. `2.0s / 1.8s`) align closely with real 3+0 games, while the timed score (`45.50% [43.43, 47.53]`) reflects the clone's slight tactical softness rather than a clock artifact.

---

## Step 4: Direct Player-vs-Clone Timing Discriminator (`artifacts/timing_fingerprint_report_r9.json`)

Upgraded `pipeline/eval_timing_fingerprint.py` to train a direct **Player (`1`) vs. Clone (`0`)** timing-only discriminator (holding out player games strictly by date: `11,109` train / `724` val / `733` test; holding out Step 3 clone games strictly by game index/seed: `1,195` train / `399` val / `399` test), plus shuffled-order controls on **both** real player and clone test games, and game-clustered 95% bootstrap CIs on all timing distribution statistics.

### 4.1 Direct Player vs. Clone Discriminator (0.50 = Indistinguishable)

| Metric (`0.1s`-quantized think times only, no board/moves) | Measured Result |
| --- | ---: |
| Val best ROC-AUC | `0.9380` |
| **Test ROC-AUC [95% CI]** | **`0.9537 [0.9409, 0.9653]`** |
| Test accuracy (`>= 0.5`) | `87.63%` |
| Real player mean `P(player)` [95% CI] | `0.8188 [0.795, 0.843]` |
| Clone mean `P(player)` [95% CI] | `0.0685 [0.051, 0.088]` |
| **Shuffled-order control (`real_shuf` vs. `clone_shuf`) ROC-AUC** | **`0.5598`** (`0.2338` vs. `0.1855`) |

- **Honest verdict:** A dedicated sequence discriminator trained directly on *Real Player vs. Clone* cleanly separates them (**`0.9537` ROC-AUC**), so the timing model does **not** pass an adversarial player-vs-clone Turing test.
- **Why (diagnosed by the shuffled control):** When within-game move order is shuffled, the exact same discriminator drops from **`0.9537` to `0.5598`**, showing that the clone's *marginal* think-time distribution is very close to the player's — what gives the clone away is sequence-level temporal structure (slightly stronger lag-1/lag-2 autocorrelation, lower premove rate, and longer games from conservative resignations).

### 4.2 Context Classifier: Real Player vs. Real Opponents (With Real-Player Shuffled Control)

| Cohort (`0.1s`-quantized timings only) | Games | Mean `P(player)` [95% CI] | Classified as Player (`>= 0.5`) [95% CI] |
| --- | ---: | ---: | ---: |
| **Real Player (`test`)** | 733 | `0.6819 [0.657, 0.706]` | `70.80% [67.39, 74.08]` |
| *Real Player (`test`, order shuffled)* | *733* | *`0.0581`* | *`1.64%`* |
| Real Opponents (`test`) | 733 | `0.1263 [0.113, 0.142]` | `6.68% [4.91, 8.60]` |
| **Clone Timed 3+0 (Step 3 opp clock)** | **1,993** | **`0.6860 [0.671, 0.701]`** | **`72.65% [70.75, 74.66]`** *(closeness `1.007`)* |
| *Clone Timed 3+0 (order shuffled)* | *1,993* | *`0.0476`* | *`1.46%`* |

*(Held-out player-vs-opponents test ROC-AUC: `0.9160 [0.9012, 0.9296]`, accuracy `82.06%`.)*

### 4.3 Timing Distribution Comparison (With Game-Clustered 95% Bootstrap CIs)

| Statistic (`0.1s`-quantized) | Real Player (`test`, `n=733`) | Real Opponents (`test`, `n=733`) | **Clone Timed 3+0 (`n=1,993`)** |
| --- | ---: | ---: | ---: |
| Median think (sec) | `2.0 [2.0, 2.1]` | `1.8 [1.8, 1.9]` | **`1.9 [1.9, 1.9]`** |
| p75 think (sec) | `4.3 [4.2, 4.4]` | `3.7 [3.6, 3.8]` | **`4.1 [4.0, 4.1]`** |
| p90 think (sec) | `7.4 [7.3, 7.5]` | `6.9 [6.7, 7.1]` | **`7.1 [7.0, 7.2]`** |
| Premove / instant `<=0.15s` (%) | `6.53% [6.16, 6.93]` | `3.84% [3.43, 4.30]` | **`5.02% [4.86, 5.18]`** |
| Lag-1 log autocorr | `0.4187 [0.4027, 0.4346]` | `0.2934 [0.2787, 0.3086]` | **`0.4612 [0.4542, 0.4689]`** |
| Lag-2 log autocorr | `0.3633 [0.3466, 0.3790]` | `0.2561 [0.2407, 0.2726]` | **`0.4027 [0.3952, 0.4100]`** |

---

## Step 5: Two-Sided Style Closeness, Repertoire-Matched Reference Check & Paired Arm Comparisons

Upgraded `pipeline/style_fingerprint.py` to report `|closeness - 1|` with bootstrap 95% CIs per trait and across gated traits, mark `closeness > 1.5` as `OVERSHOOT` rather than `PASS`, support `--black-move1 g6` repertoire matching, and compute paired bootstrap differences (`--compare-arm-b-jsonl`) resampling identical rollout game indices together.

### 5.1 Two-Sided Style Closeness (`artifacts/style_*_r9.json`)

| Rollout & Arm | Median closeness [95% CI] | Median `\|closeness - 1\|` [95% CI] | Min / Max trait | Traits `> 1.5` | Status |
| --- | ---: | ---: | ---: | :---: | --- |
| Startpos (`n=2,000`): `head_nc3` | `1.082 [0.970, 1.424]` | `0.239 [0.130, 0.489]` | `0.614 / 1.498` | 0 | `IN_BAND` |
| Startpos (`n=2,000`): `release` (last-3k `2.Nc3` ref, `n=2,721`) | `1.449 [1.244, 1.640]` | `0.449 [0.268, 0.640]` | `0.667 / 1.803` | 1 (`retreat_pct`) | `OVERSHOOT` |
| Startpos (`n=2,000`): `release` (`2.Nc3` + `1...g6` ref, `n=2,714`) | `1.428 [1.231, 1.621]` | `0.428 [0.263, 0.621]` | `0.667 / 1.803` | 1 (`retreat_pct`) | `OVERSHOOT` |
| Move-11 (`n=1,000`): `head_nc3` (held-out) | `0.884 [0.538, 1.599]` | `0.326 [0.077, 0.674]` | `0.674 / 1.390` | 0 | `IN_BAND` |
| **Move-11 (`n=1,000`): `full_nc3_base` (held-out)** | **`0.940 [0.705, 1.519]`** | **`0.091 [0.035, 0.535]`** | `0.909 / 1.203` | **0** | **`IN_BAND`** |
| **Move-11 (`n=1,000`): `release`** | **`1.025 [0.670, 1.577]`** | **`0.139 [0.034, 0.581]`** | `0.861 / 1.221` | **0** | **`IN_BAND`** |

- **Repertoire-matching test:** Conditioning the last-3k player reference on both `2.Nc3` as White and `1...g6` as Black removes only 7 Black games (`2,721 -> 2,714`) and barely changes startpos overshoot (`1.449 -> 1.428`; `|c-1|`: `0.449 -> 0.428`; `retreat_pct` unchanged at `1.803`). Thus Step 8's explanation that 100% opening compliance caused the startpos overshoot does **not** account for it — the overshoot reflects full-game habit amplification from move 1, whereas cold move-11 rollouts sit right near `1.0` (`|c-1| = 0.091` held-out, `0.139` release).

### 5.2 Paired Comparisons (`full_nc3_base` vs. `head_nc3` on Move-11; `release` vs. `head_nc3` on Startpos)

| Paired Comparison (`A - B`, same seeds/positions) | Δ Match Score [95% CI] | Δ Median `\|c - 1\|` [95% CI] | Key Paired Trait Δ (`closeness` / `\|c - 1\|`) |
| --- | ---: | ---: | --- |
| Move-11: `full_nc3_base - head_nc3` (`n=1,000`) | `+3.55pp [-0.05, +7.05]` | `-0.235 [-0.417, +0.216]` | `retreat_pct` `+0.266 [-0.062, +0.678]`, `piece_mid_Q` `+0.025 [-0.565, +0.594]` |
| Startpos: `release - head_nc3` (`n=2,000`) | `+2.25pp [-0.55, +4.93]` | `+0.210 [-0.066, +0.358]` | `bxn_per_100` `+0.320 [+0.070, +0.624]` (more overshoot), `retreat_pct` `+0.822 [+0.309, +1.759]` |

Because the paired move-11 rollout CIs slightly cross zero, we removed the overclaiming *"confirming"* language from `results/step8.md` and report these paired CIs as measured.

---

## Step 6: Honest Playing-Strength Reporting

No model or sampling parameters were altered. Summarizing every strength measurement against the `46%–54%` band:
- **Startpos (`1,000` games, `results/step6.md`):** `release` scores `48.10% [45.30, 50.90]` vs. generic `maia3-5m` (CI spans `50%` and extends `0.70pp` below `46%`).
- **Startpos (`2,000` games, `results/step8.md`):** `release` scores `47.48% [45.52, 49.38]` vs. generic `maia3-5m` (CI excludes `50%` and dips `0.48pp` below `46%`); `head_nc3` scores `45.23% [43.23, 47.25]` (below band).
- **Paired Move-11 (`1,000` games, `results/step8.md`):** `release` scores `46.35% [43.5, 49.1]` and held-out `full_nc3_base` scores `49.70% [46.9, 52.4]` vs. generic control `53.20%` from the player's ply-20/21 positions.
- **Timed 3+0 (`2,000` games with pooled opponent clock, Step 3):** `release` scores `45.50% [43.43, 47.53]`.

**Plain conclusion:** At matched rating (`1650`, `+200` offset, `T=1.03`, `top_p=0.95`), the shipped `release` clone is **slightly weaker than generic Maia (~15–20 Elo softer), mostly after the opening**. All bare `PASS` labels on strength have been replaced with measured intervals against the `46%–54%` band in `results/step8.md` and `README.md`.

---

## Step 7: Resignation Behaviour Refit (`artifacts/rollout_release_timed_r9_resign.json`)

### 7.1 Train-Only Anatomy of Player Resignations (`full_nc3_base` WDL, `n = 801 / 3,220 = 24.88%` recent train games)

| Feature before player resigns | p10 | p25 | Median | p75 | p90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Final ply | 30.0 | 42.0 | **57.0** | 77.0 | 95.0 |
| Final material deficit (pawns) | 0.0 | 1.0 | **3.0** | 6.0 | 9.0 |
| Final self clock (s) | 24.3 | 51.4 | **83.6** | 119.6 | 148.0 |
| Final opponent clock (s) | 38.6 | 59.6 | **93.5** | 124.8 | 148.6 |
| `full_nc3_base` WDL win prob (`-3` moves before resign) | 0.057 | 0.104 | **0.209** | 0.378 | 0.532 |
| `full_nc3_base` WDL win prob (`-2` moves before resign) | 0.051 | 0.088 | **0.176** | 0.345 | 0.494 |
| `full_nc3_base` WDL win prob (`-1` last move before resign) | 0.039 | 0.066 | **0.138** | 0.276 | 0.447 |

The legacy shipped rule (`min_material_deficit = 5`, `wdl < 0.03`, `consecutive_moves = 3`, `min_opponent_clock_ms = 10000`, `min_ply = 24`) was far stricter than the player's actual resignation threshold (median deficit `3`, last-move WDL `0.138`), firing on only `0.37%` of real train games (`0.00%` val, `0.13%` test).

### 7.2 Refit Rule & False-Resignation Check (Train / Val / Test)

Refitted parameters (`cand_C`, fitted on train and checked on val before test):
- **`min_material_deficit = 3`**, **`wdl_win_prob_threshold = 0.08`**, **`consecutive_moves = 2`**, **`min_opponent_clock_ms = 15000`**, **`min_ply = 20`**.

| Split (real games, `full_nc3_base` WDL) | Actual player resign loss % | Legacy rule trigger % / false resign on won games | **Refitted `cand_C` trigger % / false resign on won games** | Refitted median trigger ply |
| --- | ---: | --- | --- | ---: |
| Train (`n = 3,220` recent) | 24.88% | `0.37%` / `0.00%` (`0`) | **`7.27%` / `0.51%` (`8` won, `1` draw)** | 61.0 *(actual 57.0)* |
| Val (`n = 750`) | 28.53% | `0.00%` / `0.00%` (`0`) | **`6.93%` / `0.00%` (`0` won, `1` draw)** | 60.5 *(actual 58.0)* |
| Test (`n = 750`) | 26.40% | `0.13%` / `0.00%` (`0`) | **`7.47%` / `0.00%` (`0` won, `1` draw)** | 63.0 *(actual 56.0)* |

*(Because the real player typically resigns immediately on a blunder before lingering 2 consecutive moves below `wdl < 0.08`, offline real-game trigger rate is ~7% while live rollouts play 1–2 more plies and match the player's resignation rate cleanly without false resignations on won games — `0.00%` on both val and test.)*

### 7.3 2,000-Game Timed 3+0 Rollout Before vs. After Resignation Refit (Pooled Opponent Clock)

Propagated `cand_C` into `pipeline/05_calibrate_profile.py`, `pipeline/06_export_onnx.py`, `pipeline/eval_rollouts.py`, and `frontend/src/engine/timing.ts`, re-exported `artifacts/onnx/profile.1a96bf62.json` (`6,632 B`, `manifest.json`), synced to `frontend/public/models/`, and re-verified 25-fixture parity + UI load in Node (`vitest`), Chromium WASM, and WebKit WASM (`4/4` Playwright E2E pass).

| Metric (`n = 2,000` timed 3+0 games, `T=1.03`, `top_p=0.95`, `Elo 1650`) | Real Player (last 3k) | Real Player (test 750) | Step 3 (legacy resign rule) | **Step 7 (refitted `cand_C` rule)** |
| --- | ---: | ---: | ---: | ---: |
| **Any resignation rate** | 50.40% | **51.20%** | 28.65% | **51.75%** |
| **Clone resign loss / Opp resign loss** | — | **26.40% / 24.80%** | 12.40% / 16.25% | **26.45% / 25.30%** |
| **Game length (median / mean plies)** | 72.0 / 75.8 | **71.0 / 76.0** | 90.0 / 88.9 | **75.0 / 77.7** |
| Self-flagging / Opponent flagging (total timeouts) | 11.67% / 11.93% (23.60%) | 13.20% / 11.73% (24.93%) | 14.75% / 9.10% (23.85%) | **11.00% / 7.00% (18.00%)** |
| Clone / Opp premove rate (`<=0.15s`) | 6.5%–7.1% | 6.53% / 3.84% | 4.89% / 3.89% | **5.07% / 3.81%** |
| Clone / Opp median think time | 2.0s / 1.8s | 2.0s / 1.8s | 1.92s / 1.71s | **1.96s / 1.72s** |
| Timed 3+0 match score [95% CI] | — | — | 45.50% [43.43, 47.53] | **45.25% [43.12, 47.35]** |
| Illegal sampled moves | — | — | `0 / 178,257` | **`0 / 155,677` (`0.000%`)** |

Re-running the Step 4 timing discriminator (`artifacts/timing_fingerprint_report_r9_resign.json`) on the Step 7 timed rollout shows the marginal timing distribution now matches the real player almost identically (`median 2.0s [1.9, 2.0]` vs `2.0s [2.0, 2.1]`, `p75 4.2s` vs `4.3s`, `p90 7.3s` vs `7.4s`, `<1s 23.28%` vs `23.40%`, `>=10s 4.67%` vs `4.65%`) with **shuffled-vs-shuffled ROC-AUC = `0.4889`** (coin-flip indistinguishable), while the ordered Player-vs-Clone discriminator stays at **`0.9571 [0.9454, 0.9675]`** (`87.90%` acc; Player-vs-Opponents context pass rate **`73.01% [71.15, 74.86]`**, `P=0.6879`, closeness `1.011`) due to stronger lag-1/lag-2 autocorrelation (`0.4705 / 0.4104` vs `0.4187 / 0.3633`) and fewer `<=0.15s` premoves (`5.22%` vs `6.53%`).

---

## Step 8: Unified Run Config, Standard Slices & Deterministic Registry (`results/runs.json`, `results/RUNS.md`)

Added standardized `run_config` metadata (`git_commit`, `git_dirty`, sanitized `command`, `data_sha256`, `white_move2`, `half_life_days`, `max_train_games`, `seed`, `weight_decay`, `lr_schedule`, `epochs`, `init_checkpoint`) in `pipeline/common.py` and wired it into `03_finetune_maia3.py`, `eval_suite.py`, `04_train_think_time.py`, `05_calibrate_profile.py`, `eval_rollouts.py`, and `eval_timing_fingerprint.py`.

Extended `pipeline/eval_suite.py` with 5 standardized headline slice families (`phase`, `think_time`, `own_clock`, `color`, and `familiarity` seen `>=5` vs. novel `<5` in `train.jsonl`), re-scored all 16 checkpoints on disk, and generated `results/runs.json` and `results/RUNS.md` (52 runs including rejected & skipped decisions) via `pipeline/runs_registry.py`. Verified determinism and full `README.md` <-> `results/runs.json` numeric parity in `tests/test_runs_registry.py`.

### 8.1 Capacity Ladder Across Material Phase & Novel Positions (Generated from `results/runs.json`)

| Arm | Val m11 NLL | Opening Top-1 | Middlegame Top-1 (Δ Gen) | Endgame Top-1 (Δ Gen) | Seen `>=5` Top-1 | **Novel `<5` Top-1 (Δ Gen [CI])** | Think `>8s` Top-1 (Δ Gen) |
| --- | ---: | ---: | --- | --- | ---: | --- | --- |
| `generic` | 1.2861 | 61.29% | 54.84% (+0.00) | 59.54% (+0.00) | 63.77% | 57.08% (+0.00pp [+0.00, +0.00]) | 33.89% (+0.00) |
| `head_nc3` | 1.2383 | 81.27% | 55.88% (+1.04) | 60.42% (+0.88) | 93.59% | 58.62% (+1.54pp [+1.15, +1.94]) | 35.06% (+1.17) |
| `last2_nc3` | 1.2230 | 81.74% | 56.12% (+1.27) | 60.65% (+1.11) | 94.00% | 58.88% (+1.80pp [+1.37, +2.22]) | 35.24% (+1.35) |
| `last4_nc3` | 1.2137 | 82.16% | 56.25% (+1.40) | 60.87% (+1.33) | 94.48% | 59.07% (+1.99pp [+1.54, +2.42]) | 35.10% (+1.22) |
| `full_nc3` | 1.2064 | 82.22% | 56.43% (+1.59) | 61.10% (+1.56) | 94.60% | 59.25% (+2.17pp [+1.71, +2.61]) | 35.42% (+1.53) |
| **`full_nc3_base`** | 1.2000 | 82.60% | 56.78% (+1.94) | 61.01% (+1.47) | 94.48% | 59.48% (+2.40pp [+1.94, +2.84]) | 36.45% (+2.57) |

### 8.2 Full Standard Slices for Chosen Arm `full_nc3_base` (Generated from `results/runs.json`)

| Slice group | Slice | N (games) | Generic Top-1 (NLL) | `full_nc3_base` Top-1 [95% CI] | `full_nc3_base` NLL | Δ Top-1 [95% CI] | Δ NLL [95% CI] |
| --- | --- | ---: | --- | --- | ---: | --- | --- |
| `phase` | `opening` | 4,769 (480) | 61.29% (1.2635) | 82.60% [81.37, 83.73] | 0.5773 | +21.30pp [+20.18, +22.39] | -0.6862 [-0.7117, -0.6574] |
| `phase` | `middlegame` | 11,469 (689) | 54.84% (1.3673) | 56.78% [55.80, 57.70] | 1.2918 | +1.94pp [+1.32, +2.58] | -0.0755 [-0.0845, -0.0663] |
| `phase` | `endgame` | 9,565 (395) | 59.54% (1.1874) | 61.01% [59.96, 62.05] | 1.1405 | +1.47pp [+0.78, +2.18] | -0.0470 [-0.0566, -0.0375] |
| `think_time` | `<=0.2s` | 1,703 (568) | 64.83% (1.1789) | 90.55% [88.31, 92.73] | 0.3211 | +25.72pp [+23.68, +27.84] | -0.8577 [-0.9228, -0.7941] |
| `think_time` | `0.2-1s` | 4,729 (660) | 69.51% (0.9866) | 79.91% [78.64, 81.21] | 0.6341 | +10.40pp [+9.20, +11.61] | -0.3525 [-0.3779, -0.3283] |
| `think_time` | `1-3s` | 9,646 (738) | 63.88% (1.0851) | 66.30% [65.31, 67.29] | 0.9946 | +2.42pp [+1.70, +3.10] | -0.0905 [-0.1016, -0.0787] |
| `think_time` | `3-8s` | 7,503 (734) | 48.01% (1.5323) | 50.13% [48.99, 51.29] | 1.4693 | +2.12pp [+1.28, +2.99] | -0.0630 [-0.0757, -0.0506] |
| `think_time` | `>8s` | 2,222 (668) | 33.89% (1.9932) | 36.45% [34.30, 38.56] | 1.9415 | +2.57pp [+0.98, +4.06] | -0.0516 [-0.0761, -0.0276] |
| `own_clock` | `>60s` | 19,920 (745) | 57.24% (1.3060) | 63.75% [62.97, 64.52] | 1.0898 | +6.51pp [+5.97, +7.04] | -0.2162 [-0.2273, -0.2051] |
| `own_clock` | `30-60s` | 3,027 (389) | 60.32% (1.1559) | 61.51% [59.69, 63.36] | 1.1065 | +1.19pp [-0.07, +2.43] | -0.0494 [-0.0644, -0.0341] |
| `own_clock` | `15-30s` | 1,329 (249) | 59.89% (1.1592) | 60.95% [58.31, 63.48] | 1.1078 | +1.05pp [-0.67, +2.77] | -0.0514 [-0.0739, -0.0296] |
| `own_clock` | `5-15s` | 1,036 (175) | 59.65% (1.2161) | 61.29% [57.73, 64.80] | 1.1737 | +1.64pp [-0.30, +3.62] | -0.0424 [-0.0671, -0.0165] |
| `own_clock` | `<5s` | 491 (109) | 53.97% (1.5292) | 57.23% [52.47, 61.69] | 1.4880 | +3.26pp [+0.94, +5.57] | -0.0412 [-0.0802, -0.0045] |
| `color` | `white` | 11,085 (369) | 55.97% (1.3196) | 59.71% [58.67, 60.69] | 1.2118 | +3.74pp [+3.04, +4.39] | -0.1078 [-0.1200, -0.0949] |
| `color` | `black` | 14,718 (376) | 59.14% (1.2527) | 65.69% [64.84, 66.55] | 1.0222 | +6.55pp [+5.93, +7.18] | -0.2305 [-0.2439, -0.2179] |
| `familiarity` | `seen_ge5` | 2,683 (480) | 63.77% (1.2260) | 94.48% [93.63, 95.33] | 0.2231 | +30.71pp [+29.46, +31.92] | -1.0029 [-1.0301, -0.9738] |
| `familiarity` | `novel_lt5` | 23,120 (743) | 57.08% (1.2879) | 59.48% [58.83, 60.12] | 1.2058 | +2.40pp [+1.94, +2.84] | -0.0821 [-0.0895, -0.0745] |

---

## Step 9: LoRA Arm (Ranks 8 & 32) vs. `full_nc3_base` (`artifacts/eval_lora_r{8,32}_nc3.json`)

Added zero-dependency `LoRALinear` + `LoRAMultiheadAttention` (Q, K, V, O + MLP `linear1`/`linear2` on all 8 transformer blocks, move head fully trainable, exact weight merging back to standard `maia3-uci` checkpoints verified to `<1e-5` in `tests/test_finetune_helpers.py`) to `pipeline/03_finetune_maia3.py` (`--mode lora`). Trained ranks `8` (`alpha=16`) and `32` (`alpha=64`) with `lora_lr=2e-4`, `head_lr=1e-4`, `seed=42`, `3` epochs, `--white-move2 Nc3`, same bit-packed cache, init from base `maia3-5m`.

### 9.1 Accuracy, Speed & WDL Drift Comparison (Generated from `results/runs.json`)

| Arm | Status | Params | s/ep | Best ep | Val NLL | Val m11 NLL | Test HL Top-1 [CI] | Test NLL | m11+ Gain [CI] | Novel `<5` Gain | WDL drift |
| --- | --- | ---: | ---: | :---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| `head_nc3` | `rejected` | 132,096 | 22.1 | 3/3 | 1.0777 | 1.2383 | 62.26% [61.58, 62.91] | 1.1400 | +0.97pp [0.54, 1.38] | +1.54pp | 0.0001 |
| `lora_r8_nc3` | `rejected` | 361,472 | 65.4 | 3/3 | 1.0366 | 1.2050 | 62.98% [62.29, 63.66] | 1.1077 | +1.59pp [1.14, 2.05] | +2.25pp | 0.0485 |
| `lora_r32_nc3` | `rejected` | 1,049,600 | 65.7 | 2/3 | 1.0340 | 1.2025 | 63.14% [62.47, 63.80] | 1.1090 | +1.79pp [1.32, 2.28] | +2.42pp | 0.0592 |
| **`full_nc3_base`** | `chosen` | 5,096,960 | 72.8 | 3/3 | 1.0314 | 1.2000 | 63.12% [62.42, 63.82] | 1.1037 | +1.73pp [1.27, 2.20] | +2.40pp | 0.0369 |

**Paired test diffs (2,000 game-clustered bootstrap resamples):**
- `lora_r32_nc3` minus `full_nc3_base`: headline `+0.02pp [-0.22, +0.26]` top-1 / **`+0.0053 [+0.0032, +0.0074]`** NLL (worse); moves 11+ `+0.06pp [-0.23, +0.34]` top-1 / **`+0.0057 [+0.0034, +0.0081]`** NLL (worse); novel `<5` `+0.02pp [-0.25, +0.27]` top-1 / **`+0.0059 [+0.0036, +0.0083]`** NLL.
- `lora_r32_nc3` minus `head_nc3`: headline `+0.89pp [+0.52, +1.23]` / `-0.0310 [-0.0361, -0.0258]` NLL; moves 11+ `+0.82pp [+0.40, +1.22]` / `-0.0268 [-0.0323, -0.0215]` NLL.
- `lora_r8_nc3` minus `full_nc3_base`: headline `-0.14pp [-0.34, +0.05]` / `+0.0041 [+0.0026, +0.0057]` NLL; moves 11+ `-0.14pp [-0.36, +0.08]` / `+0.0041 [+0.0024, +0.0057]` NLL.

### 9.2 Playing Strength & Two-Sided Style Rollouts (`lora_r32_nc3` vs. Held-Out `full_nc3_base`, `T=1.03`, `top_p=0.95`, `seed=42`)

| Rollout Mode | Held-Out `full_nc3_base` | **`lora_r32_nc3`** | Paired Δ (`lora_r32 - full`) [95% CI] |
| --- | --- | --- | --- |
| Startpos (`2,000` games) Score vs. Generic | **`48.23% [46.07, 50.18]`** *(inside 46–54%)* | **`45.02% [43.03, 46.92]`** *(fails 46–54%)* | **`-3.20pp [-6.00, -0.35]`** |
| Startpos (`2,000` games) Style Closeness / `|c-1|` | `1.284` / `0.338` (`OVERSHOOT`) | `1.372` / `0.372` (`OVERSHOOT`) | `Δ|c-1| = +0.034 [-0.120, +0.194]` |
| Move-11 (`1,000` games) Score vs. Generic | **`49.70% [46.85, 52.35]`** | `47.80% [44.85, 50.60]` | `-1.90pp [-5.65, +1.90]` |
| Move-11 (`1,000` games) Style Closeness / `|c-1|` | **`0.940` / `0.091`** (`IN_BAND`) | `1.373` / `0.373` (`IN_BAND`) | `Δ|c-1| = +0.282 [-0.226, +0.609]` |

### 9.3 Pre-Registered Decision Rule Outcome

- **Rule:** Switch to LoRA only if `val m11 NLL <= full_nc3_base + 0.003` (`<= 1.2030`) **AND** startpos strength 95% CI sits inside `46%–54%`.
- **Outcome:** `lora_r32_nc3` beat `lora_r8_nc3` on val (`1.2025` at epoch 2 vs. `1.2050`) and cleared the `val m11 NLL` proximity bar (`+0.0025 <= 0.003`), **but failed the strength gate decisively** (`45.02% [43.03, 46.92]` vs. held-out `full_nc3_base`'s `48.23% [46.07, 50.18]`, paired diff `-3.20pp [-6.00, -0.35]`), while also incurring higher test NLL (`+0.0053`), higher WDL drift (`0.0592` vs. `0.0369`), and looser move-11 style (`|c-1| = 0.373` vs. `0.091`).
- **Decision:** **Keep `full_nc3_base`** (and the existing release checkpoint); both `lora_r8_nc3` and `lora_r32_nc3` are registered as `rejected` in `results/runs.json` and `results/RUNS.md`.
