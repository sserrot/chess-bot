# V2 Improvement Experiments: KL+WDL Regularization, Automated Promotion Gate & Scheduled-Sampling Clock

Automated multi-axis experiments, release upgrade, `maia3-23m` / `maia3-79m` scaling audits, and `79M -> 5M` distillation tests run via `pipeline/benchmark_arm.py` (all 108 runs tracked in `results/runs.json` and `results/RUNS.md`; see `results/ceiling_and_scaling.md` for the full Bayes accuracy-ceiling derivation, `5M -> 23M -> 79M` scaling study, and distillation table).

---

## 1. Policy Experiment: KL-to-Base + WDL Preservation Regularization

Added forward policy KL (`--kl-weight`, optional `--kl-m11-only`) and auxiliary WDL KL (`--wdl-kl-weight`) against frozen base `maia3-5m` in `pipeline/03_finetune_maia3.py`. Evaluated every candidate with the automated multi-axis promotion gate in `pipeline/benchmark_arm.py` against champion `full_nc3_base`.

### 1.1 Automated Benchmark Scorecard (Generated from `results/runs.json`)

| Arm | Status | Val m11 NLL | Val NLL | Test HL Top-1 [CI] | Test NLL | Mid Top-1 (Δ Gen) | End Top-1 (Δ Gen) | Novel `<5` (Δ Gen) | WDL Drift | 2k Startpos Score [CI] | Startpos `\|c-1\|` | Move-11 `\|c-1\|` |
| --- | --- | ---: | ---: | --- | ---: | --- | --- | --- | ---: | --- | ---: | ---: |
| `full_nc3_base` | `kept` | 1.2000 | 1.0314 | 63.12% [62.42, 63.82] | 1.1037 | 56.78% (+1.94) | 61.01% (+1.47) | 59.48% (+2.40) | 0.0369 | 48.23% [46.07, 50.18] | 0.338 | 0.091 |
| **`full_nc3_kl010_all`** | `chosen` | 1.1976 | 1.0344 | 63.28% [62.57, 63.97] | 1.1013 | 56.94% (+2.09) | 61.23% (+1.69) | 59.67% (+2.59) | 0.0155 | 47.98% [46.02, 50.02] | 0.302 | 0.078 |
| `full_nc3_kl010_m11` | `rejected` | 1.1981 | 1.0299 | 63.19% [62.48, 63.89] | 1.1001 | 56.85% (+2.01) | 61.16% (+1.62) | 59.58% (+2.50) | 0.0160 | 47.45% [45.48, 49.40] | 0.329 | 0.191 |
| `full_nc3_kl025_m11` | `rejected` | 1.1985 | 1.0302 | 63.22% [62.52, 63.91] | 1.0985 | 56.83% (+1.99) | 61.27% (+1.73) | 59.61% (+2.53) | 0.0148 | 47.88% [45.90, 49.90] | 0.331 | 0.221 |

### 1.2 Automated Promotion Verdict: `full_nc3_kl010_all` (`PROMOTE` -> Promoted to Shipped Release)

`full_nc3_kl010_all` (`kl_weight=0.10` on all moves, `wdl_kl_weight=0.5`, 3 epochs, `--white-move2 Nc3`) won strictly on validation (`val m11 NLL = 1.1976`, `-0.0024` vs. `full_nc3_base`) and cleared **all 7 automated promotion gates** against `full_nc3_base`:

- **Paired untouched test gains (`full_nc3_kl010_all - full_nc3_base`):**
  - Headline: **`+0.16pp [+0.03, +0.29]`** / **`-0.0024 [-0.0040, -0.0008]`** NLL
  - Moves 11+: **`+0.19pp [+0.04, +0.33]`** / **`-0.0047 [-0.0056, -0.0037]`** NLL
  - Middlegame: **`+0.16pp [-0.05, +0.36]`** / **`-0.0055 [-0.0066, -0.0043]`** NLL
  - Endgame: **`+0.22pp [+0.02, +0.43]`** / **`-0.0037 [-0.0051, -0.0024]`** NLL
  - Novel `<5` positions: **`+0.19pp [+0.05, +0.33]`** / **`-0.0047 [-0.0059, -0.0037]`** NLL
- **WDL drift cut 58%:** `0.0369 -> 0.0155` (`<0.03` disagree `0.08% -> 0.06%`).
- **Natural opening diversity & style:** `2.Nc3` `99.0% [98.3, 99.5]`, `1...g6` `96.57% [95.35, 97.67]` (matching the player's real `~96%` instead of robotic `100%` mode collapse); startpos `|c-1|` tightened `0.338 -> 0.302` and move-11 `|c-1|` tightened `0.091 -> 0.078`.
- **Strength preserved inside `46–54%` band:** `47.98% [46.02, 50.02]` startpos (`49.95%` as White), `48.70% [46.00, 51.50]` move-11.
- Both `full_nc3_kl010_m11` (`47.45% [45.48, 49.40]`) and `full_nc3_kl025_m11` (`47.88% [45.90, 49.90]`, move-11 `46.10%`) were automatically `REJECT`ed by the strength/style gates.

---

## 2. Clock Experiment: Scheduled-Sampling History Noise + Val Premove-Bias Calibration

Tested adding training-time own-history jitter/dropout (`--history-noise-std 0.35`, `--history-dropout 0.25`) and val premove-bias calibration (`--calibrate-premove-bias`) to `pipeline/04_train_think_time.py` (`think_time_ss_mild`, `think_time_ss_strong`) on leak-free `full_nc3_base` features.

| Metric | Held-out Shipped `K=3` MDN (`chosen`) | `think_time_ss_mild` (`rejected`) | Real Player (`test`) |
| --- | ---: | ---: | ---: |
| Val NLL / Test NLL | `-0.0029` / `0.0404` | `-0.0041` / `0.0407` | — |
| Test Recaptures (sampled / det) | `1.39s / 1.62s` | `1.55s / 1.76s` | `1.50s` |
| Test `<10s` clock (sampled / det) | `0.84s / 0.97s` | `0.88s / 1.03s` | `0.80s` |
| Timed 3+0 self-flagging (`2k` games) | `11.00%` | `8.25%` *(too low)* | `11.7%–13.2%` |
| Closed-loop `<=0.15s` premoves / `>=10s` long thinks | `5.22%` / `4.67%` | `5.64%` / `3.79%` | `6.53%` / `4.65%` |
| Closed-loop Lag-1 / Lag-2 log autocorr | `0.4705` / `0.4104` | `0.5101` / `0.4414` | `0.4187` / `0.3633` |
| Direct Player-vs-Clone Discriminator AUC (ordered / shuffled) | **`0.9571`** / `0.4889` | `0.9735` / `0.5046` | `0.50` = ideal |

**Verdict: `REJECT`.** Although offline `val NLL` improved slightly (`-0.0029 -> -0.0041`) and shuffled AUC hit `0.5046`, closed-loop rollouts proved that history dropout made the MLP rely more heavily on smooth board/clock curves (`ply`, `self_clk_sec`), shrinking long-think variance (`4.67% -> 3.79%`), increasing closed-loop lag-1 autocorrelation (`0.4705 -> 0.5101`), and worsening ordered Player-vs-Clone ROC-AUC (`0.9571 -> 0.9735`). Kept the shipped `K=3` MDN and registered both `ss_mild` and `ss_strong` as `rejected`.

---

## 3. Upgraded Release Build (`release_kl010_all`) & End-to-End Verification

Following owner go-ahead, trained **`release_kl010_all`** on all `13,047` games (`473,244` rows, `--white-move2 Nc3 --kl-weight 0.10 --wdl-kl-weight 0.5`, 3 epochs, promoted to `artifacts/maia3_5m_personal.pt`), rebuilt the think-time MDN and low-clock profile, exported the new content-hashed ONNX browser bundle (`maia3_personal.623a4081.onnx`, `think_time.b04c2e62.json`, `profile.5e0030dd.json`), and verified every gate end-to-end.

### 3.1 Temperature Check (`T = 0.98` vs. Shipped `T = 1.03`, Addendum B)

Val temperature fitting on `full_nc3_kl010_all` gave `T = 0.98` (`val NLL 1.0341` vs. `1.0356` at `T = 1.03`, `1.6628` at `0.35`). Testing `release_kl010_all` at both temperatures over `2,000` startpos games showed `T = 0.98` sharpened generic Maia more than the clone (`46.67% [44.67, 48.62]`), whereas shipped `T = 1.03` scored **`47.90% [45.82, 49.90]`** startpos and **`48.50% [45.55, 51.35]`** move-11. Kept shipped **`T = 1.03`**.

### 3.2 V1 Release vs. Upgraded V2 Release (`release_kl010_all`) at `T = 1.03`

| Metric | V1 Release (`full_nc3_base`) | **V2 Release (`release_kl010_all`)** | Delta / Real Target |
| --- | ---: | ---: | --- |
| 2k Startpos Score vs. Generic | `47.48% [45.52, 49.38]` | **`47.90% [45.82, 49.90]`** | **`+0.42pp`** (`49.35%` W / `46.45%` B) |
| 1k Paired Move-11 Score vs. Generic | `46.35% [43.50, 49.10]` | **`48.50% [45.55, 51.35]`** | **`+2.15pp`** |
| Startpos Openings (`2.Nc3` / `1...g6`) | `100.0%` / `100.0%` *(collapsed)* | **`99.7%` / `96.57%`** | Real `~93%` / `~96%` |
| Startpos Style Median / `\|c-1\|` (`n=6`) | `1.449` / `0.449` | **`1.384` / `0.384`** | **`-0.065`** tighter (`B×N 1.309`, `castle_k 1.353`) |
| Move-11 Style Median / `\|c-1\|` (`n=3`) | `1.025` / `0.139` (`IN_BAND`) | **`0.951` / `0.188`** (`IN_BAND`) | `0` overshoots |
| Held-out Leak-Free Timing Val / Test NLL | `-0.0029` / `0.0404` | **`-0.0043` / `0.0410`** | Recaptures `1.36s/1.61s`, mid `4.48s` vs `4.40s`, `<10s` `0.84s/0.97s` |
| Shipped Release Timing Val / Test NLL | `-0.0072` / `0.0370` | **`-0.0076` / `0.0383`** | Recaptures `1.35s/1.61s`, mid `4.50s` vs `4.50s`, `<10s` `0.85s/0.97s` |
| 2k Timed 3+0 Match Score (pooled opp clock + `cand_C`) | `45.25% [43.12, 47.35]` | **`47.05% [44.92, 49.02]`** | **`+1.80pp`** (`0 / 156,509` illegal moves) |
| Timed Resignations / Med Plies / Self-Flag | `51.75%` / `75.0` / `11.00%` | **`49.75%` / `75.0` / `10.35%`** | Real `51.20%` / `71.0` / `11.7–13.2%` |
| Direct Player-vs-Clone Discriminator AUC (ordered / shuf) | `0.9571` / `0.4889` | **`0.9523` / `0.4877`** | Improved (`-0.0048`), coin-flip shuffled |
| Closed-loop Lag-1 / Lag-2 Log Autocorr | `0.4705` / `0.4104` | **`0.4617` / `0.3972`** | Closer to real `0.4187` / `0.3633` |
| Context Player-vs-Opponents Pass Rate (closeness) | `73.01%` | **`70.98%` (`0.987`)** | Real player `70.80%`, opponents `6.68%` |

- **ONNX & Real-Browser WASM Parity:** `maia3_personal.623a4081.onnx` (`20.16 MiB` FP32, PyTorch vs. ORT worst top-5 diff `2.41e-06`), `think_time.b04c2e62.json` (`0.25 MiB`), `profile.5e0030dd.json` (`6,631 B`). All 25 parity fixtures pass in Node, Chromium WASM, and WebKit WASM (`tensor = 0.00e+0`, `features = 5.45e-6`, `MLP = 8.83e-6`, `top5Prob = 3.16e-6`).

---

## 4. `maia3-23m` Browser Feasibility Audit (`skipped`)

Audited `CSSLab/maia3`'s larger `maia3-23m` checkpoint before spending training/rollout time (`maia3_23m_browser_feasibility`, registered as `skipped` in `results/runs.json`):

| Check | `maia3-5m` (Shipped) | `maia3-23m` (Audited) | Browser / Hosting Impact |
| --- | ---: | ---: | --- |
| Total parameters | `5,096,960` | `22,936,580` (`4.50×`) | Overfits faster on 13k games (already saturated by ~8k) |
| FP32 ONNX size | `20.16 MiB` | **`87.5 MiB`** | Exceeds Cloudflare Pages' `25 MiB` per-file limit (`3.5×`) |
| FP16 ONNX size | `10.08 MiB` | **`43.7 MiB`** | Still exceeds `25 MiB` limit (`1.75×`) |
| Dynamic INT8 est. size | `6.47 MiB` *(missed 99% parity)* | **`~27.1 MiB`** | Still exceeds `25 MiB` limit, and INT8 already missed 99% parity on 5M (`97.915%`) |
| 1-position CPU latency | `9.7 ms` | **`18.8 ms` (`~2×`)** | ~2× slower single-threaded WASM on mobile phones |

**Zero-Shot Check (`maia3-23m` vs. `maia3-5m` generic at `+200` offset on untouched `test.jsonl`):**
- **Headline (`25,803` moves):** `58.87%` (`1.2447` NLL) vs. `5M` generic `57.78%` (`1.2815`) — **`+1.09pp [+0.72, +1.44]`** / `-0.0368` NLL (still `4.41pp` below fine-tuned `5M KL+WDL`'s `63.28%`).
- **Moves 11+ / Middlegame / Endgame / Novel `<5`:** `58.19%` (`+1.20pp`), `55.63%` (`+0.78pp`), **`61.25%` (`+1.70pp` — ties fine-tuned 5M's `61.23%`!)**, and `58.19%` (`+1.11pp`). On moves `41+`, zero-shot `23M` hits **`62.49%`** (`+2.05pp` over `5M` generic, ahead of fine-tuned `5M`'s `61.67%`).
- **Orthogonal Signal Check:** Blending `0.7 * logP(5M KL+WDL) + 0.3 * logP(23M zero-shot)` (with zero `23M` training) raises headline Top-1 to **`63.77%`** (`1.0930` NLL at `w=0.2`), moves 11+ to **`59.73%`** (`w=0.5`), and novel `<5` to **`60.36%`** (`w=0.5`).
- **Decision: `SKIP` shipping `maia3-23m` or `maia3-79m` directly** (`27.1–301.0 MiB` breaks Cloudflare Pages' `25 MiB` cap and runs `2×–4.9×` slower on CPU/WASM). Follow-up **`79M → 5M` teacher distillation** (5 arms evaluated strictly on validation via the repaired fail-closed `pipeline/benchmark_arm.py` without touching locked `test.jsonl`) showed at most `-0.0002` `val m11 NLL` (`1.1974` vs. champion `1.1976`), diluted post-opening style toward generic Maia (`val_move11` closeness `0.502–0.654`), and was auto-`REJECT`ed across all 5 arms (details in `results/ceiling_and_scaling.md` Section 1.5). Champion remains **`full_nc3_kl010_all`** / **`release_kl010_all`**.

---

## 5. V2.1 Sequential Timing Upgrade (`ThinkTimeGRU` v3 — Promoted)

### 5.1 Root-Cause Diagnosis of the `0.9523` Adversarial Timing AUC

Move-by-move and shifted-slice ablations on `eval_timing_fingerprint.py` (`TimingFingerprintNet` + `HistGradientBoostingClassifier` strictly on `train → val`) pinpointed two distinct sources of distinguishability:

1. **Train/Inference Mismatch on Move 1 (`ply < 2`):** In real Chess.com 3+0 games, move 1 (`1.e4` / `1...g6`) records `<= 0.15s` in **`85.2%`** of `val` games (`83.2%` test, `93.2%` train), and `ThinkTimeMLP` was trained with `is_premove = True` on those rows. However, the inference guardrail `if ply >= 2:` silently disabled the premove branch on move 1, forcing 100% of move-1 plays through the slow 12% tail (`0.40s` median, `2.4%` `<=0.1s`). Removing that single line alone (`think_time_ablation_move1fix`) dropped Direct Player-vs-Clone validation AUC from **`0.9429` → `0.6399`** (`-0.3030` AUC; GBDT `0.9435` → `0.6045`).
2. **Remaining Sequence Dynamics:** From move 2 onward, the stateless v2 MLP still exhibited narrower game-to-game pace spread (`mean_log std 0.254` vs. `0.282` real `val`), clipped deep thinks from `±2.0σ` truncation (`max_t` mean `12.92s` vs. `13.24s`), move-2 premove overshoot (`78.0%` vs. `72.0%`), and higher closed-loop autocorrelation.

### 5.2 Validation-Only Architecture Sweep (`ThinkTimeGRU` v3)

We added 6 causal log-space & regime-transition features (`log_self_prev_think`, `log_oppo_prev_think`, `prev_was_premove`, `prev_was_deep`, `moves_since_deep`, `is_opening_move1` — 32 features total) and trained a stateful 1-layer **Causal GRU (`H=64`) + Residual Skip + `K=3` Log-Normal MDN** (`ThinkTimeGRU`, ~36k params, `0.72 MiB` JSON) on chronological `game_idx`-grouped games (`±2.5σ` clip, move-1 instant plays enabled). Selection was performed strictly on held-out validation (`val.jsonl` / `val_g`):

| Candidate (held-out `kl010_all` policy features) | Val NLL | Val Recaptures / Complex Mid / `<10s` | Direct PvC `val_auc` (CNN+BiGRU) | GBDT `start=0` `val_auc` | Status |
| --- | ---: | --- | ---: | ---: | --- |
| `think_time_kl010_heldout_k3` *(v2 MLP, `ply>=2` bug)* | `-0.0043` | `1.28s / 4.05s / 0.86s` | `0.9429` | `0.9435` | `kept` *(superseded)* |
| `think_time_ablation_move1fix` *(v2 MLP, move-1 fix only)* | `-0.0043` | — | `0.6399` | `0.6045` | `kept` *(ablation)* |
| `think_time_gru_h64_posonly` *(GRU, zero own-history)* | `-0.0284` | `1.32s / 4.07s / 0.78s` | — | — | `rejected` *(residual `eb_sigma_g=0.0623`)* |
| `think_time_gru_h64_drop50` *(GRU, `history_dropout=0.50`)* | `-0.0336` | `1.36s / 4.23s / 0.80s` | — | — | `rejected` *(worse val NLL)* |
| `think_time_gru_h64_32f` *(GRU, `history_dropout=0.00`)* | **`-0.0358`** | `1.33s / 4.08s / 0.85s` | `0.5688` | `0.5418` | `rejected` *(trailed `drop25` on PvC & gates)* |
| **`think_time_kl010_gru_heldout`** *(GRU, `history_dropout=0.25`)* | **`-0.0351`** | **`1.36s / 4.22s / 0.78s`** | **`0.5605`** | **`0.5249`** | **`chosen` (v2.1)** |

Notably, the GRU's causal hidden state $h_t$ absorbed 100% of persistent between-game pace variance on validation (empirical-Bayes residual $\hat{\sigma}_g = 0.0000$ vs. `0.0623` without causal own-history).

### 5.3 Untouched Locked-Test & Shipped `v2.1-kl010-gruclock` Release Verification

| Metric | V2 (`MLP`, 26f) | **V2.1 (`ThinkTimeGRU`, 32f)** | Real Test / Gate |
| --- | ---: | ---: | --- |
| Held-out Untouched Test NLL (`think_time_kl010_gru_heldout`) | `0.0410` | **`0.0146`** (`-0.0264`) | Baseline `0.2390` |
| Release-feature Test NLL (`think_time_release_gru_v3`) | `0.0383` | **`0.0111`** (`-0.0272`) | Baseline `0.2390` |
| Untouched Test Gates: Recaptures / Complex Mid / `<10s` | `1.36s / 4.48s / 0.84s` | **`1.46s / 4.50s / 0.76s`** | Real `1.50s / 4.40s / 0.80s`; PASS `<1.5s`, `<1.0s` |
| Direct PvC `val_best_auc` (`eval_timing_fingerprint.py`) | `0.9429` | **`0.5846`** (`-0.3583`) | Target `~0.50` |
| Direct PvC Untouched Test ROC-AUC [95% CI] | `0.9523 [0.9392, 0.9642]` | **`0.7477 [0.7187, 0.7764]`** | **`-0.2046` AUC**; acc `88.25% → 62.99%`; shuffled `0.5226` |
| Timed 3+0 Rollout (2k games, `release_kl010_all`) Score [95% CI] | `47.05% [44.92, 49.02]` | **`45.60% [43.60, 47.73]`** | Within 1 SE; untimed startpos `47.90%` / m11 `48.50%` unchanged |
| Timed Resignations / Med Plies / Self-Flag / Illegal Moves | `49.75% / 75.0 / 10.35% / 0` | **`49.60% / 76.0 / 10.60% / 0`** | Real `51.20% / 71.0 / 11.7–13.2%`; `0 / 158,324` illegal |
| Browser Parity (25 fixtures, Node/WASM, incl. 64-dim GRU state) | `MLP 8.83e-6` | **`GRU+MDN 1.28e-5`** | `tensor=0.00e+0`, `32f=5.45e-6`, `top5=3.16e-6`; `0.72 MiB` JSON |

Why does untouched locked-test PvC AUC land at `0.7477` when validation PvC AUC is `0.5846`? Because the newest 750 test games include a chronological opening-tempo shift (during the player's `2.d4` experiment, move-2 instant rate dropped from `72.0%` in `val` to `38.3%` in `test`), whereas `ThinkTimeGRU` faithfully reproduces the player's `train/val` autopilot cadence (`74.1%` move-2 instant, `93.43%` contextual Player-vs-Opponents pass rate).

---

## 6. White Opening Diversity Audit (Moves 1–10)

Audited opening entropy on `data/val.jsonl` vs. `release_kl010_all` rollouts (`2,000` startpos games):

- **Moves 1–2:** On modern pre-`2.d4` `val.jsonl`, the real player actually played **`100.0%` `1.e4`** (`H = 0.00`) and **`100.0%` `2.Nc3`** (`H = 0.00`), plus **`99.0%` `1...g6`** as Black. The `~93%` `2.Nc3` figure cited in broader summaries is a 6-year (2021–2026) archive average. The clone's `100.0%` `1.e4`, `99.7%` `2.Nc3`, and `96.57%` `1...g6` match modern `val.jsonl` closely and satisfy `AGENTS.md`'s standing `--white-move2 Nc3` rule.
- **Moves 3–5 (plies 5–10):** Clone opening entropy is mildly tighter than real play (`0.51 / 1.73 / 2.46` vs. real `0.66 / 1.86 / 2.87`; `3.Nf3` `88.3%` vs. `83.3%`). Relaxing `2.Nc3` back toward the 6-year `~93%` average is deferred pending explicit owner sign-off to change the standing `--white-move2 Nc3` training rule.

---

## 7. Release Reproducibility, Manifest Provenance & Local MLflow

- **Manifest Provenance & UI Badge:** `pipeline/06_export_onnx.py` now writes `version: 2`, `modelVersion` (`v2.1-kl010-gruclock`), `arm`, `gitCommit`, `exportedAt`, and `trainingConfig` into `artifacts/onnx/manifest.json`; `BlitzCloneWidget` surfaces the active model version and short ONNX SHA-256 directly in the footer.
- **Local MLflow Tracking (`pipeline/mlflow_sync.py`):** Syncs all 117 runs from `results/runs.json` and 23 per-epoch curve histories into a local gitignored SQLite store (`sqlite:///artifacts/mlflow.db`) across 4 experiments, with graceful optional `--mlflow` hooks in `03_finetune_maia3.py`, `04_train_think_time.py`, and `benchmark_arm.py`.
- **CI Fix (`.github/workflows/ci.yml`):** Fixed the frontend TypeScript check step to run with `working-directory: frontend` (`npx tsc -b`) so GitHub Actions matches local verification.

---

## 8. Server-Scale Ceiling Benchmark: Fine-Tuned `Maia3-79M` vs. Browser `Maia3-5M`

To measure how much extra personalization a server-scale checkpoint unlocks beyond the `25 MiB` browser limit, we ran full fine-tuning on `CSSLab/maia3`'s largest **`maia3-79m`** model (`76,794,368` trainable / `78,899,716` total params, `301.0 MiB` FP32 / `150.5 MiB` FP16, `47.4 ms` CPU) using the exact same `--white-move2 Nc3` split and KL+WDL anchor against the precomputed frozen `79M` teacher cache (`bs=128×4=512`, `bf16` AMP on local RTX 3080, ~7.4 min/epoch).

- **Validation Selection (zero test access):** `full79m_nc3_kl010` (`kl=0.10`, `wdl_kl=0.5`, `backbone_lr=7.5e-6`, `head_lr=5e-5`, best at epoch 2: **`val_nll 0.9797`**, **`val m11_nll 1.1279`**, **`val top1 67.28%`**) beat the stronger-KL 2-epoch tuning arm `full79m_nc3_kl020_ep2` (`kl=0.20`, `backbone_lr=5e-6`: `val_nll 0.9953`, `val m11_nll 1.1356`, `val top1 66.90%`, `rejected` on val).
- **Untouched Locked-Test Comparison (`25,803` headline moves):**

| Metric | Generic `5M` | Generic `79M` (0-shot) | **Browser `5M` (`full_nc3_kl010_all`)** | **Server `79M` (`full79m_nc3_kl010`)** | **Paired `79M − 5M` [95% CI]** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Model size (FP32) / CPU latency | `20.2 MiB` / `9.7 ms` | `301.0 MiB` / `47.4 ms` | **`20.2 MiB` / `9.7 ms`** | **`301.0 MiB` / `47.4 ms`** | `15×` larger / `4.9×` slower |
| Headline Top-1 [95% CI] | `57.78%` | `59.47%` | **`63.28% [62.57, 63.97]`** | **`65.07% [64.40, 65.77]`** | **`+1.79pp [+1.41, +2.19]`** |
| Headline NLL | `1.2815` | `1.2282` | `1.1013` | **`1.0433`** | **`-0.0580 [-0.0632, -0.0530]`** |
| Moves 11+ Top-1 (Gain vs. `5M` gen) | `56.98%` (`+0.00`) | `58.90%` (`+1.92`) | `58.89%` (`+1.91`) | **`60.97%` (`+3.99pp`)** | **`+2.08pp [+1.63, +2.54]` / `-0.0688` NLL** |
| Familiar Openings (`seen >= 5`) | `63.77%` | — | `94.41%` | **`94.71%`** | `+0.30pp [-0.04, +0.67]` *(already maxed)* |
| Novel Unseen Positions (`seen < 5`) | `57.08%` | `58.86%` | `59.67%` (`+2.59`) | **`61.63%` (`+4.55pp`)** | **`+1.97pp [+1.51, +2.38]` / `-0.0650` NLL** |
| Middlegame / Endgame Top-1 | `54.84% / 59.54%` | `56.60% / 61.66%` | `56.94% / 61.23%` | **`58.91% / 63.45%`** | **`+1.97pp` / `+2.22pp`** |
| Deep Thinks (`>8s`) Top-1 / NLL | `33.89%` / `1.9932` | `36.14%` / `1.9157` | `36.54%` / `1.9303` | **`37.80%` / `1.8343`** | `+1.26pp` / **`-0.0960` NLL** |
| Startpos Rollout vs. Gen `5M` (`T=1.03`) | `49.80%` *(ctrl)* | — | `47.98% [46.02, 50.02]` | **`55.60% [52.65, 58.45]`** *(1k)* | Natural `99.2%` `2.Nc3`, `94.7%` `1...g6` |
| Move-11 Rollout vs. Gen `5M` / Style | `53.20%` *(ctrl)* | — | `49.70%` / `0.923 (IN_BAND)` | **`54.60%` / `1.228 (IN_BAND)`** *(500)* | Startpos vs. gen `79M`: `43.50%` *(500)* |

- **Takeaway:** The `20.2 MiB` browser `5M` model captures **75%** of the total accuracy gain (`+5.50pp` of `+7.30pp`) and **~99%** of opening repertoire memorization (`94.4%` vs. `94.7%`) with zero server cost. Moving to a `301 MiB` server-scale `79M` model doubles post-opening personalization on unseen middlegames and endgames (`+1.91pp → +3.99pp` moves 11+), confirming that `5M`'s post-opening plateau was a genuine capacity ceiling. Registered as `kept` server-scale benchmark (`full79m_nc3_kl010`); browser champion remains **`full_nc3_kl010_all`** / **`release_kl010_all`**.
