# Personal Maia-3 Blitz Clone

A personal **3+0 blitz chess clone** trained on 13,047 Chess.com games by fine-tuning **[CSSLab/maia3](https://github.com/CSSLab/maia3)** (`Maia3-5M`) and pairing it with a **stateful Causal GRU think-time model** — running **100% client-side in your browser** via ONNX Runtime Web (WASM), with zero backend server.

**[▶ Play the Live Clone](https://sserrot-chess-bot.pages.dev)** · [Full Experiment Report](results/v2_experiments.md) · [Browser vs. Server & Blitz Ceiling](results/ceiling_and_scaling.md) · [All 125 Tracked Runs](results/RUNS.md)

![Personal Maia-3 Blitz Clone UI](docs/images/app_preview.png)

> **At a glance:** `13,047` training games · `63.28%` exact move match (`65.07%` offline 79M) · `20.16 MiB` chess model + `0.72 MiB` clock model · `$0` server hosting · **AGPL-3.0**

---

## How It Works (Zero Backend)

```mermaid
flowchart LR
    A["Chess.com API<br/>13,047 Blitz Games"] --> B["Chronological Split<br/>Train / Val / Locked Test"]
    B --> C["Maia3-5M Fine-Tuning<br/>KL + WDL Regularized"]
    B --> D["ThinkTimeGRU v3<br/>32 Rhythm Features + 3-Gear MDN"]
    B --> E["Profile &amp; Elo History<br/>Low-Clock + Resign Rule"]
    C --> F["ONNX Export<br/>20.16 MiB FP32"]
    D --> G["JSON Weights<br/>0.72 MiB"]
    E --> H["Profile JSON<br/>6.5 KB"]
    F --> I["Browser Web Worker<br/>React 19 + ONNX Runtime WASM"]
    G --> I
    H --> I
```

- **Runs locally in a Web Worker:** Full-precision FP32 `Maia3-5M` (`20.16 MiB`, under Cloudflare Pages' 25 MiB cap) executes in ~10 ms per move using single-threaded WASM (no `COOP`/`COEP` headers needed).
- **Human blitz rhythm:** A stateful 64-unit Causal GRU + 3-gear Mixture Density Network (`0.72 MiB`) carries pace memory across the game so the bot snaps recaptures, pauses on tactics, premoves, resigns realistically, and flags under time pressure.
- **Play Me Over Time:** Scrub the interactive 2021–2026 Elo timeline right beside the board to face earlier rating eras of the player.
- **Verified parity:** 25 tricky validation positions (castling, en passant, promotions, checks, recaptures, low clocks) match Python inference across Node, Chromium WASM, and WebKit WASM (`tensor = 0.00e+0`, `top5Prob = 3.16e-6`).

---

## Evaluation Results (13,047 Blitz Games)

All models were selected strictly on a held-out chronological validation split (`750` games) and scored once on an untouched chronological test split (`750` newest games, `25,803` headline moves; `--white-move2 Nc3` applied in training to match the player's primary White repertoire while staying off by default for forks). Every number below comes directly from [results/runs.json](results/runs.json).

![Exact move prediction vs mathematical blitz ceiling](docs/images/model_scaling_vs_ceiling.svg)

### Headline Summary (`results/v2_experiments.md`, `results/ceiling_and_scaling.md`)

| Model | Size (FP32) | Test Headline Top-1 | Test NLL | Moves 11+ vs. Generic | Strength vs. Generic (2k games) | Role |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `generic` *(base `maia3-5m`)* | 20.16 MiB | 57.78% | 1.2815 | +0.00pp | 49.80% *(ctrl)* | Baseline |
| `head_nc3` *(last layer only)* | 20.16 MiB | 62.26% | 1.1400 | +0.97pp | 45.23% *(dipped)* | Ablation |
| `full_nc3_base` *(V1 plain SFT)* | 20.16 MiB | 63.12% | 1.1037 | +1.73pp | 48.23% | Previous |
| **`full_nc3_kl010_all`** *(V2 KL+WDL)* | **20.16 MiB** | **63.28%** | **1.1013** | **+1.91pp** | **47.98%** *(release: 47.90%)* | **Shipped (browser)** |
| `full79m_nc3_kl010` *(server 79M)* | 301.0 MiB | **65.07%** | **1.0433** | **+3.99pp** | 55.60% *(1k vs. 5M)* | Offline ceiling |

![Move prediction accuracy across game phases from moves 1-5 to 41+](docs/images/accuracy_by_game_phase.svg)

![Human blitz clock realism: adversarial detectability and pacing gates](docs/images/clock_rhythm_breakthrough.svg)

### Key Takeaways

- **More than opening memorization (`results/v2_experiments.md`, `results/ceiling_and_scaling.md`):** On familiar positions (`>=5` seen), the `20.16 MiB` browser clone hits `94.41%` (virtually matching the past-self oracle), while still delivering **`+2.59pp`** on novel boards (`<5` seen) and staying cleanly inside the target middlegame style band from move 11 (`|c-1| = 0.078`, move-11 release score `48.50%`, natural `99.7%` `2.Nc3` / `96.57%` `1...g6` variety).
- **Human clock rhythm (`results/v2_experiments.md`):** Fixing a move-1 autopilot mismatch and upgrading from a stateless MLP to the stateful **v2.1 `ThinkTimeGRU`** cut held-out timing NLL from `0.0410` to **`0.0146`**, dropped validation Player-vs-Clone timing detectability from `0.9425` to **`0.5846`** (`0.7477` on locked test vs. `0.9523` before), matched live pacing gates (`1.46s` recaptures, `4.50s` complex midgames, `0.76s` under 10s), and reached `49.60%` resignations (real: `51.20%`) with **`0 / 158,324`** illegal moves across 2,000 timed 3+0 games.
- **Browser vs. Server tradeoff (`results/ceiling_and_scaling.md`):** Scaling to the `301.0 MiB` server-only `Maia3-79M` checkpoint adds `+1.79pp` headline and doubles post-opening lift (`+3.99pp` moves 11+, `63.45%` endgame), while the `20.16 MiB` browser `5M` model already captures **75%** of the total accuracy gain at 15× smaller size and `$0` backend cost.
- **Why 100% is impossible (`results/ceiling_and_scaling.md`):** Even in identical repeated middlegame positions, the real player only repeats their own move about `48%` of the time (`~23%` on `>8s` deep thinks), placing the true mathematical blitz ceiling near `68%–71%`.

<details>
<summary><strong>Detailed benchmark tables &amp; full experiment breakdown</strong> (12 model arms, per-move accuracy, and rejected experiments)</summary>

#### Full Model Ladder (`results/step4.md`, `results/step8.md`, `results/step9.md`, `results/v2_experiments.md`)

| Arm | Trainable params | Test Headline Top-1 [95% CI] | Test NLL | Moves 11+ Gain vs. Generic [95% CI] | Paired Moves 11+ Δ vs. `head_nc3` | Startpos Score (2k, `T=1.03`) | Startpos `\|c-1\|` | Move-11 `\|c-1\|` |
| --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| `generic` *(base `maia3-5m`)* | 0 | 57.78% [57.11, 58.42] | 1.2815 | +0.00pp | — | 49.80% *(ctrl)* | 1.00 | 1.00 |
| `head_nc3` | 132,096 | 62.26% [61.58, 62.91] | 1.1400 | +0.97pp [0.54, 1.38] | ref | 45.23% [43.23, 47.25] | 0.239 | 0.326 |
| `lora_r8_nc3` *(rejected)* | 361,472 | 62.98% [62.29, 63.66] | 1.1077 | +1.59pp [1.14, 2.05] | +0.62pp / -0.0284 NLL | — | — | — |
| `lora_r32_nc3` *(rejected)* | 1,049,600 | 63.14% [62.47, 63.80] | 1.1090 | +1.79pp [1.32, 2.28] | +0.82pp / -0.0268 NLL | 45.02% [43.03, 46.92] | 0.372 | 0.373 |
| `last2_nc3` | 1,285,504 | 62.53% [61.84, 63.23] | 1.1208 | +1.20pp [0.77, 1.66] | +0.23pp / -0.0142 NLL | — | — | — |
| `last4_nc3` | 2,438,400 | 62.75% [62.08, 63.42] | 1.1121 | +1.37pp [0.94, 1.81] | +0.40pp / -0.0229 NLL | — | — | — |
| `full_nc3` *(from `head_nc3`)* | 5,096,960 | 62.93% [62.27, 63.60] | 1.1095 | +1.57pp [1.09, 2.06] | +0.61pp / -0.0258 NLL | — | — | — |
| `full_nc3_base` *(V1 SFT, `kept`)* | 5,096,960 | 63.12% [62.42, 63.82] | 1.1037 | +1.73pp [1.27, 2.20] | +0.76pp / -0.0325 NLL | 48.23% [46.07, 50.18] | 0.338 | 0.091 |
| **`full_nc3_kl010_all`** *(V2, `chosen`)* | **5,096,960** | **63.28% [62.57, 63.97]** | **1.1013** | **+1.91pp [1.48, 2.38]** | **+0.95pp / -0.0371 NLL** | **47.98% [46.02, 50.02]** | **0.302** | **0.078** |
| `release` *(V1 all games)* | 5,096,960 | *(trained on all splits)* | — | — | — | 47.48% [45.52, 49.38] | 0.449 | 0.139 |
| **`release_kl010_all`** *(shipped)* | **5,096,960** | *(trained on all splits)* | — | — | — | **47.90% [45.82, 49.90]** | **0.384** | **0.188** |
| `full79m_nc3_kl010` *(server 79M)* | 76,794,368 | **65.07% [64.40, 65.77]** | **1.0433** | **+3.99pp [3.48, 4.51]** | +3.03pp / -0.1060 NLL | 55.60% [52.65, 58.45] *(1k vs. 5M)* | 0.383 | 0.228 |

#### Per-Move-Number Accuracy (`results/step4.md`, `results/v2_experiments.md`)

| Moves | Positions | Generic Top-1 (NLL) | `head_nc3` Top-1 (Δ vs. Gen) | `full_nc3_base` Top-1 (NLL) | `full_nc3_kl010_all` Top-1 (Δ vs. Gen) | `full_nc3_kl010_all` NLL (Δ vs. Gen) |
| --- | ---: | --- | --- | --- | --- | --- |
| 1–5 | 2,394 | 68.30% (1.1849) | 94.61% (+26.31) | 95.28% (0.2036) | **95.41% (+27.11)** | 0.2184 (-0.9665) |
| 6–10 | 2,375 | 54.23% (1.3427) | 67.83% (+13.60) | 69.81% (0.9540) | **69.77% (+15.54)** | 0.9547 (-0.3880) |
| 11–15 | 3,647 | 53.55% (1.4135) | 54.98% (+1.43) | 57.20% (1.2835) | **57.09% (+3.54)** | 1.2792 (-0.1343) |
| 16–20 | 3,472 | 55.01% (1.3385) | 55.85% (+0.84) | 57.00% (1.2745) | **57.11% (+2.10)** | 1.2680 (-0.0705) |
| 21–30 | 5,685 | 56.82% (1.3029) | 57.31% (+0.49) | 57.68% (1.2598) | **57.98% (+1.16)** | 1.2539 (-0.0490) |
| 31–40 | 3,837 | 58.30% (1.2246) | 59.58% (+1.28) | 59.94% (1.1769) | **60.39% (+2.09)** | 1.1740 (-0.0506) |
| 41+ | 4,393 | 60.44% (1.1682) | 61.46% (+1.02) | 61.55% (1.1247) | **61.67% (+1.23)** | 1.1213 (-0.0469) |

**What we tried & rejected (full registry in [`results/RUNS.md`](results/RUNS.md)):**
- **INT8 quantization (`6.47 MiB`):** Dropped to `97.915%` top-1 agreement vs. FP32 (below our `99.0%` bar) — shipped FP32 (`20.16 MiB`).
- **LoRA `r8`/`r32`:** Tied top-1 (`63.14%`), but failed the strength gate at `45.02%` vs. generic Maia (`-3.20pp` paired vs. full SFT).
- **`79M → 5M` distillation (5 arms):** Hit the `5M` parameter-capacity wall (`1.1974` vs. `1.1976` val m11 NLL) while pulling style back toward generic Maia; rejected strictly on validation without touching test.
- **Scheduled-sampling clock (`think_time_ss_mild`):** Raised Player-vs-Clone AUC (`0.9735` vs. `0.9571`); rejected in favor of the stateful `ThinkTimeGRU` v3.

*Deep-dive reports:* [`results/step4.md`](results/step4.md) – [`results/step9.md`](results/step9.md) · [`results/v2_experiments.md`](results/v2_experiments.md) · [`results/ceiling_and_scaling.md`](results/ceiling_and_scaling.md) · [`results/RUNS.md`](results/RUNS.md)

</details>

---

## Fork for Yourself (Train a Clone on Your Own Games)

No username or absolute path is hardcoded anywhere in the repo. Pass `--player <username>` (or set `CHESS_PLAYER`) to train a clone of your own Chess.com blitz archive.

### 1. Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install torch==2.11.0
pip install -r requirements.txt
npm ci --prefix frontend
```

### 2. Train & Export Your Browser Clone

```bash
export CHESS_PLAYER="your_chesscom_username"

# 1) Download blitz games & build chronological train / val / test splits
PYTHONPATH=. python pipeline/01_export_chesscom.py --username "$CHESS_PLAYER"
PYTHONPATH=. python pipeline/02_prepare_dataset.py --player "$CHESS_PLAYER"

# 2) Cache tensors & fine-tune Maia3-5M (KL + WDL regularized, ~90s/epoch on RTX 3080)
PYTHONPATH=. python pipeline/03_finetune_maia3.py --mode encode --cache-dir data/encoded_cache
PYTHONPATH=. python pipeline/03_finetune_maia3.py --mode full --no-head-init --arm-name full_kl010_all \
  --cache-dir data/encoded_cache --epochs 3 --select-metric m11_nll \
  --kl-weight 0.10 --wdl-kl-weight 0.5  # saves artifacts/maia3_full_kl010_all_best.pt

# 3) Score on held-out test, fit sampling temperature T on val, and train final release
PYTHONPATH=. python pipeline/eval_suite.py --arm full_kl010_all --checkpoint artifacts/maia3_full_kl010_all_best.pt
PYTHONPATH=. python pipeline/eval_rollouts.py --mode temp_fit \
  --checkpoint artifacts/maia3_full_kl010_all_best.pt --out-json artifacts/temp_fit_val.json
PYTHONPATH=. python pipeline/03_finetune_maia3.py --mode full --no-head-init --arm-name release \
  --combine-all-splits --epochs 3 --kl-weight 0.10 --wdl-kl-weight 0.5
cp artifacts/maia3_release_best.pt artifacts/maia3_5m_personal.pt

# 4) Train stateful GRU think-time clock, calibrate profile & export ONNX bundle
PYTHONPATH=. python analytics/01_extract_features.py --player "$CHESS_PLAYER"
PYTHONPATH=. python pipeline/04_train_think_time.py --reextract --checkpoint artifacts/maia3_5m_personal.pt \
  --arch gru --epochs 30 --batch-size 64 --lr 0.0015 --history-dropout 0.25
PYTHONPATH=. python pipeline/05_calibrate_profile.py --player "$CHESS_PLAYER" \
  --checkpoint artifacts/maia3_5m_personal.pt --base-temperature 1.03 --default-top-p 0.95
PYTHONPATH=. python pipeline/06_export_onnx.py --test-int8 --checkpoint artifacts/maia3_5m_personal.pt \
  --arm release  # training settings come from artifacts/run_release/run_config.json

# 5) Copy content-hashed assets into frontend/public/models/ (checks SHA-256 & <25 MiB cap)
node frontend/scripts/fetch-models.mjs
npm run dev --prefix frontend
```

<details>
<summary><strong>Optional:</strong> Style rollouts, timing Turing test, MLflow dashboard, Colab &amp; desktop GUIs (<code>maia3-uci</code>)</summary>

```bash
# Batched GPU strength & style rollouts
PYTHONPATH=. python pipeline/style_fingerprint.py --mode reference \
  --player "$CHESS_PLAYER" --out-json artifacts/style_reference.json
PYTHONPATH=. python pipeline/eval_rollouts.py --mode startpos \
  --checkpoint artifacts/maia3_5m_personal.pt --num-games 2000 \
  --elo 1650 --temperature 1.03 --top-p 0.95 \
  --out-json artifacts/rollout_release_startpos.json \
  --games-out artifacts/rollout_release_startpos.jsonl

# Adversarial timing fingerprinter & ECharts game analytics report
PYTHONPATH=. python pipeline/eval_timing_fingerprint.py --player "$CHESS_PLAYER" \
  --clone-timed-jsonl artifacts/rollout_release_timed.jsonl \
  --out-json artifacts/timing_fingerprint_report.json
PYTHONPATH=. python analytics/02_build_payload.py --player "$CHESS_PLAYER"
PYTHONPATH=. python analytics/03_render_html.py

# Local MLflow experiment dashboard & README chart regeneration
PYTHONPATH=. python pipeline/mlflow_sync.py
PYTHONPATH=. python pipeline/generate_readme_charts.py

# Play in Nibbler / En Croissant / Cute Chess via maia3-uci (1850 = 1650 Chess.com + 200 offset)
maia3-uci --model maia3-5m --checkpoint-path artifacts/maia3_5m_personal.pt \
  --device cpu --no-use-amp --use-uci-history --elo 1850 --temperature 1.03
```

No local GPU? `pipeline/03_finetune_maia3.py` supports per-epoch checkpointing (`--resume`) and `pipeline/colab_watch.py` streams checkpoints and metrics down from a detached Google Colab session automatically.

</details>

---

## Development, Testing & Hosting

```bash
PYTHONPATH=. pytest -q tests analytics/tests   # Python unit & README registry tests
npm test --prefix frontend                     # Frontend unit + 25-fixture Node ONNX/GRU parity
npm run build --prefix frontend                # TypeScript check & production Vite bundle
npm run test:e2e --prefix frontend             # Chromium & WebKit real-browser WASM + UI E2E
```

For static hosting (e.g. Cloudflare Pages): set `VITE_SOURCE_URL` at build time (see [frontend/.env.example](frontend/.env.example)) for the AGPL-3.0 footer source link, and optionally `MODEL_RELEASE_BASE_URL` before `node frontend/scripts/fetch-models.mjs` to pull model assets in CI.

## License & Hygiene

- **License:** **AGPL-3.0** ([LICENSE](LICENSE)), matching upstream `CSSLab/maia3`. Third-party notices live in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Privacy:** Never commit `data/`, `artifacts/`, model weights (`.pt`, `.onnx`), raw game files, usernames, or absolute host paths.
