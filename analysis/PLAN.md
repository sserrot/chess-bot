# Plan: pure-browser personal blitz clone (revised)

Revised 2026-11-30, updated 2026-12-05 to match the code after Round 8 (changes marked **[changed 5 Dec]** or **[added 5 Dec]**). This is the original "Agent Handoff Specification" rewritten to include the review changes and the owner's decisions since. It is a reconstruction: the original text was not saved, so wording differs, and where the original and this document disagree, this one is current.

Each change from the original is marked **[changed]**, **[added]** or **[dropped]** with a one-line reason. Evidence is in [REPORT.md](REPORT.md); the detailed instructions sent to the agent are in [FEEDBACK.md](FEEDBACK.md); progress is in [STATUS.md](STATUS.md).

## 1. Objective and rules

Build a reproducible, fork-friendly open-source repository that turns a player's Chess.com blitz archive into:

1. **A playable blitz bot that runs entirely in the browser**, hosted as a static site on Cloudflare Pages. It runs a personalised Maia-3 (5M) network and a personal think-time model through `onnxruntime-web`. No backend.
2. **A standalone interactive HTML analytics dashboard** (`artifacts/blitz_report.html`).

**Constraints**

- **Model:** `CSSLab/maia3` `Maia3-5M`, fine-tuned on a Colab GPU, kept as a pure `state_dict` checkpoint that also loads in `maia3-uci`.
- **Browser model format:** FP32 ONNX, about 21 MB. **[changed]** The original specified FP16 (~10.8 MB). FP32 fits under Cloudflare's 25 MiB per-file limit and avoids FP16 support risk in the browser's WASM backend.
- **Licence:** AGPL-3.0 for the repository (Maia-3 is AGPL-3.0, python-chess is GPL-3.0), with attribution in the README and app footer.
- **Git hygiene:** never commit `.onnx`, `.pt`, `.pgn`, `.parquet`, `.jsonl`, `.csv` or generated report HTML. Publish model files to GitHub Releases and fetch them at build time.
- **Player identity:** scripts take the username from a flag or the `CHESS_PLAYER` environment variable, so the pipeline works for anyone who forks it; the exported profile uses a display name. **[changed 5 Dec]** Privacy is no longer a goal: the owner's chess data is public, and the shipped profile includes a monthly rating history (`elo_history`).
- **No Chess.com branding.**
- **Time control: 3+0 only.** **[changed]** The original offered the player's top 3–4 presets. 13,009 of 13,020 games are 3+0, so other presets would be extrapolation.

## 2. Repository structure

```text
├── LICENSE, README.md, requirements.txt
├── pipeline/
│   ├── 01_export_chesscom.py      # raw_blitz.pgn + raw_blitz_meta.jsonl
│   ├── 02_prepare_dataset.py      # chronological train / val / test, recency weights, clocks
│   ├── 03_finetune_maia3.py       # encode, baseline sweep, training arms
│   ├── 04_train_think_time.py     # 26-feature, 3-component log-normal mixture think time + premove
│   ├── 05_calibrate_profile.py    # low-clock Elo/temperature deltas, profile JSON
│   ├── 06_export_onnx.py          # FP32 ONNX, think-time JSON, moves, manifest, parity fixtures
│   ├── 07_behavioral_report.py    # opening overlap, blunder rate, think-time, resign/flag rates
│   ├── eval_suite.py              # [added] one evaluator for every arm: headline, per-move table, paired CIs
│   ├── style_fingerprint.py       # [added] style metrics for player, opponents, generic, clone
│   ├── eval_rollouts.py           # [added] batched clone-vs-generic game generator, untimed and timed
│   ├── eval_timing_fingerprint.py # [added] timing-sequence classifier (Turing test on think times)
│   ├── colab_watch.py             # [added] downloads Colab outputs as they appear
│   ├── clocks.py, common.py, features.py, export_helpers.py
├── analytics/                     # extractor, payload builder, ECharts report
├── analysis/                      # [added] this folder: plan, report, feedback, status, scripts
├── frontend/
│   ├── scripts/fetch-models.mjs   # build-time model fetch with SHA-256 check
│   ├── public/_headers            # caching only
│   ├── e2e/                       # [added] Playwright parity in real browsers
│   └── src/engine, hooks, utils
└── tests/
```

**[dropped]** `backend/` (FastAPI), the root-level legacy scripts, `frontend/functions/api/score.ts` and `pipeline/common/` as a package. The backend contradicted the pure-browser goal; the scoreboard is cut (section 7).

## 3. Data flow

| Stage | Where | Output |
|---|---|---|
| 1. Export | Local | `raw_blitz.pgn`, `raw_blitz_meta.jsonl` |
| 2. Analytics | Local | `games.parquet`, `moves.parquet`, `blitz_report.html` |
| 3. Dataset prep | Local | `train.jsonl`, `val.jsonl`, `test.jsonl` |
| 4. Training | Local GPU (the reported runs used an RTX 3080) or Colab | `maia3_5m_personal.pt`, `think_time_model.pt`, `player_profile.json`, `eval_summary.json` |
| 5. Export | Local or Colab | hashed `.onnx`, think-time JSON, moves JSON, profile JSON, `manifest.json`, parity fixtures |
| 6. Build and deploy | Cloudflare Pages CI | static site |
| 7. Play | Visitor's browser | move and think time computed locally in a Web Worker |

Analytics (stage 2) shares only the export with the bot and does not block it. **[changed]** The original ran it as a mandatory Phase 2 in a strict sequence.

## 4. Pipeline and modelling

### A. Export

Unchanged: serial monthly fetch with back-off, filter to standard-rules blitz, dedupe by game id, sort by end time, keep the PubAPI metadata.

### B. Clocks and rating

- One shared clock parser (`pipeline/clocks.py`) used by both pipeline and analytics.
- Think time = previous own clock − current own clock (+ increment). Premove flag at ≤ 0.15s.
- **Rating offset:** keep a single shared constant, default +200, but it is not a tuning lever. **[changed]** A sweep showed +0 and +200 score within 0.2 points of each other.
- **Opponent rating input for a visitor:** a UI setting, defaulting to the clone's own rating. **[added]** The original did not specify it.

### C. Dataset

- Only the player's own moves, with up to 8 plies of history.
- **Three-way chronological split:** train / val (750 games) / test (newest 750 games). **[changed]** The original used one 750-game hold-out for checkpoint selection, A/B decisions, calibration and the final score.
  - Val: checkpoint selection and every A/B decision.
  - Test: touched once per arm, for the reported numbers.
  - Calibration (section E): fitted on recent training moves, never on val or test.
- **Recency weighting:** 365-day half-life with a 0.25 floor, tested against 180 and 90 days on validation moves 11+ and Black openings; 365 days won (`results/step5.md`). **[changed]** Round 6 replaced the earlier idea of half-lives counted in games.
- **White opening target: 2.Nc3.** **[added, owner decision]** The player switched from 2.Nc3 to 2.d4 in the newest ~750 games; the clone should play the 12,000-game 2.Nc3 repertoire. So:
  - In games where the player is White and their second move is not 2.Nc3, drop the player's moves 1–10 from training. Keep moves 11 onward.
  - Report White-opening accuracy separately for test games where the player did play 2.Nc3, and exclude White moves 1–10 of the other test games from the headline table (show both versions once).

### D. Policy fine-tuning

- Read upstream `maia3` source first and reuse its tokeniser, rating encoder and move vocabulary. The real input contract is a single `[batch, 64, 97]` token tensor plus integer ratings. **[changed]** The original guessed separate `tokens` and `history` tensors.
- **Baseline:** zero-shot Maia3-5M at its best rating setting (sweep), not only at +200. **[changed]**
- **Arms, all compared on the same split:** **[changed]** The original made head-only the default and gated anything deeper on it.
  1. Head-only (policy head).
  2. LoRA on all blocks.
  3. Last 2–4 blocks unfrozen.
  4. Full fine-tune, backbone learning rate 1e-5 to 3e-5, early stopping on val loss.
  5. A larger Maia-3 variant if the registry has one.
- **Learning curve** for the best arm: most recent 1k / 2k / 4k / 8k / all games.
- **Rolling evaluation:** train through game N, test on the next 750, for several N. **[added]**
- **What to report for every arm:** overall top-1 and loss on test, the per-move-number table (1–5, 6–10, 11–15, 16–20, 21–30, 31–40, 41+), and the gain on positions outside the player's known positions. The target is the gain after move 10, which is about +1 point for the first model. **[added]**
- **Gate:** the chosen arm beats the best zero-shot baseline on test by a stated margin with a bootstrap interval, not merely "beats zero-shot". **[changed]**
- **Training mechanics:** encode the dataset once and cache it; run each arm as a separate detached job that logs and checkpoints every epoch. **[added]** One blocking job repeatedly hit the 10-minute Colab exec timeout.
- **Release checkpoint:** after evaluation is locked, retrain with the chosen recipe on all games (train + val + test), subject to the 2.Nc3 rule in section C. **[added]**
- **Do not build an opening book.** A frequency table from the player's own games did not beat the model. **[added, tested and rejected]**

### E. Think time and time trouble

- Features (26, all causal): policy entropy, top-1 probability, top-2 gap, win probability, legal-move count, ply, tactical flags, material, both clocks, previous think times, and the bot's own recent rhythm (previous 2–4 thinks, a 5-move average, fast-move streak, count of long thinks).
- Model: small MLP giving a 3-component log-normal mixture and a premove probability. Shipped as JSON weights evaluated in TypeScript. **[changed]** The original exported a single log-normal as a second ONNX model; the mixture replaced the single log-normal in step 7 (`results/step7.md`).
- The bot's own previous think times feed the next prediction, so pacing is streaky. **[added]**
- The policy features used to train and evaluate this model must come from a checkpoint that has not trained on the evaluation games. **[added 5 Dec]** See FEEDBACK.md Round 9 step 2.
- Low-clock buckets (>60s, 30–60s, 15–30s, 5–15s, <5s) each get a rating and temperature adjustment fitted on recent training moves.
- **Gates must be reported honestly.** On the first model the recapture median was 1.66s (target under 1.5s) and the under-10s median was 1.15s (target sub-second). Either fix or state that they failed. **[added]** On the release model the sampled recapture median is 1.37s but the deterministic one is 1.61s, and the player's own median is 1.50s; report both, never a bare PASS (`results/step7.md`, Round 9 step 2).
- **Resignation:** the bot resigns when well behind in material with a very low win probability for several consecutive moves, unless the opponent is nearly out of time. **[added]** The original had no resignation behaviour.

### F. Export and parity

- FP32 ONNX with content-hashed filenames and a `manifest.json` carrying size and SHA-256 for every file. **[changed]** The original used fixed filenames, which combined with immutable caching would have stopped retrained models reaching returning visitors.
- 25 parity fixtures covering both colours, short and long histories, castling, en passant, promotion, recapture and every clock bucket. They check input tensors, top-5 move probabilities, think-time features and think-time outputs.

## 5. Frontend

- **Engine:** `onnxruntime-web` in a Web Worker, WASM backend, one thread. **[changed]** The original used WebGPU with a multi-threaded WASM fallback, which needs cross-origin isolation headers and special handling for in-app browsers. A 5M-parameter model does not need it.
- **Caching:** rely on HTTP caching of hashed filenames. **[changed]** The original added a separate Cache API / IndexedDB layer.
- **Loading gate:** download progress, then a warm-up inference before a game can start.
- **Clocks:** anchored to `performance.now()`, tenths under 20 seconds, correct timeout and insufficient-material handling.
- **Bot move loop:** the worker returns a move and a think time; the main thread waits out the think time on a timer while the clock runs. All inference stays off the main thread.
- **Premoves:** one queued premove, 0.1s deduction, cancelled if illegal.
- **Controls:** colour, undo, resign, and timed PGN copy/download. Rating, temperature and top-p come from the shipped profile (T = 1.03, top-p 0.95); bot resignation and flagging are always on. A monthly rating-history chart is drawn from `elo_history` in the profile. **[changed 5 Dec]** The redesign removed the rating, temperature, top-p, time-trouble, flagging and diagnostics controls.
- **Tests:** parity in Node and in real browsers (Chromium and WebKit) through Playwright; unit tests for the clock and premove hooks. **[added]** The original parity gate ran only in Node.

## 6. Analytics dashboard

Unchanged from the original: multiprocess extraction to parquet, normalised terminations and openings, a compact JSON payload, one standalone ECharts HTML file with five tabs (overview and terminations; clock and time trouble; tilt, sessions and time of day; openings and style; notable games), global filters, sample sizes shown and small buckets muted.

## 7. Deployment

- **Host:** Cloudflare Pages, static.
- **Build:** `fetch-models.mjs` reads `MODEL_RELEASE_BASE_URL`, downloads the manifest and files, verifies SHA-256, and asserts each file is under 25 MiB.
- **Headers:** `manifest.json` is `no-cache`; hashed model files and the ONNX runtime files are immutable for a year. No COOP/COEP. **[changed]**
- **Scoreboard:** cut. **[dropped]** An unauthenticated public counter is trivially spammable and adds a backend to a project whose point is having none.

## 8. Evaluation: does it play like the player?

**[added]** The original had move-match accuracy only.

1. **Move match by phase** (section 4D): the per-move-number table on test.
2. **Behavioural report** (`07_behavioral_report.py`): opening overlap, blunder rate by phase, think-time distributions, resignation and flagging rates.
3. **Style fingerprint** (FEEDBACK.md Round 4, Part B governs):
   - Reference tables for the player and opponents, on all games and on the last 3,000. For the last-3,000 table, exclude White games whose second move is not 2.Nc3, in line with the repertoire decision.
   - Rollouts: 2,000 full games against generic Maia plus a generic-versus-generic control, and 1,000 paired rollouts starting from real move-11 positions, per arm.
   - Closeness = (clone − generic Maia) ÷ (player − generic Maia), computed only on high-signal traits: kingside-castling rate, never-castled rate, median castling move, bishop-takes-knight rate, queen share of moves 11–40, piece-retreat rate, pawn share of moves 11–40.
   - Closeness is judged two-sided: 1.0 is a match, and values well above 1 mean the clone exaggerates the trait. Report |closeness − 1| alongside closeness. **[added 5 Dec]**
   - Everything else is reported as raw values with bootstrap intervals.
4. **Strength guardrail:** flag any arm scoring below 46% against generic Maia at matched rating. Report the interval against the 46–54% band; an interval that reaches below 46% is not a plain pass.
5. **Timed check:** one 2,000-game 3+0 rollout of the release model with think-time and low-clock scaling active, for flagging rate, resignation rate and game length. Generic Maia uses a think-time model fitted on the opponents' moves, not the player's. **[changed 5 Dec]**
6. **Timing Turing test** (`eval_timing_fingerprint.py`): a classifier trained only on per-move think-time sequences. The test that counts is player versus clone, where an AUC near 0.5 means the clone's timing cannot be told apart; player-versus-opponents is reported as context. Run the shuffled-order control on both player and clone games. **[added 5 Dec]**
7. **Release checks:** the clone plays 2.Nc3 after 1.e4 at close to the player's historical 93%; median closeness and per-metric intervals are reported as measured, without tuning temperature or top-p to improve them.

## 9. Phases and gates

Phases 3 to 6 are no longer strictly sequential: the browser engine was spiked on the first model, and retraining now feeds back into export. **[changed]**

| Phase | Deliverables | Gate |
|---|---|---|
| 1. Repo and export | Scaffold, licence, exporter, clock utilities | Full export with no duplicates; clock maths tested |
| 2. Analytics | Parsers, extractor, payload, report | Under 0.5% unknown terminations; report opens offline with no errors |
| 3. Dataset and policy | Three-way split, baseline sweep, training arms | Chronological split verified; chosen arm beats best baseline on test with an interval; per-move table reported; checkpoint loads in `maia3-uci` |
| 4. Think time and calibration | Think-time model, profile | Beats per-ply median baseline on test; pacing gates met or failures stated |
| 5. Export and parity | Hashed FP32 ONNX, manifest, fixtures | Files under 25 MiB; probability drift within tolerance |
| 6. Browser app | Worker engine, UI, tests | Parity in Node and real browsers; full 3+0 games as both colours; premoves, flagging and resignation work; PGN imports cleanly |
| 6b. Style evaluation | Fingerprint, rollouts, behavioural report | Tables in README for every arm; strength guardrail passed; 2.Nc3 release check passed |
| 7. Deploy | Release upload, Pages deploy, README | Site loads and plays on desktop, mobile and an in-app browser; repeat visits do not re-download |

## 10. Guardrails for the agent

1. Read the upstream `maia3` source before writing training or export code. Never guess tensor layouts.
2. Never block the main thread: inference in the worker, think delays on client timers.
3. Never commit binaries, game data or the player's username.
4. Keep the `state_dict` checkpoint loadable by `maia3-uci` for desktop GUIs.
5. Report what was measured. Failed gates are stated, test is touched once per arm, and sampling settings are not tuned to flatter a metric. **[added]**
6. Style statistics are an evaluation only. Do not use them as training targets or hand-coded move biases. **[added]** The 2.Nc3 rule in section 4C is the one deliberate exception, and it works by choosing training data, not by biasing moves at play time.
7. Commit in small logical steps as work lands. **[added]**
