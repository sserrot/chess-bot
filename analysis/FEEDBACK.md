# Feedback for the training agent

Consolidated on 2026-11-30. This file collects every round of feedback given to the agent building the blitz clone, in the order it was written. Where a later round supersedes an earlier one, that is marked. The evidence behind the numbers is in [REPORT.md](REPORT.md).

Status of each item is in [STATUS.md](STATUS.md). The plan these rounds amend is in [PLAN.md](PLAN.md).

**Start with Round 9:** Rounds 6–8 are done, and Round 9 is the current list of work (steps 1-9). It supersedes earlier rounds where they conflict. Round 5 (the clone plays 2.Nc3) still applies to all training. Rounds 6–8 remain as the record of how the current model was built.

---

## Round 0: review of the original plan

Given before any code was reviewed. The agent later adopted most of these.

**Fix**

1. The validation set was reused for checkpoint selection, A/B decisions, calibration and the final score. Split three ways: train / val / untouched test.
2. Head-only fine-tuning is probably too weak as the default. Make a low-learning-rate full or LoRA fine-tune an equal arm, not something gated on Stage 1 succeeding.
3. "Beats zero-shot" is too easy a gate. Compare against zero-shot Maia at its best Elo setting and require a minimum margin.
4. Fit the Elo offset by sweeping it; do not hard-code +200. Specify what the opponent Elo input is for an anonymous visitor.
5. Immutable caching on unhashed model filenames means retrained models never reach returning visitors. Put a content hash in the filename.
6. The riskiest integration (ONNX in a real browser) was scheduled last. Spike it first.

**Simplify**

- Drop COOP/COEP headers and multi-threaded WASM; a 5M-parameter model is fast enough single-threaded.
- Ship FP32 (21 MB, under the 25 MiB limit) and avoid FP16 risk.
- Decouple the analytics dashboard from the bot's phase sequence.
- Cut or defer the public scoreboard.

**Gaps**

- No resignation or draw behaviour.
- Think times sampled independently per move.
- Low-clock calibration data is thin; fit it on training data.
- Anonymisation was partial.

---

## Round 1: repo and evaluation hygiene

```text
Review of current state (main checkout, mid Phase 6). The substance is good: parity tests pass, tsc is clean, and following upstream's real [64,97] token contract over the plan's guess was right. Please address the following, in this order.

1. Commit now. The only commit is an empty "Initial commit" and all work is untracked. Check .gitignore first, then commit in logical chunks (pipeline, analytics, frontend). No .pt/.onnx/.pgn/.parquet/.csv/report HTML in history.

2. Simplify time controls to 3+0 only. 13,009 of 13,020 games are 3+0, so 3+2 and 5+0 are extrapolation. Remove the preset picker and the other presets from the profile export, the fallback profile in client.ts, and the UI. Drop increment handling from the UI path where it only exists for those presets. Keep the PGN [TimeControl] tag as "180".

3. Remove the legacy path. The goal is pure-browser. Delete or move to legacy/: backend/, ApiEngineClient and VITE_ENGINE_MODE, tests/test_backend.py, and the root duplicates (export_blitz.py, analyze_games.py, finetune_maia3.py, the notebook if pipeline/03 replaces it, the root .pt and .pgn copies). Analytics should use the shared clock parser, not its own analytics/parsers/clocks.py.

4. Rewrite the README. It still describes a FastAPI /move backend and says to keep the deployment private. It should describe the browser architecture, the fork-and-clone-yourself flow, and AGPL-3.0 attribution.

5. Fix the evaluation honesty problems.
   a. Split three ways: train / val / untouched test. Val currently picks the best epoch, decides the A/B tests and is the headline number. Report the final number on test only.
   b. Baseline: sweep elo_self for zero-shot Maia3-5M and compare against its best setting, not only the +200 offset.
   c. Stage 2 was 2 epochs on the last block at 2e-5. That is not a real test. Run a proper low-LR full or LoRA fine-tune arm before concluding head-only wins.
   d. Two Phase 4 gates are missed but reported as fine: recapture median 1.66s (gate <1.5s) and <10s-clock median 1.15s (gate sub-second). Either fix the model or state plainly that the gates failed and why that is acceptable.

6. Add a "does it play like me" report beyond move-match: opening repertoire overlap (first 8 plies, bot self-play vs my games), blunder/accuracy rate by game phase vs mine, think-time distribution by phase vs mine, and resignation/flagging rates. Put the numbers in the README.

7. Before Phase 7: run the parity fixtures in a real browser (Playwright, Chromium and WebKit), not only Node. Add unit tests for useBlitzClock and usePremove. allowBotFlagging is hard-coded true in the worker; make it a setting or remove the parameter.

Do not start the Cloudflare deploy or the scoreboard until 1-5 are done.
```

---

## Round 2: model analysis and GPU experiments

```text
Analysis of the current personal checkpoint (artifacts/maia3_5m_personal.pt, trained on the OLD split) scored on the NEW data/test.jsonl (newest 750 games, 28,535 moves). Note: your new val.jsonl was inside the old training set, so do not report the current checkpoint on val; retrain first.

FINDINGS
- Overall top-1: generic maia3-5m 57.5% (NLL 1.296), personal 61.5% (NLL 1.195). Gain +3.97 pts, 95% CI [3.56, 4.39], bootstrap over games.
- Gain by move number: 1-5 +14.6 | 6-10 +9.7 | 11-15 +2.0 | 16-20 +0.9 | 21-30 +0.7 | 31-40 +0.9 | 41+ +1.0.
- Positions seen >=5x in the player's history (11.8% of moves): generic 64.7%, personal 85.8%. All other positions: 56.5% vs 58.2% (+1.7).
- Head-only SFT has learned the repertoire and almost nothing about middlegame/endgame style.
- REPERTOIRE DRIFT: as White after 1.e4 the player played 2.Nc3 ~93% of the time for 12k games, then switched to 2.d4 in the newest ~750 (83% vs 1...e5, 74% vs French, 66% vs Caro-Kann, 76% vs 1...g6). The model plays the old line. White: gain +2.0, NLL no better than generic (1.345 vs 1.343). Black: gain +5.8 (1...g6 vs everything, 96%, stable).
- Self-consistency ceiling (leave-one-out on positions seen >=20x): moves 1-5 93.4% top-1, moves 6-10 80.4%. Model gets 79.1% and 63.1%.
- By think time: <=0.2s 88.7% | 0.2-1s 76.2% | 1-3s 63.9% | 3-8s 48.8% | >8s 34.6%. Long thinks are where the model fails, and the personal gain there is ~+1.
- Calibration is good (mean confidence 63.6% vs 61.5% hit; 0.9+ bin is 95.8% conf vs 92.0% hit, consistent with the opening drift). Temperature tuning will not buy accuracy.
- Elo offset sweep (self offset -200/0/+200/+400/+600): generic 56.3/57.5/57.5/56.8/55.4, personal 60.2/61.3/61.5/60.7/59.5. +0 and +200 tie; the offset is not a lever.
- A frequency book from the player's own games does NOT beat the model in book positions (84.3% vs 85.8%); hybrid changes overall top-1 by <0.1. Do not build a book for accuracy.

WHAT TO DO ON THE GPU
1. Retrain on the new split, select on val, report on test once. Report the per-move-number table above for every run, not just the overall number. The target metric is the gain on moves 11+ and on out-of-book positions (currently +1.7).
2. Capacity ladder, same data and split: (a) head-only [current], (b) LoRA on all blocks, (c) last 2-4 blocks unfrozen, (d) full fine-tune at 1e-5 to 3e-5 with early stopping on val NLL. Add a larger Maia-3 variant if the registry has one. If out-of-book gain stays under ~+2.5 across all of them, that is the practical ceiling.
3. Learning curve: for the best method, train on the most recent 1k / 2k / 4k / 8k / all games and plot test top-1 overall and for moves 11+. Flat means data-saturated.
4. Recency: the 365-day half-life with a 0.25 floor is far too slow for a repertoire switch. Try half-lives of ~500 and ~1500 games, and a recent-only fine-tune pass at the end. Judge by White moves 1-10 on test.
5. Ship model: after evaluation is locked, retrain the release checkpoint on ALL games (train+val+test) with the chosen recipe. Otherwise the deployed clone plays 2.Nc3, which the player no longer plays. Add a release check: clone's move-2 distribution as White vs the player's last 300 games.
6. Add a rolling evaluation (train through game N, test on N..N+750, several N) so one repertoire change does not dominate the headline number.
7. Optional, larger change: condition on think time or clock (the model cannot currently tell an instant move from a 10-second think, and accuracy differs by 54 points between them).
```

The scripts referred to in the original message are now in [scripts/](scripts/), not the temporary scratchpad.

---

## Round 3: unsticking the Colab run

```text
The Colab run keeps exceeding --timeout 600 and you have no results after two attempts. Stop retrying the same job.

1. Commit what you have now (backend removal, 3-way split, tests, pipeline changes) before anything else.
2. Encode the dataset once on Colab and cache the tensors to disk; do not re-tokenize 423k rows on every run.
3. Run the job detached on Colab (nohup, logging to a file, checkpoint after every epoch) and poll the log, instead of a blocking exec with a 10-minute timeout.
4. Split it into separate runs: baseline sweep, head-only arm, full-model arm. Write each arm's metrics to its own JSON as soon as it finishes.
5. Report wall-clock per epoch from the first run before launching the rest.
```

---

## Round 4: style fingerprint

Two parts. Part A is the original spec. Part B is the owner's update, which **supersedes Part A wherever they differ** (closeness baseline, which metrics are gated, rollout design, reporting).

### Part A: original spec

```text
STYLE FINGERPRINT: a second evaluation axis for the clone

Move-match accuracy only tells us the clone gets the opening right (gain is +14.6 on moves 1-5 and about +1 after move 10). To test whether it plays like the player in the middlegame and endgame, add a "style fingerprint": game-level statistics computed identically for (a) the player's real games, (b) the player's opponents in those same games, and (c) the clone's games. Opponents are the control group: same rating pool, same games. A clone whose numbers match the opponents' column is a generic player with the right openings.

REFERENCE VALUES (all 13,030 games; "player" vs "opponents")

Behaviour (does not depend on results):
- Bishop takes knight, per 100 games:        64.5 vs 54.1
- Knight takes bishop, per 100 games:        29.9 vs 26.4
- Castles kingside / queenside / never:      86.1 / 7.0 / 7.0 %  vs  64.2 / 16.7 / 19.1 %
- Median castling move:                      7 vs 10
- Share of all moves by piece (P N B R Q K): 24.2 18.3 15.0 16.0 12.9 13.7  vs  27.9 14.9 15.3 16.5 11.2 14.1
- Same, moves 11-40 only:                    21.3 15.1 14.7 21.2 17.1 10.7  vs  22.7 14.2 14.9 22.0 14.6 11.6
- Captures as % of moves:                    24.2 vs 23.0
- Checks as % of moves:                      7.3 vs 6.9
- Piece retreats as % of moves:              12.0 vs 10.4
- h-pawn pushes before move 20, per game:    0.18 vs 0.69  (confounded by the player's fianchetto; low weight)
- Queen moved by move 6:                     12.7% vs 14.7% of games

Outcomes (player's score; overall baseline is 50.7%):
- Bishop(s) vs their knight(s), material within 1:   51.5% (n=2,654)
- Knight(s) vs their bishop(s), material within 1:   48.6% (n=3,104)
- Has bishop pair, opponent does not:                52.0% (n=2,243)
- Opponent has bishop pair, player does not:         49.2% (n=2,698)
- Queens off by move 20:                             53.7% (n=2,780)
- Queens still on, game >= 30 moves:                 47.3% (n=2,605)
- Opposite-side castling:                            47.9% (n=2,341); same-side 50.2%
- Game ends by move 20 / moves 21-40 / after 60:     55.6% / 48.7% / 54.6%
- First to go +3 material: player in 55.2% of such games
- Conversion after going +3 first:                   player 75.4%, opponents against the player 79.0%
- Opposite-coloured bishop endings:                  55.2% (n=503)

DEFINITIONS (so the numbers reproduce)
- Material: P1 N3 B3 R5 Q9. "Material within 1" means abs(difference) <= 1.
- Imbalance and endgame states count only if held for >= 6 consecutive plies; +3 / -3 states for >= 4 plies. "First to go +3" uses whichever side reached the sustained state first.
- Bishop-vs-knight: player has more bishops and fewer knights than the opponent, with equal total minor-piece count. Use the exclusive version (game never also had the reverse state).
- "Queens off by move 20": both queens gone, state first sustained at ply <= 40.
- Retreat: a non-pawn, non-king move toward the mover's own back rank.
- Reference implementation: analysis/scripts/style.py and analysis/scripts/style_agg.py.

WHAT TO BUILD
1. pipeline/style_fingerprint.py: takes a PGN and a player name, emits the table above as JSON for both the player and the opponents. Run it on the real archive and check it reproduces these numbers.
2. Clone game generator: clone vs generic maia3-5m at the same Elo. [Superseded by Part B item 3.]
3. Closeness per metric. [Definition superseded by Part B item 2.]
4. Report this for every training arm next to the per-move-number accuracy table. Put both in the README.

HOW TO JUDGE IT
- Behaviour metrics are the test. Outcome metrics depend on the opponent and are secondary; report them but do not gate on them.
- Expectation for the current head-only checkpoint: castling side and timing close to 1 (decided in the opening), middlegame metrics near 0. If a deeper fine-tune moves those toward 1 while test accuracy on moves 11+ rises, that is real evidence of learned style.
- Release target: median closeness >= 0.5 on the gated behaviour metrics, with no key metric below 0.25. If no arm reaches it, say so in the README; do not tune sampling temperature to fake it.

CAVEATS TO CARRY INTO THE CODE AND README
- These are correlations shaped by the opening repertoire (1...g6 against everything; 2.Nc3 as White for 12k games, then 2.d4 in the newest ~750).
- Check whether the PGN WhiteElo/BlackElo headers are pre-game or post-game ratings before using Elo-expected scores. The figures above are raw scores for that reason.
- The simple "sacrifice" counter in style.py is too crude to use; drop it.
- Do not add any of these statistics as training targets or hand-coded move biases. They are an evaluation, and the clone should reach them by learning from the games.
```

### Part B: owner's update (supersedes Part A where they differ)

```text
UPDATES TO THE STYLE FINGERPRINT SPEC

1. Rescue scripts first:
   Copy style.py and style_agg.py from the temporary scratchpad into pipeline/style_fingerprint.py
   (dropping the crude sacrifice counter) and add unit tests on hand-checked games verifying exact
   reproduction of the 13,030-game reference table. Compute reference tables for BOTH all games
   and the last 3,000 games (use last 3,000 as the target wherever they diverge, especially White openings).

2. Fix closeness baseline & high-signal gating:
   - Report 4 columns per metric: player (last 3k), opponents (last 3k), generic_maia, clone.
   - Define closeness against generic_maia (NOT opponents):
       closeness = (clone - generic_maia) / (player - generic_maia)
   - Only compute closeness and the median release gate on high-signal traits where
     |player - generic_maia| >= 3 * bootstrap_SE:
       * Opening-coupled: castling kingside %, never-castled %, median castling move
       * Post-opening (primary style gate): B×N per 100 games, Queen share (moves 11-40),
         Piece retreat %, Pawn share (moves 11-40)
   - Report all remaining behavior metrics and outcome metrics as raw values + 95% bootstrap CIs
     without normalized closeness. Keep raw outcome scores (Chess.com PGN Elo headers are post-game).

3. Batched GPU rollout generator (pipeline/eval_rollouts.py):
   - Vectorize board stepping with batch size 128-256 on GPU so 2,000 games run in <1 min.
   - Run TWO modes per training arm (untimed policy at shipped Temperature/TopP, alternating colors,
     matched Elo):
       (a) Full games from startpos (2,000 games vs generic Maia3-5M, plus generic vs generic control).
       (b) Paired Move-11 rollouts (1,000 games starting from real test.jsonl ply-20 positions) to
           measure post-opening style cleanly without opening-repertoire confounding.
   - Run ONE additional 2,000-game 3+0 timed rollout (with ThinkTimeMLP + low-clock scaling active)
     on the final release checkpoint to verify realistic flagging rate and game-length distribution.

4. Add tactical-strength guardrail:
   - Log Clone vs Generic Maia3-5M match score % (+ 95% CI) for every arm. Flag any arm that drops
     below 46% against generic Maia at matched Elo as potential overfitting/forgetting even if
     style closeness rises.

5. Release reporting:
   - Place the per-move-number accuracy table (test.jsonl) and the high-signal Style Fingerprint table
     (startpos + Move-11 rollouts) side by side for each arm in README.md.
   - Keep the release target honest: report actual median closeness and per-metric CIs without tuning
     Temperature/TopP to artificially inflate style metrics.
```

### Notes on Part B

- **The scripts are no longer in a temporary scratchpad.** They are committed at `analysis/scripts/style.py` and `analysis/scripts/style_agg.py`. They read the username from `CHESS_PLAYER` and the repo root from `CHESS_REPO` (default: the repo they sit in).
- **The last-3,000-games reference table has not been computed yet.** Only the all-games table exists (REPORT.md section 4). The agent needs to produce it.
- **The "<1 min for 2,000 games" figure is a target, not a gate.** The network forward pass batches on the GPU, but legal-move generation and board updates in python-chess run on the CPU and will likely dominate. If it takes a few minutes, that is fine.
- **The Elo headers being post-game is an assumption.** Part B states it as fact; it was not verified here. It does not change the instruction to use raw scores.
- **The Move-11 rollouts need a rule for whose side the clone takes.** Suggested: the clone plays the side the player had in the source game, so the comparison with the player's real continuation is like for like.

---

## Round 5: owner decision, the clone plays 2.Nc3

```text
DECISION: the clone plays 2.Nc3 as White, not 2.d4.

The player switched from 2.Nc3 (about 93% of 12,000 games) to 2.d4 in the newest ~750 games. 2.d4 has scored 44.2% in 241 games against 51.0% for 2.Nc3 over the same period. The owner wants the clone to play the established repertoire.

This changes earlier instructions:

1. Training data. In games where the player is White and their second move is not 2.Nc3, drop the player's moves 1-10 from training. Keep moves 11 onward from those games. Apply this to every training run and to the release checkpoint. Implement it in 02_prepare_dataset.py behind a flag (for example --white-move2 Nc3) so other players forking the repo are unaffected by default.

2. Evaluation. White moves 1-10 in the test set are now mostly off-target (the test period is the 2.d4 era). For every arm report:
   - the per-move-number table with White moves 1-10 of non-2.Nc3 test games excluded (headline), and once with them included for reference;
   - White-opening accuracy on the test games where the player did play 2.Nc3 (about 104 games).

3. Round 2, item 4 (recency). Still test shorter half-lives, but judge them on moves 11+ and on Black openings, not on White moves 1-10.

4. Round 2, item 5 (release check). Replace "plays 2.d4 like the last 300 games" with: over 1,000 sampled games at shipped temperature and top-p, the clone plays 2.Nc3 after 1.e4 at least 85% of the time (player's history: about 93%). Still train the release checkpoint on all games, subject to item 1.

5. Round 4, Part B, item 1 (last-3,000 reference table). Exclude White games whose second move is not 2.Nc3 when computing the last-3,000 reference, so castling and piece-share targets reflect the repertoire the clone is meant to play. Black games are unaffected.

6. Do not enforce this with a play-time rule or opening book. It is done by choosing training data only.
```

### Housekeeping

- The analysis scripts in `analysis/scripts/` no longer contain a username or absolute paths. Set `CHESS_PLAYER` before running `style.py` or `timep.py`; set `CHESS_REPO` only if running them from outside the repo.
- Keep the same rule for anything ported into `pipeline/`: the username comes from a flag or `CHESS_PLAYER`, never a literal.

---

## Round 6: what is left, in order (3 Dec)

Written after checking the repo on 1 and 3 Dec. This is the working list from here; it folds in Rounds 1–5 and adds open-source preparation. Where it conflicts with an earlier round, this round wins.

```text
WHERE THINGS STAND (3 Dec)

Nothing has been committed since 30 Nov 00:19. Results so far, all on test.jsonl (750 newest games, 28,535 moves):
- Generic Maia-3 5M, +200 offset: 57.53% top-1. Best offset on val (+100): 57.71%. The offset barely matters; keep +200 unless a later arm says otherwise.
- Head-only arm (maia3_head_best.pt, epoch 3): 61.26% top-1, NLL 1.199. Val was 64.67%.
- The 3.4-point val/test gap is expected: the test games are the 2.d4 era, so White moves 1-10 there are off-target. Round 5 handles this; do not try to tune it away.
- The full-model arm has not run. Round 5 is not applied. No style fingerprint, rollouts, deploy or README work exists. The browser app still ships the 29 Nov model.
- pipeline/03_finetune_maia3.py has a large uncommitted rewrite (encode/baseline/head/full modes). The committed version is not what produced eval_head.json.

GROUND RULES
- Commit after each step below, with the eval JSON numbers in the message. Never commit data/, artifacts/, .pt, .onnx, .pgn, .jsonl, .parquet or .npz.
- No username, email or absolute path in any tracked file. Username comes from a flag or CHESS_PLAYER.
- Every Colab job must finish inside --timeout 600. If a step cannot, split it (per epoch, with resume from checkpoint) rather than raising the timeout and waiting.
- Do not push, add a git remote, create a GitHub Release, or deploy anything public. The owner decides that (see step 10).

STEP 1. Commit the 03_finetune_maia3.py rewrite now, as is, with a message stating that eval_baseline.json and eval_head.json came from it. Add data/encoded_cache/ to .gitignore if *.npz is not already covered (it is not).

STEP 2. Apply the 2.Nc3 rule (Round 5, item 1).
- 02_prepare_dataset.py gets --white-move2 (default: off). With --white-move2 Nc3, in games where the player is White and their 2nd move is not Nc3, drop the player's moves 1-10 from TRAIN and VAL; keep moves 11+. Leave test.jsonl untouched; the evaluation does the filtering (step 3).
- Write a small pytest for the filter (one Nc3 game kept whole, one d4 game losing exactly moves 1-10).
- Print and save to eda_summary.json how many games and moves the rule removes.
- Re-encode the cache.

STEP 3. One evaluation function used by every arm. For each arm write artifacts/eval_<arm>.json with:
a) Headline top-1 / top-3 / NLL on test, excluding White moves 1-10 of non-Nc3 games.
b) The same, all moves included (for reference and comparison with earlier numbers).
c) Per-move-number table (1-5, 6-10, 11-15, 16-20, 21-30, 31-40, 41+) for (a), with generic Maia alongside.
d) White moves 1-10 on the ~104 test games where the player did play 2.Nc3; Black moves 1-10 on all test games.
e) Bootstrap 95% CI over games for (a) and for the gain over generic.
Re-score generic Maia and the existing head arm with it first, so there is a baseline row under the new rule.

STEP 4. Capacity ladder, all trained under --white-move2 Nc3, each a separate commit and eval JSON:
- head only (retrain under the rule),
- last 2 blocks + head,
- last 4 blocks + head,
- full model with the split learning rates already in the script,
- LoRA only if the blocks arms show the backbone matters (gain after move 10 improves by more than its CI).
Pick the arm by headline NLL, then moves 11+ top-1. The thing to beat is the analysis finding that the personal gain after move 10 is only about +1 point; the ceiling estimate is 64-66% overall.

STEP 5. Recency and data size (Round 2, items 3-4).
- Half-lives of 365 (current), 180 and 90 days on the chosen arm, judged on moves 11+ and on Black openings only.
- Learning curve: chosen arm trained on the newest 2k, 4k, 8k and all games.
- Rolling check: retrain the chosen arm with test windows moved back by 750 and 1,500 games, and report whether the gain over generic holds in each window.

STEP 6. Release checkpoint.
- Chosen arm and settings, trained on train+val+test (all games), with --white-move2 Nc3.
- Release check: 1,000 sampled games from the start position at the shipped temperature and top-p. After 1.e4 the clone plays 2.Nc3 at least 85% of the time. As Black it answers 1.e4 and 1.d4 with 1...g6 at least 85% of the time (player: ~96%). Report both numbers.
- Strength guardrail: score against generic Maia at the same rating stays within 46-54% over at least 400 games (Round 4, Part B).

STEP 7. Rebuild everything downstream of the model on the release checkpoint.
- 04_train_think_time.py, 05_calibrate_profile.py, 06_export_onnx.py, then regenerate the 25 parity fixtures and rerun parity in Node, Chromium and WebKit.
- Phase 4 gates: recapture median and under-10s median missed their targets on the old model (1.66s and 1.15s). Report them on the new one; if they still miss, say by how much and whether the player's own medians justify loosening the target, rather than silently changing it.
- Copy the new files into frontend/public/models/ via fetch-models.mjs and confirm the app loads the new manifest.

STEP 8. Style evaluation (Round 4, Part B; Round 5, item 5).
- pipeline/style_fingerprint.py ported from analysis/scripts/style.py and style_agg.py, with unit tests. Drop the "sac" counter.
- Reference tables: all games, and last 3,000 games excluding non-Nc3 White games.
- pipeline/eval_rollouts.py: batched startpos rollouts and paired move-11 rollouts (clone takes the player's side from the source game), plus generic-vs-generic control.
- Closeness = (clone - generic) / (player - generic) on traits where |player - generic| >= 3 bootstrap SE, with intervals. One timed 3+0 rollout for flag rate and game length.
- Do not tune temperature or top-p to improve style numbers. Report them.

STEP 9. README and docs. Rewrite README.md from scratch to match the code that exists:
- What it is, the pure-browser architecture (no backend), the pipeline steps 01-07 and the commands that actually run them, the Colab workflow as it now works, the frontend dev/test commands.
- Results: the accuracy table and the style table side by side per arm (steps 3-4, 8).
- How someone else trains a clone of their own games: CHESS_PLAYER / --player, what --white-move2 does and that it is off by default.
- Remove every reference to backend/, export_blitz.py, analyze_games.py, finetune_maia3.py at the root and the notebook. Remove "keep this deployment private".
- No Chess.com logos or branding; plain "Chess.com" as a data source is fine. Change the App.tsx label "Bot Elo (Chess.com scale)" to "Bot rating (blitz)".

STEP 10. Open-source preparation. Do the mechanical parts; leave the decisions to the owner.
Do:
- THIRD_PARTY_NOTICES.md: Maia-3 (AGPL-3.0), python-chess (GPL-3.0), onnxruntime(-web) (MIT), ECharts (Apache-2.0; also add its licence header next to analytics/templates/vendor/echarts.min.js), react-chessboard, chess.js.
- Pin requirements.txt (exact versions) and pin maia3 to a commit hash instead of the moving git URL.
- A "Source" link in the app footer pointing to a configurable repo URL (AGPL requires source access for a hosted version). Leave the URL as an env/config value, empty by default.
- Minimal CI config (GitHub Actions file is fine, it does nothing until a remote exists): pytest, vitest, tsc, the Node parity test.
- A short CONTRIBUTING or "fork for yourself" section in the README.
Do not, without the owner's explicit go-ahead:
- add a remote, push, or rewrite git history (the owner may publish a fresh history; commit authors currently include a personal name and hostname);
- publish model weights or create a Release (weights are a model of one person's play and would also be AGPL);
- decide whether analysis/ is published (it is a detailed profile of the player);
- deploy to Cloudflare Pages.

REPORT BACK after each step: commit hash, the eval JSON path, and the headline numbers. After step 6, stop and wait for the owner before step 10's "do not" items.
```

### Notes for the owner

- **Steps 1–3 come first because nothing after them is comparable without them.** The head-only number (61.26%) is measured with White moves 1–10 of the 2.d4 era still in the test, so it understates the clone under the 2.Nc3 rule.
- **Step 4 is where real improvement could come from.** If no arm beats head-only by more than its interval after move 10, that is a finding, not a failure: the clone's personal signal is then mostly openings, as the analysis predicted.
- **Step 10's "do not" list is yours to decide:** a fresh public history, whether the weights go public, and whether `analysis/` is included.

### Round 6 addendum: three ideas from a similar project (3 Dec)

```text
CONTEXT
Another project ("Rakip") publishes Maia-3 5M clones of individual players on Hugging Face (e.g. imawss/rakip-eric-rosen-blitz, 7,440 blitz games). Its code is not public; what follows is inferred from its published settings, checkpoints and upload history. Three of its choices are worth adopting. Each slots into an existing Round 6 step.

A. FULL-MODEL TRAINING IN PER-EPOCH JOBS (goes with STEP 4)
Rakip trains the whole network (its saved optimizer state is ~3x the weight file) at about 6 minutes per epoch on 7,440 games, saving after every epoch. That fits inside --timeout 600.
- Run each epoch of the full-model and last-N-blocks arms as its own Colab job: load checkpoint + optimizer state, train one epoch, evaluate on val, save both, download.
- Add --resume <state.pt> to 03_finetune_maia3.py if it does not exist. Keep the best-val checkpoint separately from the latest state.
- This replaces any plan to raise the timeout.

B. FIT THE SAMPLING TEMPERATURE ON HELD-OUT DATA (goes with STEPS 6-7)
We ship a fixed temperature of 0.35. Rakip fits it per player (0.3 for the Rosen bot) and its similarity score rose from 68 to 71 in the run where it was switched on.
- After choosing the release arm, fit a single temperature T on val positions by minimising NLL of softmax(logits / T) (grid 0.2-1.5 is enough). Report the fitted T and val NLL at T and at 0.35.
- Then check top-p separately: report top-1 and NLL with the shipped top-p on and off.
- Ship the fitted T unless the step 6 release checks (2.Nc3 >= 85%, 1...g6 >= 85%, 46-54% vs generic) fail with it; if they do, report the numbers and keep 0.35.
- 05_calibrate_profile.py's low-clock temperature deltas then apply on top of the fitted T, not 0.35. Re-run it after this.
- This fits T to predict moves; it is not tuning temperature to improve style numbers (Round 4 rule still holds).

C. TEST AN 8-BIT BROWSER MODEL (goes with STEP 7)
Rakip ships int8 ONNX at 5.5 MB; ours is FP32 at 21 MB.
- In 06_export_onnx.py add an optional int8 export (onnxruntime dynamic weight-only quantization).
- Compare int8 against the FP32 ONNX on all test positions: top-1 move agreement, mean |delta prob| of the top move, and top-1 accuracy against the player's moves.
- Ship int8 only if top-1 agreement >= 99% and test accuracy drops by less than 0.2 points. Otherwise ship FP32 and report the numbers.
- If int8 ships: parity fixtures and tolerances must be regenerated for it, and parity must pass in Node, Chromium and WebKit. Keep FP32 exportable.

NOT ADOPTED
- Opening book: our own test showed it does not beat the model in book positions (84.3% vs 85.8%). Do not add one.
- Adding other time controls at half weight: not now. Revisit only if the step 5 learning curve is still rising at all games.
```

---

## Round 7: making Colab runs fast and loss-proof (3 Dec)

```text
THE PROBLEM
The GPU work is short; the waiting around it is not.
- Measured on the T4: head-only ~83 s per epoch, full model ~180 s per epoch (eval_full.json). A 3-epoch full run plus test evaluation is ~10-15 minutes of GPU time.
- The first full run finished and was then lost: the Colab session expired between agent turns, before maia3_full_best.pt was downloaded (404).
- Fixed 240-300 s sleep timers between checks, a new session per run, and re-uploading the 85 MB bundle each time add far more time than the training.
- Reference: the same full fine-tune on the owner's Mac (M5, MPS, FP32) measured ~2 s per batch of 512, ~28 min per epoch. Colab should be several times faster; if a Colab epoch takes longer than 10 minutes, something is wrong (see item 5).

1. RESULTS MUST NOT DEPEND ON THE AGENT BEING AWAKE
- Write a local watcher, pipeline/colab_watch.py, taking the session name, remote out-dir and local destination as flags, and commit it. Run it in the background on the Mac right after launching a job. Every 60 s it:
  a) runs a short colab exec that prints the last lines of the log, the .rc file if present, and ls of the output directory;
  b) downloads any new file in the output directory (per-epoch checkpoints, eval JSON, log) with colab download, skipping files already fetched (compare name + size);
  c) exits when the .rc file exists and everything is downloaded, printing the rc and the final metrics lines.
- The agent waits on the watcher, not on sleep timers. Check the watcher's local output, not Colab, between turns.
- Polling also keeps the session active, which should stop idle expiry.

2. SAVE EVERY EPOCH, RESUME FROM ANY EPOCH (addendum A, made concrete)
- 03_finetune_maia3.py writes, at the end of every epoch, into one output directory (e.g. /content/work/out/<arm>/):
  epoch<N>.pt (weights), state.pt (weights + optimizer + scaler + scheduler + epoch + best val), best.pt (best val so far), metrics.jsonl (one line per epoch: val nll/top1/top3, wall time, steps/sec).
- Add --resume <state.pt> and --out-dir. With --resume, training continues at the next epoch with the same schedule.
- Write eval_<arm>.json into the same directory as soon as the test evaluation finishes.
- If a session dies, start a new one, upload state.pt, and resume. Never retrain an epoch that was already saved and downloaded.

3. ONE SESSION, ONE UPLOAD, A QUEUE OF RUNS
- Create the session once. Before uploading, check whether /content/work and the extracted cache already exist (colab exec "ls /content/work/data/encoded_cache"); upload the bundle only if they do not.
- Install packages once per session; skip the install if import maia3 already works.
- Launch a single detached runner that executes a list of arms in order (e.g. a queue file: full, last4, last2), each into its own out-dir. The watcher downloads each arm's files as they appear.
- After the 2.Nc3 rule (Round 6 step 2) the cache changes: upload the new bundle once, then queue all step 4 arms against it.

4. NO FIXED SLEEPS
- Replace "wait 240 s / 300 s" with the watcher. If a single check is needed, poll every 30-60 s and act the moment the log shows the epoch or test line.
- Report expected finish time from the measured steps/sec in the log, not a guess.

5. CHECK THE GPU IS ACTUALLY BUSY
- In the first minute of every run, log steps/sec and run nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv once via colab exec.
- If GPU utilisation is below ~70%, the data loader is the bottleneck: the collate function unpacks bits with numpy on Colab's 2 CPU cores. Fixes, in order: set num_workers=2 and pin_memory=True with persistent_workers=True; then move np.unpackbits to the GPU (transfer packed uint8, unpack with bitwise ops in torch); only then consider pre-unpacking to a uint8 memmap.
- If utilisation is high, try --batch-size 1024 with AMP (already enabled) and report steps/sec and val NLL against 512. Keep 512 if NLL is worse.
- Do not add torch.compile or other changes unless the numbers above show a reason.

6. FALLBACK
- If Colab sessions keep dying after items 1-4, the owner's Mac can run the full arm overnight in ~1.5 h for 3 epochs (MPS, FP32, no autocast on MPS). Add a --device flag that accepts mps if it does not already. Use this only as a fallback; Colab is faster.

REPORT BACK: measured seconds per epoch for head and full, GPU utilisation, and total wall time from launch to eval JSON on disk. Target: a full 3-epoch arm on disk locally within 30 minutes of launch.
```

### Notes for the owner

- **The estimate held.** The full-model run that landed at 20:30 on 3 Dec took 178–183 s per epoch on the T4 (`artifacts/eval_full.json`), so 3 epochs are about 9 minutes of GPU time. It scored 61.96% top-1 on the test games (NLL 1.192) against 61.26% (NLL 1.199) for head-only, starting from the head-only checkpoint. Both are on data without the 2.Nc3 rule.
- **The watcher in item 1 is the main fix.** The run that was lost finished on Colab and expired only because nothing downloaded it while the agent was waiting.

---

## Round 8: step 4, the capacity ladder (4 Dec)

```text
WHERE STEP 4 STANDS (4 Dec 00:22)
- Steps 1-3 are done and committed. The arms (head, last2, last4, full), per-epoch resume and the watcher exist. 13 Python tests pass.
- No step-4 result is on disk. The 2.Nc3 cache was bundled at 21:38 on 3 Dec; nothing has come back in ~2.5 hours. The whole ladder is ~30 minutes of GPU time (see item 6), so something is stuck. Check the watcher output first and report what happened.
- Results so far, both trained WITHOUT the 2.Nc3 rule, scored with eval_suite.py:
    generic  headline 57.77%   moves 11+ 56.99%
    head     headline 62.24%   moves 11+ gain +0.94 [0.52, 1.36]
    full     headline 62.98%   moves 11+ gain +1.63 [1.13, 2.12]
  The full model's extra gain is mostly in moves 11-15 (+3.1 vs +1.5 over generic) and 31-40 (+1.8 vs +1.1). This is the first sign of personal signal beyond openings. Step 4 decides whether it holds under the 2.Nc3 rule and how much of the network needs training.

1. FIX THE INITIALISATION BEFORE RUNNING ANYTHING
03_finetune_maia3.py auto-initialises last2/last4/full from artifacts/maia3_head_best.pt. That checkpoint was trained before the 2.Nc3 rule, so every "under the rule" arm would start from a model that learned the 2.d4-era openings.
- Train head under the rule first and save it under its own name (e.g. artifacts/maia3_head_nc3_best.pt). Do not overwrite maia3_head_best.pt.
- Initialise last2, last4 and full from that new head checkpoint, passed explicitly with --init-checkpoint. Remove or disable the silent auto-init; an arm's starting point must always be visible in the command and in its eval JSON.
- Also run full once from base Maia (--no-head-init), same settings. This tells us whether the two-stage start (head first, then full) matters.

2. THE ARMS, ALL UNDER --white-move2 Nc3, SAME CACHE, SAME SEED
  a) head_nc3        head only (132k trainable params)
  b) last2_nc3       last 2 transformer blocks + final norm + head   (init: a)
  c) last4_nc3       last 4 blocks + final norm + head                (init: a)
  d) full_nc3        everything                                       (init: a)
  e) full_nc3_base   everything                                       (init: base Maia)
- 3 epochs each, the learning rates already in the script (head 3e-4; head 1e-4 and backbone 1.5e-5 when the backbone trains). Same batch size, same schedule.
- Record trainable parameter count, init checkpoint, seconds per epoch and best epoch in each eval JSON.

3. CHOOSE ON VALIDATION, NOT ON TEST (this corrects Round 6 step 4)
Round 6 said to pick the arm by the test headline. That leaks the test set into the choice. Instead:
- Pick the arm by val NLL on moves 11+ (val is the 750 games before the test period, almost all 2.Nc3 era). Tie-break: val NLL overall.
- Then report every arm on test with eval_suite.py, as already set up. The test numbers confirm the choice; they do not make it.

4. COMPARE ARMS DIRECTLY, NOT ONLY AGAINST GENERIC
eval_suite.py gives each arm's gain over generic with a bootstrap interval. Overlapping intervals between two arms do not show they are equal.
- Add a paired comparison: resample the same test games for two arms and report the difference in top-1 and NLL with a 95% interval. Report it for: each of b-e against a, and d against e.
- Do this for the headline and for moves 11+.

5. LoRA: SKIP UNLESS FULL OVERFITS
Round 6 kept LoRA conditional. LoRA restricts what the full model can change; it helps when full training overfits or is too heavy. Neither is the case so far: full-model val NLL improved every epoch (1.045, 1.038, 1.036) and an epoch takes 3 minutes.
- Run LoRA only if full_nc3's val NLL gets worse after epoch 1 or 2, or is worse than last4_nc3.
- If the chosen arm's best epoch is the last one, run it once more for 5 epochs and report whether val NLL keeps improving. Do not go beyond 5 without reporting first.

6. RUN IT AS ONE QUEUE (Round 7)
- One Colab session, the 2.Nc3 cache uploaded once, the watcher running locally from launch.
- Queue a, then b, c, d, e (b-d need a's checkpoint; e does not). Expected GPU time from measured speeds: head ~1.5 min/epoch, full ~3 min/epoch; the whole queue plus evaluations is ~30-40 minutes.
- If an arm has not produced its first epoch within 10 minutes of starting, stop and report the log tail and nvidia-smi output rather than waiting.

7. WRITE THE RESULTS DOWN IN THE REPO
artifacts/ is gitignored, so eval JSONs are not in history. Add results/step4.md (tracked) with one table:
  arm | init | trainable params | epochs (best) | s/epoch | val NLL | val NLL moves 11+ | test headline top-1 [CI] | test NLL | moves 11+ gain over generic [CI] | paired diff vs head_nc3 (moves 11+) [CI] | White 2.Nc3 moves 1-10 | Black moves 1-10
Include generic and the two pre-rule arms as reference rows, clearly labelled as not under the rule. State which arm was chosen and why, in one sentence. Commit it with the eval JSON numbers in the message.

DONE WHEN
- results/step4.md is committed with all five arms plus the reference rows.
- The chosen arm is named, chosen on validation, with its paired test difference against head_nc3.
- Then continue with Round 6 step 5 (recency and data size) on the chosen arm.
```

### Notes for the owner

- **Item 1 matters most.** Without it, the comparison under the 2.Nc3 rule would start every larger arm from a model that already learned the 2.d4 openings, which undermines the point of the rule.
- **Item 3 corrects my own Round 6 instruction.** Choosing the arm on the test games and then quoting the test score overstates how good the chosen arm is. With five arms the bias is small, but it is avoidable.
- **What to expect.** If the full model's edge after move 10 survives under the rule (it was +1.6 against +0.9 for head-only), the clone ships as a full fine-tune. If it shrinks to within the interval of head-only, the simpler model ships and the remaining personal signal is mostly in the openings.

---

## Round 9: accurate numbers and consistent docs (5 Dec)

Written after a full review of the repo at `e99567c`. Rounds 6–8 are done. This round fixes places where the docs disagree with each other, timing results measured on data the model trained on, and style and timing checks that claim more than they show. Where it conflicts with an earlier round, this round wins.

```text
WHERE THINGS STAND (5 Dec)
- Round 6 steps 1-10 and all of Round 8 are committed. 33 Python and 14 frontend unit tests pass.
- Chosen arm full_nc3_base: test headline 63.12% [62.42, 63.82], NLL 1.1037, moves 11+ gain +1.73pp [1.27, 2.20]. The step 4 numbers cross-check and are not in question.
- Release checks: 2.Nc3 and 1...g6 at 100%; T = 1.03 fitted on val; FP32 ships.
- The problems are in what came after: the timing evaluation, the timed rollouts, the style closeness gate and the timing Turing test. Several "PASS" labels are stronger than the evidence, and some numbers disagree between files.

GROUND RULES
- Commit after each step with headline numbers in the message. Results go in results/step9.md (tracked), one section per step.
- Every number in README.md must name the results/ file it comes from and match it exactly. If a step changes a number, update the README in the same commit.
- No push, remote change, release, weight upload or deploy without the owner's go-ahead in chat.
- Do not tune temperature or top-p for style numbers. Do not pick anything by its test score.

STEP 1. Make the docs agree (no new runs).
- step8.md gives head_nc3 test headline as 62.36%; step4.md and the README say 62.26%. Fix step8.md.
- The README "Val-fitted temperature" bullet attributes "2,000 startpos games, 47.48%" to step 6. Step 6 is 1,000 games at 48.10%; the 2,000-game 47.48% is step 8. Quote each with its source.
- step4.md takeaway 3 says the 5-epoch run "peaked at epoch 2" and also shows "overfitting after epoch 3". Say what the numbers show: best at epoch 2, worse at epochs 4-5.
- README: state that the reported results used --white-move2 Nc3 (the commands stay without it for forkers).
- README: label the maia3-uci example's --elo as Maia-scale (Chess.com rating + 200 offset), or change it to match the 1650 used elsewhere, and say which.
- README: document the rating-history chart added in e99567c: what elo_history in profile.json contains (monthly median rating and game count, months with >= 15 games), where it comes from (games.parquet via 06_export_onnx.py) and what the app shows.
- CI: the Node parity test is skipped whenever frontend/public/models/ is absent, which is always the case in CI. Make the skip print "parity skipped: no local model bundle", and say in the README that parity runs locally only. Do not commit model files to make it run.
- App.tsx: the redesign removed the rating, temperature, top-p, time-trouble, flagging and diagnostics controls. The app now offers colour, undo, resign and PGN copy/download, and shows ratings only as chips, unlabelled. Label the bot's chip "Bot rating (blitz)" (Round 6 step 9) and the opponent's chip to match. Do not restore the removed controls; README and PLAN section 5 describe the app as it now is.
- Search README.md and results/ for any other number that appears in two places and check they match. List what you fixed in results/step9.md.

STEP 2. Re-measure the timing model on held-out features.
04_train_think_time.py and 05_calibrate_profile.py extracted policy features (entropy, top-1 prob, gap, win prob) with the release checkpoint, which trained on val and test. So the step 7 "untouched test.jsonl" gates and the val early stopping use features from a model that has seen those positions, and the low-clock calibration was fitted on the model's own training moves (base NLL 0.93 there vs ~1.03 held out).
- Re-run 04 with --checkpoint artifacts/maia3_full_nc3_base_best.pt (never saw val/test). Report val/test NLL and MAE, and every Phase 4 gate, sampled and deterministic side by side.
- Re-run 05 with the same checkpoint on recent train moves and report the bucket deltas next to the step 7 ones.
- Ship decision: if the held-out deltas and gates are close to step 7 (within 0.05 temperature, 50 rating, 0.1 s), keep shipping the release-feature model and quote the held-out numbers as the reported ones. If they differ more, report both and stop for the owner.
- Gates: report the recapture gate with both numbers (step 7: sampled 1.37 s, deterministic 1.61 s, target < 1.5 s) and note the player's own median is 1.50 s. Do not call it a plain PASS.
- Update step7.md and the README to point at the held-out numbers.

STEP 3. Timed rollouts with a realistic opponent clock.
eval_rollouts.py uses the player's think-time model for both sides, so generic Maia moves at the player's pace with its own policy features. That explains much of the 24.05% opponent flag rate and the 54.97% timed score; the step 8 footnote gives a different reason.
- Train a pooled opponent think-time model on the opponents' moves in train games (same 26 features, generic Maia policy features, same MDN). Report its val/test NLL.
- Re-run the 2,000-game timed 3+0 rollout: clone with the player's model, generic with the opponent model. Report self-flag, opponent-flag, resignation rate, game length, premove rate and timed score next to the player's real test-period numbers.
- Count illegal sampled moves. eval_rollouts.py silently plays next(iter(legal_moves)) when the sampled move is illegal; replace that with a counter in the output JSON and raise if it exceeds 0.1% of moves.
- Correct the step 8 footnote and the README timed-3+0 bullet to match.

STEP 4. A Turing test that can fail.
The current fingerprinter separates the player from opponents. The clone scoring above the player (0.705 vs 0.682; lag-1 autocorr 0.452 vs 0.419) shows it looks more like the player than a random opponent does, and may exaggerate the rhythm. It does not show the two can't be told apart.
- Train a discriminator: player's real games vs the clone's timed games from step 3. Hold out player games by date and clone games by seed. Report test ROC-AUC with a bootstrap CI. 0.5 means indistinguishable; report whatever it is.
- Run the shuffled-order control on the player's real test games as well as the clone's.
- Report the clone's timing statistics (median, p75, p90, lag-1/lag-2 autocorrelation, premove rate) next to the player's, with intervals.
- Rewrite the README Turing-test bullet around the new discriminator result.

STEP 5. Two-sided style closeness.
The gate "median closeness >= 0.5" passes overshoot. Release startpos median is 1.449; piece retreats 1.80, BxN 1.48.
- Keep the closeness numbers. Add |closeness - 1| per trait and its median with bootstrap CIs. Mark closeness > 1.5 as overshoot rather than PASS.
- Test the step 8 explanation (100% 2.Nc3 / 1...g6 inflating opening-linked traits): recompute the player reference on last-3k games where the player played 2.Nc3 as White or 1...g6 as Black, then recompute closeness. Report whether the overshoot shrinks toward 1.
- The head vs full comparisons in step 8 are unpaired with overlapping CIs. Make them paired (same rollout seeds and move-11 positions, resampled together) or drop the "confirming" language.
- Update the README results table to show both closeness and distance from 1.

STEP 6. Report strength as measured.
- Release startpos score 47.48% [45.5, 49.4]: the interval excludes 50% and reaches below 46%. Paired move-11: 46.35% vs generic control 53.20%.
- State plainly in step8.md and the README that the clone is slightly weaker than generic Maia at matched rating, mostly after the opening. Replace "PASS" with the measured interval against the 46-54% band.
- Do not change temperature, top-p or the rating offset to move this number.

STEP 7. Resignation behaviour.
The bot resigns in 22.95% of timed games; the player resigns in ~50%. Untimed rollouts run 104 plies (player 72) with 3x the player's promotion rate.
- From train games only, describe the player's resignations: material deficit, ply, own and opponent clock, and (via full_nc3_base) win probability on the last 3 moves before resigning.
- Refit the rule parameters (deficit, win-prob threshold, consecutive moves, opponent-clock guard) to match the player's resignation rate and timing on train, check on val, then report on test-period games and in the step 3 timed rollout.
- This is a behaviour parameter fitted to the player's data, not temperature/top-p tuning. If no setting gets within 10 points of the player's rate without resigning positions the player went on to win, report that and keep the current rule.
- If the rule changes, re-export profile.json and confirm the app loads the new manifest.

STEP 8. Track every run in one place, with the same slices for every arm.
Today the record is spread over results/step4-8.md (prose and hand-made tables) and artifacts/ (gitignored, local only). The eval JSONs record learning rates, init and per-epoch val, but not the git commit, data snapshot, half-life, --white-move2, seed, weight decay, schedule or the command that ran. Some runs exist only as prose: the pre-rule head and full arms and the baseline rating sweep have no eval JSON on disk, and the legacy K=1 timing model and the T = 0.35 release check live only inside step 6-7 text. Arms that were skipped or rejected (LoRA, INT8, T = 0.35, K=1 timing) are not listed anywhere as decisions.
a) Run config. 03_finetune_maia3.py and eval_suite.py write into train_info / the eval JSON: git commit and dirty flag, full command line, sha256 of train/val/test jsonl (or of the encoded cache), --white-move2, half-life, max train games, seed, weight decay, LR schedule, epochs, init checkpoint. Add the same block to the think-time, calibration, rollout and fingerprint outputs.
b) Standard slices. eval_suite.py reports, for the arm and for generic Maia on the same rows, top-1 and NLL with game-clustered CIs for:
   - phase: opening (moves 1-10), middlegame, endgame. Define endgame by material (for example no queens, or both sides' non-pawn material <= 13) and write the definition into the JSON;
   - the player's think time: <=0.2 s, 0.2-1 s, 1-3 s, 3-8 s, >8 s (the Round 2 buckets);
   - own clock: the five low-clock buckets;
   - colour;
   - seen vs novel: positions the player reached >= 5 times in train games vs the rest. PLAN section 4D asks for the gain on novel positions and nothing measures it today.
   For a comparison arm, the paired difference per slice. Re-score every checkpoint on disk with it (scoring only; no retraining).
c) Registry. pipeline/runs_registry.py scans artifacts/eval_*.json and the other result JSONs and writes two tracked files: results/runs.json (one record per run: id, date, kind, config, key val and test numbers, status = chosen | kept | rejected | skipped, one-line reason) and results/RUNS.md, a leaderboard generated from it with val metrics first, test second, and the phase/think-time/novel slices as columns. Add by hand, with status and reason, the runs that have no JSON: pre-rule head and full, baseline sweep, LoRA (skipped, Round 8 item 5), INT8 (rejected), T = 0.35 (rejected), K=1 timing (replaced). Note: *.jsonl and *.csv are gitignored, so use .json and .md.
d) From here on, every run is registered when it finishes, including failed and abandoned ones, and results/stepN.md tables are produced from the registry rather than typed by hand.
e) A test that runs_registry.py is deterministic and that every README number appears in results/runs.json.

STEP 9. LoRA arm.
Round 8 item 5 said to run LoRA if full_nc3's val NLL got worse after epoch 1 or 2. It did: full_nc3's best epoch was 2 of 3, and the 5-epoch full_nc3_base run peaked at epoch 2. The skip was justified with full_nc3_base instead, so this was never tested.
- Add LoRA to 03_finetune_maia3.py (adapters on the attention and MLP projections of every block, head fully trainable). Use the same cache, seed, 3 epochs and --white-move2 Nc3 as full_nc3_base, init from base Maia. Try ranks 8 and 32; choose rank and epoch on val moves-11+ NLL.
- Report like every step 4 arm: eval_suite.py with the step 8 slices, paired against full_nc3_base and head_nc3, trainable params, s/epoch, WDL drift.
- Strength: the full model is slightly weaker than generic (47.48% [45.5, 49.4]; move-11 46.35%). Run the 2,000-game startpos and 1,000-game move-11 checks for the LoRA arm at T = 1.03, top-p 0.95, same seeds, paired against full_nc3_base.
- Decision rule, stated before running: switch to LoRA only if its val moves-11+ NLL is within 0.003 of full_nc3_base and its startpos strength interval sits inside 46-54%. Otherwise keep full_nc3_base and register LoRA as tried. If it switches, stop and report before retraining the release checkpoint.

REPORT BACK after each step: commit hash, eval JSON path, headline numbers, and anything that did not go to plan.

DONE WHEN
- Every README number names its results/ source and matches it.
- Timing gates and calibration are reported on held-out features; timed rollouts use an opponent clock model; the Turing test is player vs clone.
- Style closeness has a two-sided measure and the opening explanation is tested.
- Strength and resignation are reported as measured.
- results/runs.json and results/RUNS.md list every run tried, including skipped and rejected ones, with config and the standard slices.
- LoRA is tried and registered, chosen or not by the rule in step 9.
- Then stop. Deploy, release and publishing wait for the owner.
```

### Notes for the owner

- **Privacy is no longer a goal.** The owner's chess data is public, so the rating history in `profile.json` stays, and AGENTS.md now only requires that code take the username from `CHESS_PLAYER` or `--player`, so the pipeline stays usable for people forking it. Earlier rounds' privacy instructions are superseded.
- **What to expect.** Steps 2–4 will probably make the timing results look worse: a lower opponent flag rate and timed score, and a discriminator AUC above 0.5. Step 5 may show the clone exaggerating some opening-linked habits. These are honest numbers, not failures.
- **Step 7 is the one players will notice.** A bot that plays on in lost positions about twice as often as the player does is the most visible behaviour gap left.
