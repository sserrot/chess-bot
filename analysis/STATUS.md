# Where the project stands

Snapshot taken 2026-12-05 by reading `master` at `e99567c`. `master` was republished as a single fresh commit holding all work through Round 8 plus the rating-history chart, so commit hashes quoted in earlier rounds and in older notes refer to the previous history and no longer exist on `master`. `origin/master` on GitHub still points at the old history (Round 8 prep); the fresh `master` has not been pushed.

The current list of work is [FEEDBACK.md Round 9](FEEDBACK.md#round-9-accurate-numbers-and-consistent-docs-5-dec). Related files: [PLAN.md](PLAN.md) (the plan), [REPORT.md](REPORT.md) (analysis and evidence), [FEEDBACK.md](FEEDBACK.md) (everything sent to the agent). Measured results are in `results/step4.md` to `results/step8.md`; those files, not this one, are the source for every number.

## Where things live

| What | Where |
|---|---|
| The product (pipeline, analytics, frontend) | Main checkout, branch `master` |
| Plan, analysis, feedback and status | `analysis/` on `master` |
| Step results (tracked) | `results/step4.md` to `results/step8.md` |
| Games, datasets, model weights, eval JSONs | Main checkout `data/` and `artifacts/`, gitignored, local only |
| Model bundle the app loads | `frontend/public/models/`, gitignored, filled by `fetch-models.mjs` |

## Done

**Model (Rounds 6 and 8)**

- 13,047 games exported; chronological split 11,518 / 750 / 750 with `--white-move2 Nc3` on train and val.
- One evaluator for every arm (`pipeline/eval_suite.py`): headline excluding off-repertoire White moves 1–10, all-moves reference, per-move-number table, bootstrap CIs, paired comparisons.
- Capacity ladder (`results/step4.md`): head, last 2, last 4 and full, plus full from base Maia. `full_nc3_base` chosen on validation moves-11+ NLL. Test headline 63.12% [62.42, 63.82] against 57.78% generic; moves 11+ gain +1.73pp [1.27, 2.20]; paired over `head_nc3` +0.76pp [0.41, 1.15] on moves 11+.
- Recency, learning curve and rolling windows (`results/step5.md`): 365-day half-life kept; gains saturate near 8k games; the gain over generic holds in all three test windows.
- Release checkpoint on all games, temperature fitted on val at T = 1.03 with top-p 0.95 (`results/step6.md`). 2.Nc3 after 1.e4 and 1...g6 against 1.e4/1.d4 both 100%; 48.10% [45.30, 50.90] against generic over 1,000 games.

**Downstream (Round 6 steps 7–8)**

- Think-time model upgraded to 26 causal features and a 3-component log-normal mixture; low-clock calibration on T = 1.03; INT8 tested and rejected (97.9% top-1 agreement, gate 99%), FP32 ships (`results/step7.md`).
- Parity passes in Node, Chromium and WebKit on the new bundle.
- Style fingerprint, batched rollouts, timed 3+0 rollout and a timing fingerprinter (`results/step8.md`).

**Repo (Round 6 steps 9–10)**

- README rewritten for the pure-browser architecture, with results tables and a fork-for-yourself section.
- `THIRD_PARTY_NOTICES.md`, pinned `requirements.txt` (Maia-3 pinned to a commit), AGPL "Source" link in the footer, GitHub Actions CI.
- Frontend redesign and a monthly rating-history chart fed by `elo_history` in `profile.json`.

**Tests:** 33 Python and 14 frontend unit tests pass (5 Dec).

## Known problems (Round 9 addresses these)

- Some numbers disagree between README and `results/` (`head_nc3` 62.26% vs 62.36%; the 47.48% / 48.10% strength results attributed to the wrong step).
- The step 7 timing gates and the low-clock calibration used features from the release checkpoint, which trained on val and test.
- In timed rollouts generic Maia uses the player's think-time model, which inflates the opponent flag rate (24.05%) and the timed score (54.97%).
- The timing Turing test separates the player from opponents, not the player from the clone.
- The style closeness gate is one-sided; the release model overshoots (median 1.449 from the start position).
- The strength interval [45.5, 49.4] (2,000 games) reaches below the 46% floor and is reported as a pass.
- The bot resigns in 23% of timed games against the player's ~50%.
- The browser parity test always skips in CI because the model files are not in git.
- Runs are recorded only in prose across `results/step4.md` to `step8.md` and in gitignored eval JSONs. Those JSONs omit git commit, data snapshot, half-life, seed and command line. The pre-rule arms and the baseline sweep have no eval JSON on disk, and skipped or rejected options (LoRA, INT8, T = 0.35, K=1 timing) are not listed as decisions.
- Middlegame accuracy is only visible through the per-move-number table, which is shown for two arms. Nothing slices accuracy by material-based phase, think time, clock or seen-vs-novel positions, although PLAN section 4D asks for the novel-position gain.
- LoRA was never tried. Round 8's trigger (full_nc3's best epoch was 2 of 3) fired, but the skip cited full_nc3_base instead.

## Left to do after Round 9

- Phase 7: model files to a GitHub Release, `MODEL_RELEASE_BASE_URL`, Cloudflare Pages deploy, mobile and in-app-browser testing.
- Push the fresh `master` (owner's decision).

## Decisions made by the owner

- **The clone plays 2.Nc3 as White**, the 12,000-game repertoire, not the recent 2.d4 (FEEDBACK.md Round 5).
- **Privacy is not a goal for this repo.** The owner's chess data is public. The rating history ships in `profile.json`; the username rules in AGENTS.md are kept only so the pipeline stays generic for people forking it.
- **Accuracy and consistent docs come first.** Every reported number must match its `results/` source.
- **The scoreboard is cut.**

## Not verified

- The app has not been played end to end in a browser by the reviewer.
- The analytics dashboard was not opened.
- The Playwright browser tests were not re-run in the 5 Dec review.
- Whether PGN rating headers are pre-game or post-game.
