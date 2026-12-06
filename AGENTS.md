# Agent instructions

Standing rules for any coding agent working in this repo. They apply to every task. Step-by-step work is in [analysis/FEEDBACK.md](analysis/FEEDBACK.md); this file does not repeat it.

## What this project is

A personal blitz clone: Maia-3 5M fine-tuned on one player's 3+0 games, plus a think-time model, running entirely in the browser (ONNX Runtime Web, no backend). Pipeline in `pipeline/`, game analytics in `analytics/`, browser app in `frontend/`, plan and evaluation history in `analysis/`.

## Where to start

1. Read the newest round in `analysis/FEEDBACK.md` (the header says which rounds supersede which). Work its steps in order.
2. `analysis/PLAN.md` is the plan; `analysis/REPORT.md` holds the evidence behind the targets. Do not edit `analysis/`; the owner and reviewer maintain it.

## Hard rules

**Keep the pipeline generic and personal info out of git**
- The owner's Chess.com games are public, so the rating history ships in `profile.json` and the chess username may appear in docs if needed, while real name, personal email, and machine/host absolute paths (`/Users/...`, `/home/...`, `C:\Users\...`) stay out of tracked files and commit metadata.
- Code always takes the player's username from `CHESS_PLAYER` or a `--player` flag, never a hardcoded literal, so anyone can fork the repo and train their own clone. Repo paths in code are relative.

**Never commit**
- `data/`, `artifacts/`, or any `.pgn`, `.jsonl`, `.parquet`, `.npz`, `.pkl`, `.pt`, `.onnx` file, or `frontend/public/models/`. They are gitignored; do not force-add them.

**Never without the owner's explicit go-ahead in chat**
- Add a git remote, push, or rewrite git history.
- Publish model weights, create a GitHub Release, or upload to Hugging Face.
- Deploy anything (Cloudflare Pages or elsewhere).
- Relicense. The repo is AGPL-3.0, following Maia-3.

**Training data**
- Every training run uses `--white-move2 Nc3` in `02_prepare_dataset.py`: the clone plays 2.Nc3 as White. The flag stays off by default in code so other players are unaffected.
- `data/test.jsonl` (the newest 750 games) is never trained on, except for the release checkpoint, which trains on all games.
- Do not add an opening book or a play-time opening rule.

**Evaluation**
- Score every model with `pipeline/eval_suite.py` and write `artifacts/eval_<arm>.json`.
- Choose between models on the validation set; report them on the test set. Never pick a model, setting or epoch by its test score.
- Compare models with paired intervals on the same games, not by eyeballing overlapping intervals.
- Do not tune temperature or top-p to improve style numbers.
- Generic Maia uses the +200 rating offset from `pipeline/common.py` unless a round says otherwise.

**Accuracy and consistent docs**
- Every number in `README.md` names the `results/` file it comes from and matches it exactly. When a step changes a number, update the README in the same commit.
- Label a gate PASS only when the measured interval clears it. Otherwise report the number and the target.
- Register every run when it finishes, including failed, skipped and rejected ones, in `results/runs.json` via `pipeline/runs_registry.py` (once Round 9 step 8 exists), with its config, status and a one-line reason.

**Training hardware**
- The reported runs (Rounds 8 and later) trained on a local NVIDIA RTX 3080 under Windows: about 22 s per epoch head-only and about 73 s per epoch for the full model (`results/step4.md`). Prefer the local GPU.
- Colab is an optional fallback. If you use it, follow the Colab rules below.

**Colab (only if used)**
- Launch jobs detached and start `pipeline/colab_watch.py` locally right away, so results download without the agent being awake.
- Save a checkpoint and `metrics.jsonl` every epoch; resume from the last saved epoch rather than retraining.
- One session and one data upload for a queue of runs. No fixed sleep timers.
- If a run shows no first epoch within 10 minutes, stop and report the log tail and `nvidia-smi` output instead of waiting.
- Expected speed on a Colab T4: head-only about 1.5 minutes per epoch, full model about 3 minutes.

## Working style

- Commit after each finished step, with the headline numbers (test top-1, NLL, gain over generic) in the commit message.
- Keep results that matter in tracked files (for example `results/step4.md`), since `artifacts/` is not in git.
- Report back after each step: commit hash, eval JSON path, headline numbers, and anything that did not go to plan.
- If a feedback instruction looks wrong or conflicts with the code, say so and ask; do not silently work around it.

## Commands

Commands are given for Git Bash on Windows (the machine the reported runs used). On macOS or Linux, replace `.venv/Scripts/python` with `.venv/bin/python`.

```bash
PYTHONPATH=. .venv/Scripts/python -m pytest -q tests analytics/tests
```

```bash
npm test --prefix frontend
```

```bash
npm run test:e2e --prefix frontend
```

```bash
npm run build --prefix frontend
```

```bash
PYTHONPATH=. .venv/Scripts/python pipeline/eval_suite.py --arm <name> --checkpoint artifacts/<checkpoint>.pt
```

Run the Python and frontend unit tests before every commit that touches code.
