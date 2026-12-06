# Step 7: Downstream Rebuild, Causal MDN Think-Time, INT8 Gate, and Browser Parity

Rebuilt all downstream artifacts on the Step 6 release checkpoint (`artifacts/maia3_release_best.pt`) at the val-fitted sampling temperature **`T = 1.03`** (`top_p = 0.95`), upgraded the think-time model with 6 causal rhythm features (`20 -> 26`) and a 3-component Log-Normal Mixture Density Network (MDN), benchmarked dynamic INT8 quantization per Round 6 Addendum C, and verified 25-fixture parity across Node, Chromium WASM, and WebKit WASM.

---

## 1. Think-Time Model Rebuild & Causal MDN Ablation (`artifacts/think_time_report_heldout.json`, `artifacts/think_time_report.json`)

Upgraded `pipeline/features.py` & `frontend/src/engine/features.ts` from 20 to 26 causal features (adding `self_prev2/3/4_think_sec`, `self_think_ema5_sec`, `self_fast_streak`, `self_long_think_count`) and `ThinkTimeMLP` from unimodal Log-Normal (`K=1`) to a 3-component Log-Normal MDN (`K=3`, `version: 2`).

**Leak-free held-out reporting (Round 9 Step 2):** The initial Step 7 run extracted policy features with `maia3_5m_personal.pt` (the release checkpoint, which trained on `val` and `test`). Re-running extraction and training with `artifacts/maia3_full_nc3_base_best.pt` (never saw `val` or `test`) produces the **reported held-out numbers** below; release-feature numbers are kept alongside for reference (every timing gate agrees within `0.01s–0.04s`, so the shipped release-feature bundle stays intact).

| Model (Held-out `full_nc3_base` features — reported) | Val NLL | Val MAE (non-pm) | Test NLL | Test MAE (non-pm) | Test Overall MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Per-ply median baseline | 0.2115 | 1.86s | 0.2390 | 1.95s | — |
| Legacy 20-feat `K=1` Log-Normal (held-out) | 0.0413 | 1.67s | 0.0730 | 1.76s | 1.69s |
| **Upgraded 26-feat `K=3` MDN (held-out — reported)** | **-0.0029** | **1.67s** | **0.0404** | **1.75s** | **1.68s** |
| *Shipped release-feature `K=3` MDN (reference only)* | *-0.0069* | *1.66s* | *0.0370* | *1.75s* | *1.67s* |

### Phase 4 Timing Sanity Gates (Untouched `test.jsonl`, Held-out `full_nc3_base` Features)

Both runtime-faithful stochastic sampling (matching `frontend/src/engine/timing.ts`) and deterministic medians are reported side by side:

| Slice (`test.jsonl`) | N | Player actual median | Legacy `K=1` sampled / det | **Upgraded `K=3` sampled / det (held-out)** | Shipped release-feature sampled / det | Target & status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Recaptures** | 2,570 | 1.50s *(val: 1.30s)* | 1.63s / 1.76s | **1.39s / 1.62s** *(val: 1.30s / 1.52s)* | 1.37s / 1.61s | Target `<1.5s`; sampled clears `<1.5s`, det `1.62s` exceeds target (note player's own test median is `1.50s`) |
| **Complex middlegame** (`H > 1.8`, ply `20–60`) | 2,728 | 4.40s *(val: 4.30s)* | 4.30s / 4.52s | **4.56s / 4.48s** | 4.57s / 4.52s | Matches actual (`4.40s` held-out; `4.60s` release slice) |
| **Low clock `<10s`** | 1,027 | 0.80s | 0.96s / 1.06s | **0.84s / 0.97s** | 0.85s / 0.98s | Target `<1.0s` — clears on both sampled (`0.84s`) and det (`0.97s`) |
| **Sub-1s actual moves** | 6,699 | 0.50s | 0.84s / 0.90s | **0.77s / 0.86s** | 0.78s / 0.86s | Directional check |

---

## 2. Low-Clock Calibration on Fitted `T = 1.03` (`artifacts/player_profile.json`)

Calibrated additive `(elo_delta, temp_delta)` on 60,000 recent training moves above `base_temperature = 1.03` (`default_elo = 1650`, `elo_offset = 200`, `default_top_p = 0.95`):

| Clock bucket | N | Top-1 % | Premove % | Base NLL (`T=1.03`) | Calibrated NLL | `elo_delta` | `temp_delta` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `>60s` | 48,206 | 67.95% | 7.62% | 0.9329 | 0.9329 | 0 | +0.00 |
| `30-60s` | 6,433 | 64.00% | 0.90% | 1.0426 | 1.0426 | 0 | +0.00 |
| `15-30s` | 2,655 | 64.70% | 1.96% | 1.0217 | 1.0217 | 0 | +0.00 |
| `5-15s` | 1,782 | 64.93% | 7.63% | 1.0839 | 1.0838 | -100 | +0.00 |
| `<5s` | 924 | 59.63% | 25.97% | 1.3343 | 1.3014 | -200 | +0.10 |

Resignation threshold originally set to `min_material_deficit = 5`, `min_ply = 24`, `wdl_win_prob_threshold = 0.03`, `consecutive_moves = 3`, `min_opponent_clock_ms = 10000`, then refitted in **Round 9 Step 7** (`results/step9.md`) on train/val resignations to **`min_material_deficit = 3`, `min_ply = 20`, `wdl_win_prob_threshold = 0.08`, `consecutive_moves = 2`, `min_opponent_clock_ms = 15000`** (`0.00%` false resignations on won val/test games; re-exported as `profile.1a96bf62.json`, `6,632 B`, verified in Node, Chromium, and WebKit).

---

## 3. FP32 vs. Dynamic INT8 ONNX Gate (Round 6 Addendum C, `artifacts/onnx_quant_report.json`)

Tested `onnxruntime.quantization.quantize_dynamic(..., weight_type=QuantType.QUInt8)` against FP32 ONNX across all `28,484` positions in `data/encoded_cache/test_packed.npz` (`25,803` headline):

| Metric | FP32 ONNX *(shipped)* | Dynamic INT8 ONNX | Addendum C Gate |
| --- | ---: | ---: | --- |
| File size | **20.16 MiB** (21,140,531 B) | 6.47 MiB (6,780,310 B) | `< 25 MiB` (both pass) |
| Top-1 move agreement vs. FP32 (all / headline) | 100.00% | **97.915% / 97.884%** | `>= 99.0%` — **FAIL** |
| Mean `\|Δprob\|` of FP32 top move | 0.000000 | **0.011411** | — |
| Top-1 accuracy drop vs. FP32 (all / headline)* | 0.000 pp | -0.046 pp / -0.050 pp | `< 0.2 pp` — PASS |

*\*Evaluated on the release checkpoint (which trained on all games), so top-1 move agreement (`97.915%`) and mean `|Δprob|` (`0.0114`) are the primary quantization fidelity signals. Because top-1 agreement is below the `99.0%` gate, **FP32 ships** (`precision = "fp32"`), while `--test-int8` remains supported in `pipeline/06_export_onnx.py`.*

---

## 4. Exported Bundle & Real-Browser Parity (Node, Chromium, WebKit)

Exported content-hashed assets to `artifacts/onnx/` and synced to `frontend/public/models/` via `node frontend/scripts/fetch-models.mjs`:
- `maia3_personal.ec1d4865.onnx` (`20.16 MiB`, FP32, PyTorch vs. ORT worst top-5 diff `1.67e-06`)
- `think_time.0b458003.json` (`0.25 MiB`, `version: 2`, `num_components: 3`, 26 features)
- `moves.ca21429f.json` (`0.03 MiB`)
- `profile.8c9105f4.json` (`1,966 B`, sanitized, `default_temperature: 1.03`, `default_top_p: 0.95`)

Regenerated 25 parity fixtures covering all 15 required tags (`ply:0/1-7/8+`, `color:white/black`, `castling`, `en_passant`, `promotion`, `recapture`, `in_check`, all 5 clock buckets) with causal `self_think_history` and 3-component MDN reference outputs:

| Runtime | Tensor max diff (`<1e-6`) | 26-feature max diff (`<1e-5`) | MDN MLP max diff (`<1e-4`) | Top-5 prob max diff (`<1e-3`) | UI `1.e4` WASM reply |
| --- | ---: | ---: | ---: | ---: | --- |
| **Node (`vitest`)** | `0.00e+0` | `7.16e-6` | `7.19e-6` | `3.55e-6` | — (`11/11` unit + parity pass) |
| **Chromium WASM (`playwright`)** | `0.00e+0` | `7.16e-6` | `7.19e-6` | `3.55e-6` | **PASS** (`1.8s`, 0 page errors) |
| **WebKit WASM (`playwright`)** | `0.00e+0` | `7.16e-6` | `7.19e-6` | `3.55e-6` | **PASS** (`3.0s`, 0 page errors) |
