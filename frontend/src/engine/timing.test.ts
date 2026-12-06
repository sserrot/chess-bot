import { describe, expect, it } from "vitest";
import {
  buildThinkFeatures,
  computeRegimeFeatures,
  computeRhythmFeatures,
  FEATURE_NAMES,
} from "./features";
import { forwardThinkTimeMlp, sampleThinkTimeMs, stepThinkTimeGru } from "./timing";
import type { ThinkTimeModelJson } from "./types";

describe("26-feature rhythm builder & MDN ThinkTimeMLP", () => {
  it("computes causal rhythm features with streak and long-think caps", () => {
    expect(computeRhythmFeatures(undefined)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(computeRhythmFeatures([])).toEqual([0, 0, 0, 0, 0, 0]);

    const [p2, p3, p4, mean5, fastStreak, longCount] = computeRhythmFeatures([
      12.0, 15.0, 2.5, 0.8, 0.3, 0.5,
    ]);
    expect(p2).toBeCloseTo(0.3, 6);
    expect(p3).toBeCloseTo(0.8, 6);
    expect(p4).toBeCloseTo(2.5, 6);
    expect(mean5).toBeCloseTo((15.0 + 2.5 + 0.8 + 0.3 + 0.5) / 5.0, 6);
    expect(fastStreak).toBe(3);
    expect(longCount).toBe(2);

    const capped = computeRhythmFeatures([
      ...Array(14).fill(11.0),
      ...Array(13).fill(0.2),
    ]);
    expect(capped[4]).toBe(10);
    expect(capped[5]).toBe(10);
  });

  it("builds a 32-element feature vector matching FEATURE_NAMES (including v3 regime cues)", () => {
    const feat = buildThinkFeatures({
      policyEntropy: 1.2,
      top1Prob: 0.55,
      probGap: 0.25,
      wdlWinProb: 0.6,
      numLegalMoves: 32,
      ply: 18,
      inCheck: false,
      isCapture: true,
      isRecapture: true,
      givesCheck: false,
      isPromotion: false,
      totalMaterial: 64,
      selfClkSec: 140.0,
      oppoClkSec: 130.0,
      baseSec: 180.0,
      incSec: 0.0,
      selfPrevThinkSec: 0.6,
      oppoPrevThinkSec: 2.1,
      selfThinkHistory: [1.5, 11.0, 0.8, 0.6],
    });
    expect(feat).toHaveLength(32);
    expect(FEATURE_NAMES).toHaveLength(32);
    expect(feat[20]).toBeCloseTo(0.8, 6);
    expect(feat[21]).toBeCloseTo(11.0, 6);
    expect(feat[22]).toBeCloseTo(1.5, 6);
    expect(feat[24]).toBe(2);
    expect(feat[25]).toBe(1);
    expect(feat[26]).toBeCloseTo(Math.log(0.65), 6);
    expect(feat[27]).toBeCloseTo(Math.log(2.15), 6);
    expect(feat[28]).toBe(0);
    expect(feat[29]).toBe(0);
    expect(feat[30]).toBe(3); // 11.0s deep think was 3 moves ago
    expect(feat[31]).toBe(0);

    const [logSp, logOp, prevPm, prevDeep, msd, isM1] = computeRegimeFeatures([], 0.0, 0);
    expect([logSp, logOp, prevPm, prevDeep, msd, isM1]).toEqual([0, 0, 0, 0, 10, 1]);
  });

  it("forwards K=3 MDN model and samples bounded think times", () => {
    const k = 3;
    const outDim = 3 * k + 1;
    const dummyModel: ThinkTimeModelJson = {
      version: 2,
      num_components: k,
      feature_names: [...FEATURE_NAMES],
      mean: Array(26).fill(0),
      std: Array(26).fill(1),
      log_eps: 0.05,
      log_sigma_min: -2.5,
      log_sigma_max: 1.5,
      layers: [
        {
          type: "linear",
          weight: Array.from({ length: outDim }, () => Array(26).fill(0)),
          // mix_logits=[0, 2, -2], mus=[-0.5, 0.5, 1.5], log_sigmas=[-1.0, -0.5, 5.0 (clamped)], pm=-10
          bias: [0.0, 2.0, -2.0, -0.5, 0.5, 1.5, -1.0, -0.5, 5.0, -10.0],
        },
      ],
    };

    const out = forwardThinkTimeMlp(dummyModel, Array(26).fill(0));
    expect(out.mixLogits).toEqual([0.0, 2.0, -2.0]);
    expect(out.mus).toEqual([-0.5, 0.5, 1.5]);
    expect(out.logSigmas).toEqual([-1.0, -0.5, 1.5]);
    expect(out.premoveLogit).toBe(-10.0);

    let step = 0;
    const deterministicRng = () => {
      const vals = [0.99, 0.5, 0.5, 0.25];
      return vals[step++ % vals.length];
    };
    const res = sampleThinkTimeMs(dummyModel, {
      policyEntropy: 1.0,
      top1Prob: 0.5,
      probGap: 0.2,
      wdlWinProb: 0.5,
      numLegalMoves: 25,
      ply: 10,
      inCheck: false,
      isCapture: false,
      isRecapture: false,
      givesCheck: false,
      isPromotion: false,
      totalMaterial: 60,
      selfClkSec: 10.0,
      oppoClkSec: 10.0,
      baseSec: 180.0,
      incSec: 0.0,
      selfPrevThinkSec: 0.5,
      oppoPrevThinkSec: 0.5,
      selfThinkHistory: [0.5],
      botClockMs: 10000,
      inferenceMs: 25,
      allowBotFlagging: true,
      rng: deterministicRng,
    });
    expect(res.isPremove).toBe(false);
    expect(res.rawThinkMs).toBeGreaterThanOrEqual(100);
    expect(res.rawThinkMs).toBeLessThanOrEqual(3500);
    expect(res.thinkTimeMs).toBe(Math.max(0, Math.round(res.rawThinkMs - 25)));
  });

  it("steps a stateful ThinkTimeGRU cell and allows move-1 instant opening plays", () => {
    const H = 2;
    const k = 3;
    const outDim = 3 * k + 1;
    const gruModel: ThinkTimeModelJson = {
      version: 3,
      arch: "gru",
      hidden_dim: H,
      num_components: k,
      feature_names: [...FEATURE_NAMES],
      mean: Array(32).fill(0),
      std: Array(32).fill(1),
      log_eps: 0.05,
      log_sigma_min: -2.5,
      log_sigma_max: 1.5,
      sigma_clip: 2.5,
      allow_move1_premove: true,
      in_linear: {
        weight: Array.from({ length: H }, () => Array(32).fill(0)),
        bias: [1.0, -1.0],
      },
      in_norm: { weight: [1.0, 1.0], bias: [0.0, 0.0], eps: 1e-5 },
      gru: {
        weight_ih: Array.from({ length: 3 * H }, () => Array(H).fill(0)),
        bias_ih: [0, 0, 0, 0, 1.0, -1.0],
        weight_hh: Array.from({ length: 3 * H }, () => Array(H).fill(0)),
        bias_hh: [0, 0, 0, 0, 0, 0],
      },
      head_linear1: {
        weight: Array.from({ length: H }, () => Array(2 * H).fill(0)),
        bias: [0.5, -0.5],
      },
      head_norm1: { weight: [1.0, 1.0], bias: [0.0, 0.0], eps: 1e-5 },
      head_linear2: {
        weight: Array.from({ length: outDim }, () => Array(H).fill(0)),
        bias: [0, 1, -1, 0.0, 0.5, 1.0, -0.5, -0.5, -0.5, 10.0],
      },
    };

    const step1 = stepThinkTimeGru(gruModel, Array(32).fill(0), null);
    expect(step1.nextHidden).toBeDefined();
    expect(step1.nextHidden).toHaveLength(H);
    // z = sigmoid(0) = 0.5, n = tanh([1, -1]), h0 = [0, 0] -> h1 = 0.5 * tanh([1, -1])
    expect(step1.nextHidden![0]).toBeCloseTo(0.5 * Math.tanh(1.0), 6);
    expect(step1.nextHidden![1]).toBeCloseTo(0.5 * Math.tanh(-1.0), 6);
    expect(step1.premoveLogit).toBe(10.0);

    // Move 1 (ply=0) should allow instant opening play when allow_move1_premove=true
    const sampled = sampleThinkTimeMs(gruModel, {
      policyEntropy: 0.2,
      top1Prob: 0.98,
      probGap: 0.96,
      wdlWinProb: 0.52,
      numLegalMoves: 20,
      ply: 0,
      inCheck: false,
      isCapture: false,
      isRecapture: false,
      givesCheck: false,
      isPromotion: false,
      totalMaterial: 78,
      selfClkSec: 180,
      oppoClkSec: 180,
      baseSec: 180,
      incSec: 0,
      selfPrevThinkSec: 0,
      oppoPrevThinkSec: 0,
      selfThinkHistory: [],
      botClockMs: 180000,
      inferenceMs: 10,
      allowBotFlagging: true,
      prevHidden: null,
      rng: () => 0.1,
    });
    expect(sampled.isPremove).toBe(true);
    expect(sampled.rawThinkMs).toBeGreaterThanOrEqual(100);
    expect(sampled.rawThinkMs).toBeLessThanOrEqual(150);
    expect(sampled.nextHidden).toHaveLength(H);
  });
});
