import type {
  ClockBucket,
  ResignationConfig,
  ThinkTimeMlpOutput,
  ThinkTimeModelJson,
} from "./types";
import { buildThinkFeatures, type BuildThinkFeaturesParams } from "./features";

export function scaleForTimeTrouble(
  rawSelfElo: number,
  temperature: number,
  botClockMs: number,
  clockBuckets: ClockBucket[] = [],
  enabled: boolean = true
): { effectiveSelfElo: number; effectiveTemp: number } {
  if (!enabled) {
    return { effectiveSelfElo: rawSelfElo, effectiveTemp: temperature };
  }
  const clkSec = botClockMs / 1000.0;
  for (const bucket of clockBuckets) {
    if (bucket.min_clk_sec < clkSec && clkSec <= bucket.max_clk_sec) {
      const effElo = Math.max(400, Math.min(2800, Math.trunc(rawSelfElo + Math.trunc(bucket.elo_delta ?? 0))));
      const effTemp = Math.max(0.0, Math.min(2.0, temperature + (bucket.temp_delta ?? 0)));
      return { effectiveSelfElo: effElo, effectiveTemp: effTemp };
    }
  }
  return { effectiveSelfElo: rawSelfElo, effectiveTemp: temperature };
}

function applyLinear(vec: Float64Array, weight: number[][], bias: number[]): Float64Array {
  const out = new Float64Array(bias.length);
  for (let r = 0; r < weight.length; r++) {
    const wRow = weight[r];
    let sum = bias[r];
    for (let c = 0; c < wRow.length; c++) {
      sum += wRow[c] * vec[c];
    }
    out[r] = sum;
  }
  return out;
}

function applyLayerNorm(
  vec: Float64Array,
  weight: number[],
  bias: number[],
  eps: number
): Float64Array {
  const n = vec.length;
  let mean = 0;
  for (let i = 0; i < n; i++) mean += vec[i];
  mean /= n;

  let variance = 0;
  for (let i = 0; i < n; i++) {
    const d = vec[i] - mean;
    variance += d * d;
  }
  variance /= n;

  const invStd = 1.0 / Math.sqrt(variance + eps);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = (vec[i] - mean) * invStd * weight[i] + bias[i];
  }
  return out;
}

function applySilu(vec: Float64Array): Float64Array {
  const out = new Float64Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    const x = vec[i];
    out[i] = x / (1.0 + Math.exp(-x));
  }
  return out;
}

function decodeMdnHead(
  vec: Float64Array,
  model: ThinkTimeModelJson,
  nextHidden?: Float64Array
): ThinkTimeMlpOutput {
  const k = model.num_components ?? 1;
  if (k === 1) {
    return {
      mixLogits: [0.0],
      mus: [vec[0]],
      logSigmas: [Math.max(model.log_sigma_min, Math.min(model.log_sigma_max, vec[1]))],
      premoveLogit: vec[2],
      nextHidden,
    };
  }

  const mixLogits: number[] = [];
  const mus: number[] = [];
  const logSigmas: number[] = [];
  for (let i = 0; i < k; i++) mixLogits.push(vec[i]);
  for (let i = 0; i < k; i++) mus.push(vec[k + i]);
  for (let i = 0; i < k; i++) {
    logSigmas.push(
      Math.max(model.log_sigma_min, Math.min(model.log_sigma_max, vec[2 * k + i]))
    );
  }
  const premoveLogit = vec[3 * k];
  return { mixLogits, mus, logSigmas, premoveLogit, nextHidden };
}

export function stepThinkTimeGru(
  model: ThinkTimeModelJson,
  features: number[],
  prevHidden?: Float64Array | number[] | null
): ThinkTimeMlpOutput {
  if (
    !model.in_linear ||
    !model.in_norm ||
    !model.gru ||
    !model.head_linear1 ||
    !model.head_norm1 ||
    !model.head_linear2
  ) {
    throw new Error("ThinkTimeGRU weights missing from model JSON");
  }
  if (features.length !== model.mean.length) {
    throw new Error(`Expected ${model.mean.length} features, got ${features.length}`);
  }

  const x = new Float64Array(features.length);
  for (let i = 0; i < features.length; i++) {
    x[i] = (features[i] - model.mean[i]) / model.std[i];
  }

  const u = applySilu(
    applyLayerNorm(
      applyLinear(x, model.in_linear.weight, model.in_linear.bias),
      model.in_norm.weight,
      model.in_norm.bias,
      model.in_norm.eps
    )
  );

  const H = model.hidden_dim ?? u.length;
  const hPrev = new Float64Array(H);
  if (prevHidden) {
    for (let i = 0; i < H && i < prevHidden.length; i++) {
      hPrev[i] = prevHidden[i];
    }
  }

  // Exact PyTorch nn.GRU cell equations: gates order [r, z, n]
  const gi = applyLinear(u, model.gru.weight_ih, model.gru.bias_ih);
  const gh = applyLinear(hPrev, model.gru.weight_hh, model.gru.bias_hh);
  const hNext = new Float64Array(H);
  for (let i = 0; i < H; i++) {
    const r = 1.0 / (1.0 + Math.exp(-(gi[i] + gh[i])));
    const z = 1.0 / (1.0 + Math.exp(-(gi[H + i] + gh[H + i])));
    const n = Math.tanh(gi[2 * H + i] + r * gh[2 * H + i]);
    hNext[i] = (1.0 - z) * n + z * hPrev[i];
  }

  const cat = new Float64Array(2 * H);
  cat.set(u, 0);
  cat.set(hNext, H);

  const h1 = applySilu(
    applyLayerNorm(
      applyLinear(cat, model.head_linear1.weight, model.head_linear1.bias),
      model.head_norm1.weight,
      model.head_norm1.bias,
      model.head_norm1.eps
    )
  );
  const out = applyLinear(h1, model.head_linear2.weight, model.head_linear2.bias);
  return decodeMdnHead(out, model, hNext);
}

export function forwardThinkTimeMlp(
  model: ThinkTimeModelJson,
  features: number[],
  prevHidden?: Float64Array | number[] | null
): ThinkTimeMlpOutput {
  if (model.arch === "gru") {
    return stepThinkTimeGru(model, features, prevHidden);
  }
  if (features.length !== model.mean.length) {
    throw new Error(`Expected ${model.mean.length} features, got ${features.length}`);
  }

  let vec: Float64Array = new Float64Array(features.length);
  for (let i = 0; i < features.length; i++) {
    vec[i] = (features[i] - model.mean[i]) / model.std[i];
  }

  for (const layer of model.layers ?? []) {
    if (layer.type === "linear") {
      vec = applyLinear(vec, layer.weight, layer.bias);
    } else if (layer.type === "layernorm") {
      vec = applyLayerNorm(vec, layer.weight, layer.bias, layer.eps);
    } else if (layer.type === "silu") {
      vec = applySilu(vec);
    }
  }

  return decodeMdnHead(vec, model);
}

function sampleStandardNormal(rng: () => number): number {
  let u1 = rng();
  while (u1 <= 1e-12) u1 = rng();
  const u2 = rng();
  return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
}

export interface SampleThinkTimeParams extends BuildThinkFeaturesParams {
  botClockMs: number;
  inferenceMs: number;
  allowBotFlagging?: boolean;
  prevHidden?: Float64Array | number[] | null;
  rng?: () => number;
}

export function sampleThinkTimeMs(
  model: ThinkTimeModelJson | null,
  p: SampleThinkTimeParams
): { thinkTimeMs: number; isPremove: boolean; rawThinkMs: number; nextHidden?: Float64Array } {
  const rng = p.rng ?? Math.random;
  let rawMs: number;
  let isPremove = false;
  let nextHidden: Float64Array | undefined;

  if (model) {
    const fullFeatures = buildThinkFeatures(p);
    const features =
      fullFeatures.length > model.mean.length
        ? fullFeatures.slice(0, model.mean.length)
        : fullFeatures;
    const { mixLogits, mus, logSigmas, premoveLogit, nextHidden: nh } = forwardThinkTimeMlp(
      model,
      features,
      p.prevHidden
    );
    nextHidden = nh;
    const pmProb = 1.0 / (1.0 + Math.exp(-premoveLogit));
    const allowMove1 = model.allow_move1_premove ?? model.arch === "gru";
    const canPremove = allowMove1 || p.ply >= 2;

    if (canPremove && rng() < pmProb) {
      rawMs = 80 + Math.floor(rng() * 71); // [80, 150]
      isPremove = true;
    } else {
      let compIdx = 0;
      if (mixLogits.length > 1) {
        let maxL = mixLogits[0];
        for (let i = 1; i < mixLogits.length; i++) {
          if (mixLogits[i] > maxL) maxL = mixLogits[i];
        }
        const exps = new Array<number>(mixLogits.length);
        let sumExp = 0;
        for (let i = 0; i < mixLogits.length; i++) {
          exps[i] = Math.exp(mixLogits[i] - maxL);
          sumExp += exps[i];
        }
        const u = rng() * sumExp;
        let acc = 0;
        compIdx = mixLogits.length - 1;
        for (let i = 0; i < mixLogits.length; i++) {
          acc += exps[i];
          if (u <= acc) {
            compIdx = i;
            break;
          }
        }
      }
      const mu = mus[compIdx];
      const sigma = Math.exp(logSigmas[compIdx]);
      const sigmaClip = model.sigma_clip ?? (model.arch === "gru" ? 2.5 : 2.0);
      let z = mu + sigma * sampleStandardNormal(rng);
      z = Math.max(mu - sigmaClip * sigma, Math.min(mu + sigmaClip * sigma, z));
      const thinkSec = Math.max(0.1, Math.exp(z) - model.log_eps);
      rawMs = Math.round(thinkSec * 1000.0);
    }
  } else {
    let base: number;
    if (p.ply < 4) {
      base = 350 + rng() * 600;
    } else if (p.isRecapture) {
      base = 250 + rng() * 650;
    } else {
      base = 400.0 + 1400.0 * p.policyEntropy * (0.6 + rng() * 0.8);
    }
    if (p.botClockMs < 15000) {
      base *= Math.max(0.15, p.botClockMs / 15000.0);
    }
    rawMs = Math.round(base);
  }

  const maxCapMs = Math.max(150, Math.floor(0.35 * Math.max(0, p.botClockMs)));
  const clampedMs =
    p.allowBotFlagging && p.botClockMs < 2500
      ? Math.max(100, rawMs)
      : Math.max(100, Math.min(maxCapMs, rawMs));

  const adjustedMs = Math.max(0, Math.round(clampedMs - Math.max(0.0, p.inferenceMs)));
  return { thinkTimeMs: adjustedMs, isPremove, rawThinkMs: clampedMs, nextHidden };
}

export const DEFAULT_RESIGNATION_CONFIG: ResignationConfig = {
  min_material_deficit: 3,
  min_ply: 20,
  wdl_win_prob_threshold: 0.08,
  consecutive_moves: 2,
  min_opponent_clock_ms: 15000,
};

export function evaluateResignation(params: {
  allowBotResign: boolean;
  ply: number;
  botMaterialDeficit: number;
  wdlWinProb: number;
  playerClockMs: number;
  prevStreak: number;
  config?: ResignationConfig;
}): { shouldResign: boolean; nextStreak: number } {
  const cfg = params.config ?? DEFAULT_RESIGNATION_CONFIG;
  if (!params.allowBotResign) {
    return { shouldResign: false, nextStreak: 0 };
  }
  const isLostPos =
    params.ply > cfg.min_ply &&
    params.playerClockMs >= cfg.min_opponent_clock_ms &&
    params.botMaterialDeficit >= cfg.min_material_deficit &&
    params.wdlWinProb < cfg.wdl_win_prob_threshold;

  const nextStreak = isLostPos ? params.prevStreak + 1 : 0;
  return {
    shouldResign: nextStreak >= cfg.consecutive_moves,
    nextStreak,
  };
}
