import type { LegalMoveEntry } from "./encoder";

export interface PolicySignals {
  entropy: number;
  top1Prob: number;
  probGap: number;
  wdlWinProb: number;
  legalProbs: { uci: string; maiaIdx: number; prob: number }[];
}

export function policySignalsFromMaskedLogits(
  logitsMove: Float32Array,
  logitsValue: Float32Array,
  legalMoves: LegalMoveEntry[]
): PolicySignals {
  if (legalMoves.length === 0) {
    return {
      entropy: 0,
      top1Prob: 0,
      probGap: 0,
      wdlWinProb: 0.5,
      legalProbs: [],
    };
  }

  let maxLogit = -Infinity;
  for (const m of legalMoves) {
    const v = logitsMove[m.maiaIdx];
    if (v > maxLogit) maxLogit = v;
  }

  const exps = new Float64Array(legalMoves.length);
  let sumExp = 0;
  for (let i = 0; i < legalMoves.length; i++) {
    const e = Math.exp(logitsMove[legalMoves[i].maiaIdx] - maxLogit);
    exps[i] = e;
    sumExp += e;
  }

  let top1 = 0;
  let top2 = 0;
  let entropy = 0;
  const legalProbs = new Array<{ uci: string; maiaIdx: number; prob: number }>(legalMoves.length);

  for (let i = 0; i < legalMoves.length; i++) {
    const p = exps[i] / sumExp;
    legalProbs[i] = {
      uci: legalMoves[i].uci,
      maiaIdx: legalMoves[i].maiaIdx,
      prob: p,
    };
    if (p > top1) {
      top2 = top1;
      top1 = p;
    } else if (p > top2) {
      top2 = p;
    }
    if (p > 1e-12) {
      entropy -= p * Math.log(p);
    }
  }

  const gap = Math.max(0, top1 - top2);
  if (!Number.isFinite(entropy)) entropy = 0;

  // WDL value logits order in maia3: [loss, draw, win]
  const vMax = Math.max(logitsValue[0], logitsValue[1], logitsValue[2]);
  const v0 = Math.exp(logitsValue[0] - vMax);
  const v1 = Math.exp(logitsValue[1] - vMax);
  const v2 = Math.exp(logitsValue[2] - vMax);
  const wdlWinProb = v2 / (v0 + v1 + v2);

  return {
    entropy,
    top1Prob: top1,
    probGap: gap,
    wdlWinProb,
    legalProbs,
  };
}

/**
 * Port of maia3.uci.sample_from_logits(masked_logits, temperature, top_p).
 */
export function sampleFromMaskedLogits(
  logitsMove: Float32Array,
  legalMoves: LegalMoveEntry[],
  temperature: number,
  topP: number,
  rng: () => number = Math.random
): string {
  if (legalMoves.length === 0) {
    throw new Error("No legal moves available to sample");
  }

  if (temperature <= 0) {
    let bestUci = legalMoves[0].uci;
    let bestLogit = -Infinity;
    for (const m of legalMoves) {
      const v = logitsMove[m.maiaIdx];
      if (v > bestLogit) {
        bestLogit = v;
        bestUci = m.uci;
      }
    }
    return bestUci;
  }

  let maxScaled = -Infinity;
  const scaled = new Float64Array(legalMoves.length);
  for (let i = 0; i < legalMoves.length; i++) {
    const s = logitsMove[legalMoves[i].maiaIdx] / temperature;
    scaled[i] = s;
    if (s > maxScaled) maxScaled = s;
  }

  const probs = new Array<{ uci: string; prob: number }>(legalMoves.length);
  let sumExp = 0;
  const exps = new Float64Array(legalMoves.length);
  for (let i = 0; i < legalMoves.length; i++) {
    const e = Math.exp(scaled[i] - maxScaled);
    exps[i] = e;
    sumExp += e;
  }
  for (let i = 0; i < legalMoves.length; i++) {
    probs[i] = { uci: legalMoves[i].uci, prob: exps[i] / sumExp };
  }

  let candidates = probs;
  if (topP < 1.0) {
    const sorted = [...probs].sort((a, b) => b.prob - a.prob);
    const kept: { uci: string; prob: number }[] = [];
    let cum = 0;
    for (let i = 0; i < sorted.length; i++) {
      cum += sorted[i].prob;
      if (i === 0 || cum <= topP) {
        kept.push(sorted[i]);
      } else {
        break;
      }
    }
    const keptSum = kept.reduce((acc, item) => acc + item.prob, 0);
    candidates = kept.map((item) => ({ uci: item.uci, prob: item.prob / keptSum }));
  }

  const r = rng();
  let acc = 0;
  for (const c of candidates) {
    acc += c.prob;
    if (r <= acc) return c.uci;
  }
  return candidates[candidates.length - 1].uci;
}
