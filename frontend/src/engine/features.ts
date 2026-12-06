import { Chess } from "chess.js";
import { computeMaterialTotals } from "./encoder";

export const FEATURE_NAMES = [
  "policy_entropy",
  "top1_prob",
  "prob_gap",
  "wdl_win_prob",
  "num_legal_moves",
  "ply",
  "in_check",
  "is_capture",
  "is_recapture",
  "gives_check",
  "is_promotion",
  "total_material",
  "self_clk_sec",
  "oppo_clk_sec",
  "clk_ratio",
  "clk_diff",
  "base_sec",
  "inc_sec",
  "self_prev_think_sec",
  "oppo_prev_think_sec",
  "self_prev2_think_sec",
  "self_prev3_think_sec",
  "self_prev4_think_sec",
  "self_think_ema5_sec",
  "self_fast_streak",
  "self_long_think_count",
  "log_self_prev_think",
  "log_oppo_prev_think",
  "prev_was_premove",
  "prev_was_deep",
  "moves_since_deep",
  "is_opening_move1",
] as const;

export const LOG_THINK_EPS = 0.05;

export interface TacticalFlags {
  inCheck: boolean;
  isCapture: boolean;
  isRecapture: boolean;
  givesCheck: boolean;
  isPromotion: boolean;
  totalMaterial: number;
  numLegalMoves: number;
  ply: number;
}

export function extractMoveTacticalFlags(
  game: Chess,
  chosenMoveUci: string,
  lastToSquare: string | null
): TacticalFlags {
  const { totalMaterial } = computeMaterialTotals(game);
  const inCheck = game.inCheck();
  const numLegalMoves = game.moves().length;
  const ply = game.history().length;

  const probe = new Chess(game.fen());
  const moved = probe.move({
    from: chosenMoveUci.slice(0, 2),
    to: chosenMoveUci.slice(2, 4),
    promotion: chosenMoveUci.length === 5 ? chosenMoveUci[4] : undefined,
  });

  const isCapture = Boolean(moved.captured);
  const isRecapture = Boolean(isCapture && lastToSquare !== null && moved.to === lastToSquare);
  const givesCheck = probe.inCheck();
  const isPromotion = Boolean(moved.promotion);

  return {
    inCheck,
    isCapture,
    isRecapture,
    givesCheck,
    isPromotion,
    totalMaterial,
    numLegalMoves,
    ply,
  };
}

export interface BuildThinkFeaturesParams {
  policyEntropy: number;
  top1Prob: number;
  probGap: number;
  wdlWinProb: number;
  numLegalMoves: number;
  ply: number;
  inCheck: boolean;
  isCapture: boolean;
  isRecapture: boolean;
  givesCheck: boolean;
  isPromotion: boolean;
  totalMaterial: number;
  selfClkSec: number;
  oppoClkSec: number;
  baseSec: number;
  incSec: number;
  selfPrevThinkSec: number;
  oppoPrevThinkSec: number;
  selfThinkHistory?: number[];
}

export function computeRhythmFeatures(history?: number[]): [number, number, number, number, number, number] {
  if (!history || history.length === 0) {
    return [0, 0, 0, 0, 0, 0];
  }
  const n = history.length;
  const prev2 = n >= 2 ? history[n - 2] : 0;
  const prev3 = n >= 3 ? history[n - 3] : 0;
  const prev4 = n >= 4 ? history[n - 4] : 0;
  const tailStart = Math.max(0, n - 5);
  let tailSum = 0;
  for (let i = tailStart; i < n; i++) tailSum += history[i];
  const mean5 = tailSum / (n - tailStart);

  let fastStreak = 0;
  for (let i = n - 1; i >= 0; i--) {
    if (history[i] < 1.0) {
      fastStreak++;
      if (fastStreak >= 10) break;
    } else {
      break;
    }
  }
  let longCount = 0;
  for (let i = 0; i < n; i++) {
    if (history[i] >= 10.0) {
      longCount++;
      if (longCount >= 10) break;
    }
  }
  return [prev2, prev3, prev4, mean5, fastStreak, longCount];
}

export function computeRegimeFeatures(
  history: number[] | undefined,
  oppoPrevThinkSec: number,
  ply: number
): [number, number, number, number, number, number] {
  let logSelfPrev = 0;
  let prevWasPm = 0;
  let prevWasDeep = 0;
  let movesSinceDeep = 10;
  if (history && history.length > 0) {
    const sp = history[history.length - 1];
    logSelfPrev = Math.log(Math.max(0.0, sp) + LOG_THINK_EPS);
    prevWasPm = sp <= 0.15 ? 1.0 : 0.0;
    prevWasDeep = sp >= 8.0 ? 1.0 : 0.0;
    for (let back = 1; back <= history.length; back++) {
      if (history[history.length - back] >= 8.0) {
        movesSinceDeep = Math.min(10, back);
        break;
      }
    }
  }
  const logOppoPrev = ply >= 1 ? Math.log(Math.max(0.0, oppoPrevThinkSec) + LOG_THINK_EPS) : 0.0;
  const isOpeningMove1 = ply < 2 ? 1.0 : 0.0;
  return [logSelfPrev, logOppoPrev, prevWasPm, prevWasDeep, movesSinceDeep, isOpeningMove1];
}

/**
 * Port of pipeline/features.py build_think_features().
 * Returns the exact 32-element feature vector matching FEATURE_NAMES.
 */
export function buildThinkFeatures(p: BuildThinkFeaturesParams): number[] {
  const clkRatio = p.selfClkSec / Math.max(1.0, p.baseSec);
  const clkDiff = p.selfClkSec - p.oppoClkSec;
  const hist =
    p.selfThinkHistory !== undefined
      ? p.selfThinkHistory
      : p.selfPrevThinkSec > 0
        ? [p.selfPrevThinkSec]
        : [];
  const [prev2, prev3, prev4, mean5, fastStreak, longCount] = computeRhythmFeatures(hist);
  const [logSelfPrev, logOppoPrev, prevWasPm, prevWasDeep, movesSinceDeep, isOpeningMove1] =
    computeRegimeFeatures(hist, p.oppoPrevThinkSec, p.ply);
  return [
    p.policyEntropy,
    p.top1Prob,
    p.probGap,
    p.wdlWinProb,
    p.numLegalMoves,
    p.ply,
    p.inCheck ? 1.0 : 0.0,
    p.isCapture ? 1.0 : 0.0,
    p.isRecapture ? 1.0 : 0.0,
    p.givesCheck ? 1.0 : 0.0,
    p.isPromotion ? 1.0 : 0.0,
    p.totalMaterial,
    p.selfClkSec,
    p.oppoClkSec,
    clkRatio,
    clkDiff,
    p.baseSec,
    p.incSec,
    p.selfPrevThinkSec,
    p.oppoPrevThinkSec,
    prev2,
    prev3,
    prev4,
    mean5,
    fastStreak,
    longCount,
    logSelfPrev,
    logOppoPrev,
    prevWasPm,
    prevWasDeep,
    movesSinceDeep,
    isOpeningMove1,
  ];
}
