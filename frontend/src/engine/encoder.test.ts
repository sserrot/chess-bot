import fs from "node:fs";
import path from "node:path";
import * as ort from "onnxruntime-web";
import { describe, expect, it } from "vitest";
import {
  buildMoveToIdx,
  replayBoardAndEncode,
  toMaiaElo,
} from "./encoder";
import { buildThinkFeatures, extractMoveTacticalFlags } from "./features";
import { policySignalsFromMaskedLogits } from "./sampler";
import {
  evaluateResignation,
  forwardThinkTimeMlp,
  scaleForTimeTrouble,
} from "./timing";
import type { ModelManifest, PlayerProfile, ThinkTimeModelJson } from "./types";

interface ParityFixture {
  id: number;
  tags: string[];
  moves: string[];
  fen: string;
  bot_clock_ms: number;
  player_clock_ms: number;
  base_sec: number;
  inc_sec: number;
  bot_prev_think_ms: number;
  player_prev_think_ms: number;
  self_think_history: number[];
  self_elo: number;
  oppo_elo: number;
  temperature: number;
  top_p: number;
  time_trouble_scaling: boolean;
  scaled: {
    effective_self_elo: number;
    effective_temp: number;
    effective_maia_self_elo: number;
    effective_maia_oppo_elo: number;
  };
  tokens: number[][];
  top5: { uci: string; prob: number }[];
  policy_entropy: number;
  top1_prob: number;
  prob_gap: number;
  wdl_win_prob: number;
  eval_move_uci: string;
  tactical: {
    in_check: boolean;
    is_capture: boolean;
    is_recapture: boolean;
    gives_check: boolean;
    is_promotion: boolean;
    total_material: number;
    num_legal_moves: number;
    ply: number;
  };
  features: number[];
  gru_prev_hidden?: number[] | null;
  think_mlp: {
    mix_logits: number[];
    mus: number[];
    log_sigmas: number[];
    premove_logit: number;
    next_hidden?: number[] | null;
  };
}

const ONNX_DIR = path.resolve(__dirname, "../../../artifacts/onnx");
const MANIFEST_PATH = path.join(ONNX_DIR, "manifest.json");
const FIXTURES_PATH = path.resolve(__dirname, "__fixtures__/parity_fixtures.json");
const HAS_LOCAL_ONNX_BUNDLE = fs.existsSync(MANIFEST_PATH);

if (!HAS_LOCAL_ONNX_BUNDLE && process.env.REQUIRE_ONNX_PARITY === "1") {
  throw new Error(`REQUIRE_ONNX_PARITY=1 but ${MANIFEST_PATH} is missing`);
}
if (!HAS_LOCAL_ONNX_BUNDLE) {
  console.info("parity skipped: no local model bundle");
}

const manifest = HAS_LOCAL_ONNX_BUNDLE
  ? (JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf-8")) as ModelManifest)
  : null;
const allMoves = manifest
  ? (JSON.parse(fs.readFileSync(path.join(ONNX_DIR, manifest.moves.file), "utf-8")) as string[])
  : [];
const thinkModel = manifest
  ? (JSON.parse(
      fs.readFileSync(path.join(ONNX_DIR, manifest.thinkTime.file), "utf-8")
    ) as ThinkTimeModelJson)
  : null;
const profile = manifest
  ? (JSON.parse(fs.readFileSync(path.join(ONNX_DIR, manifest.profile.file), "utf-8")) as PlayerProfile)
  : null;
const fixtures = JSON.parse(
  fs.readFileSync(FIXTURES_PATH, "utf-8")
) as ParityFixture[];

const moveToIdx = buildMoveToIdx(allMoves);

describe("TypeScript Browser Engine Parity Gate (25 Fixtures)", () => {
  it("loads 25 diverse fixtures covering all required chess & clock tags", () => {
    expect(fixtures).toHaveLength(25);
    const allTags = new Set(fixtures.flatMap((fx) => fx.tags));
    for (const req of [
      "ply:0",
      "ply:1-7",
      "ply:8+",
      "color:white",
      "color:black",
      "castling",
      "en_passant",
      "promotion",
      "recapture",
      "bucket:>60s",
      "bucket:30-60s",
      "bucket:15-30s",
      "bucket:5-15s",
      "bucket:<5s",
    ]) {
      expect(allTags.has(req)).toBe(true);
    }
  });

  it.skipIf(!HAS_LOCAL_ONNX_BUNDLE)(
    "matches Python input tensors, 26 features, scaling, ThinkTimeMLP MDN, and ONNX top-5 probs",
    async () => {
      if (!manifest || !thinkModel || !profile) {
        throw new Error("ONNX bundle missing");
      }
      const modelBytes = fs.readFileSync(path.join(ONNX_DIR, manifest.model.file));
    const session = await ort.InferenceSession.create(modelBytes);

    let worstTensorDiff = 0;
    let worstFeatureDiff = 0;
    let worstMlpDiff = 0;
    let worstProbDiff = 0;

    for (const fx of fixtures) {
      const encoded = replayBoardAndEncode(fx.moves, moveToIdx);
      expect(encoded.game.fen()).toBe(fx.fen);

      // 1. Input tensor parity (< 1e-6)
      for (let r = 0; r < 64; r++) {
        for (let c = 0; c < 97; c++) {
          const diff = Math.abs(encoded.tokens[r * 97 + c] - fx.tokens[r][c]);
          worstTensorDiff = Math.max(worstTensorDiff, diff);
          expect(diff).toBeLessThan(1e-6);
        }
      }

      // 2. Low-clock scaling parity
      const scaled = scaleForTimeTrouble(
        fx.self_elo,
        fx.temperature,
        fx.bot_clock_ms,
        profile.clock_buckets ?? [],
        fx.time_trouble_scaling
      );
      expect(scaled.effectiveSelfElo).toBe(fx.scaled.effective_self_elo);
      expect(Math.abs(scaled.effectiveTemp - fx.scaled.effective_temp)).toBeLessThan(1e-6);
      const maiaSe = toMaiaElo(scaled.effectiveSelfElo, profile.elo_offset);
      const maiaOe = toMaiaElo(fx.oppo_elo, profile.elo_offset);
      expect(maiaSe).toBe(fx.scaled.effective_maia_self_elo);
      expect(maiaOe).toBe(fx.scaled.effective_maia_oppo_elo);

      // 3. ONNX top-5 legal move probability parity (< 1e-3)
      const feeds = {
        tokens: new ort.Tensor("float32", encoded.tokens, [1, 64, 97]),
        self_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaSe)]), [1]),
        oppo_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaOe)]), [1]),
      };
      const out = await session.run(feeds);
      const logitsMove = out.logits_move.data as Float32Array;
      const logitsValue = out.logits_value.data as Float32Array;

      const signals = policySignalsFromMaskedLogits(logitsMove, logitsValue, encoded.legalMoves);
      const probMap = new Map(signals.legalProbs.map((x) => [x.uci, x.prob]));

      for (const ref of fx.top5) {
        const got = probMap.get(ref.uci) ?? 0;
        const diff = Math.abs(got - ref.prob);
        worstProbDiff = Math.max(worstProbDiff, diff);
        expect(diff).toBeLessThan(1e-3);
      }

      expect(Math.abs(signals.entropy - fx.policy_entropy)).toBeLessThan(1e-4);
      expect(Math.abs(signals.top1Prob - fx.top1_prob)).toBeLessThan(1e-4);
      expect(Math.abs(signals.probGap - fx.prob_gap)).toBeLessThan(1e-4);
      expect(Math.abs(signals.wdlWinProb - fx.wdl_win_prob)).toBeLessThan(1e-4);

      // 4. Tactical flags & 26-element feature parity (< 1e-5)
      const tactical = extractMoveTacticalFlags(
        encoded.game,
        fx.eval_move_uci,
        encoded.lastToSquare
      );
      expect(tactical.inCheck).toBe(fx.tactical.in_check);
      expect(tactical.isCapture).toBe(fx.tactical.is_capture);
      expect(tactical.isRecapture).toBe(fx.tactical.is_recapture);
      expect(tactical.givesCheck).toBe(fx.tactical.gives_check);
      expect(tactical.isPromotion).toBe(fx.tactical.is_promotion);
      expect(tactical.totalMaterial).toBe(fx.tactical.total_material);
      expect(tactical.numLegalMoves).toBe(fx.tactical.num_legal_moves);
      expect(tactical.ply).toBe(fx.tactical.ply);

      const feat = buildThinkFeatures({
        policyEntropy: signals.entropy,
        top1Prob: signals.top1Prob,
        probGap: signals.probGap,
        wdlWinProb: signals.wdlWinProb,
        numLegalMoves: tactical.numLegalMoves,
        ply: tactical.ply,
        inCheck: tactical.inCheck,
        isCapture: tactical.isCapture,
        isRecapture: tactical.isRecapture,
        givesCheck: tactical.givesCheck,
        isPromotion: tactical.isPromotion,
        totalMaterial: tactical.totalMaterial,
        selfClkSec: fx.bot_clock_ms / 1000.0,
        oppoClkSec: fx.player_clock_ms / 1000.0,
        baseSec: fx.base_sec,
        incSec: fx.inc_sec,
        selfPrevThinkSec: fx.bot_prev_think_ms / 1000.0,
        oppoPrevThinkSec: fx.player_prev_think_ms / 1000.0,
        selfThinkHistory: fx.self_think_history,
      });

      expect(feat.length).toBeGreaterThanOrEqual(fx.features.length);
      for (let k = 0; k < fx.features.length; k++) {
        const diff = Math.abs(feat[k] - fx.features[k]);
        worstFeatureDiff = Math.max(worstFeatureDiff, diff);
        expect(diff).toBeLessThan(1e-5);
      }

      // 5. ThinkTimeMLP / ThinkTimeGRU (MDN + recurrent state) output parity (< 1e-4)
      const modelFeat = feat.slice(0, thinkModel.mean.length);
      const mlpOut = forwardThinkTimeMlp(thinkModel, modelFeat, fx.gru_prev_hidden ?? null);
      expect(mlpOut.mixLogits).toHaveLength(fx.think_mlp.mix_logits.length);
      expect(mlpOut.mus).toHaveLength(fx.think_mlp.mus.length);
      expect(mlpOut.logSigmas).toHaveLength(fx.think_mlp.log_sigmas.length);
      for (let c = 0; c < mlpOut.mus.length; c++) {
        const dMix = Math.abs(mlpOut.mixLogits[c] - fx.think_mlp.mix_logits[c]);
        const dMu = Math.abs(mlpOut.mus[c] - fx.think_mlp.mus[c]);
        const dSig = Math.abs(mlpOut.logSigmas[c] - fx.think_mlp.log_sigmas[c]);
        worstMlpDiff = Math.max(worstMlpDiff, dMix, dMu, dSig);
        expect(dMix).toBeLessThan(1e-4);
        expect(dMu).toBeLessThan(1e-4);
        expect(dSig).toBeLessThan(1e-4);
      }
      const dPm = Math.abs(mlpOut.premoveLogit - fx.think_mlp.premove_logit);
      worstMlpDiff = Math.max(worstMlpDiff, dPm);
      expect(dPm).toBeLessThan(1e-4);
      if (fx.think_mlp.next_hidden && mlpOut.nextHidden) {
        expect(mlpOut.nextHidden).toHaveLength(fx.think_mlp.next_hidden.length);
        for (let hIdx = 0; hIdx < fx.think_mlp.next_hidden.length; hIdx++) {
          const dH = Math.abs(mlpOut.nextHidden[hIdx] - fx.think_mlp.next_hidden[hIdx]);
          worstMlpDiff = Math.max(worstMlpDiff, dH);
          expect(dH).toBeLessThan(1e-4);
        }
      }
    }

    await session.release();
    console.info(
      `Parity summary (25 fixtures): tensor=${worstTensorDiff.toExponential(2)}, ` +
        `features=${worstFeatureDiff.toExponential(2)}, mlp=${worstMlpDiff.toExponential(2)}, ` +
        `top5Prob=${worstProbDiff.toExponential(2)}`
    );
  }, 30000);

  it("enforces lightweight resignation rules and clock guardrails", () => {
    const cfg = profile?.resignation ?? {
      min_material_deficit: 3,
      min_ply: 20,
      wdl_win_prob_threshold: 0.08,
      consecutive_moves: 2,
      min_opponent_clock_ms: 15000,
    };
    expect(cfg).toBeDefined();

    let streak = 0;
    for (let i = 0; i < cfg.consecutive_moves - 1; i++) {
      const r = evaluateResignation({
        allowBotResign: true,
        ply: cfg.min_ply + 6 + i * 2,
        botMaterialDeficit: cfg.min_material_deficit,
        wdlWinProb: cfg.wdl_win_prob_threshold * 0.5,
        playerClockMs: cfg.min_opponent_clock_ms + 15000,
        prevStreak: streak,
        config: cfg,
      });
      expect(r.shouldResign).toBe(false);
      streak = r.nextStreak;
    }

    // Never resign if opponent has less than min_opponent_clock_ms
    const lowOppClk = evaluateResignation({
      allowBotResign: true,
      ply: cfg.min_ply + 10,
      botMaterialDeficit: 9,
      wdlWinProb: 0.005,
      playerClockMs: Math.max(0, cfg.min_opponent_clock_ms - 500),
      prevStreak: streak,
      config: cfg,
    });
    expect(lowOppClk.shouldResign).toBe(false);

    // Final consecutive move with >= min_opponent_clock_ms resigns cleanly
    const finalMove = evaluateResignation({
      allowBotResign: true,
      ply: cfg.min_ply + 10,
      botMaterialDeficit: cfg.min_material_deficit,
      wdlWinProb: cfg.wdl_win_prob_threshold * 0.5,
      playerClockMs: cfg.min_opponent_clock_ms + 5000,
      prevStreak: streak,
      config: cfg,
    });
    expect(finalMove.shouldResign).toBe(true);

    // User toggle disables resignation
    const disabled = evaluateResignation({
      allowBotResign: false,
      ply: 34,
      botMaterialDeficit: 9,
      wdlWinProb: 0.001,
      playerClockMs: 40000,
      prevStreak: 5,
      config: cfg,
    });
    expect(disabled.shouldResign).toBe(false);
    expect(disabled.nextStreak).toBe(0);
  });
});
