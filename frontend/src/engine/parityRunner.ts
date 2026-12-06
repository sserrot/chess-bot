import * as ort from "onnxruntime-web/wasm";
import fixturesRaw from "./__fixtures__/parity_fixtures.json";
import { buildMoveToIdx, replayBoardAndEncode, toMaiaElo } from "./encoder";
import { buildThinkFeatures, extractMoveTacticalFlags } from "./features";
import { policySignalsFromMaskedLogits } from "./sampler";
import { forwardThinkTimeMlp, scaleForTimeTrouble } from "./timing";
import type { ModelManifest, PlayerProfile, ThinkTimeModelJson } from "./types";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = 1;

interface ParityFixture {
  id: number;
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

async function runBrowserParity() {
  const statusEl = document.getElementById("parity-status")!;
  const resultEl = document.getElementById("parity-result")!;

  try {
    const manifestResp = await fetch("/models/manifest.json", { cache: "no-cache" });
    const manifest = (await manifestResp.json()) as ModelManifest;

    const [movesList, thinkModel, profile, modelBuf] = await Promise.all([
      fetch(`/models/${manifest.moves.file}`).then((r) => r.json() as Promise<string[]>),
      fetch(`/models/${manifest.thinkTime.file}`).then((r) => r.json() as Promise<ThinkTimeModelJson>),
      fetch(`/models/${manifest.profile.file}`).then((r) => r.json() as Promise<PlayerProfile>),
      fetch(`/models/${manifest.model.file}`).then((r) => r.arrayBuffer()),
    ]);

    const session = await ort.InferenceSession.create(new Uint8Array(modelBuf), {
      executionProviders: ["wasm"],
    });

    const moveToIdx = buildMoveToIdx(movesList);
    const fixtures = fixturesRaw as ParityFixture[];

    let worstTensorDiff = 0;
    let worstFeatureDiff = 0;
    let worstMlpDiff = 0;
    let worstProbDiff = 0;

    for (const fx of fixtures) {
      const encoded = replayBoardAndEncode(fx.moves, moveToIdx);
      if (encoded.game.fen() !== fx.fen) {
        throw new Error(`FEN mismatch on fixture ${fx.id}`);
      }

      for (let r = 0; r < 64; r++) {
        for (let c = 0; c < 97; c++) {
          worstTensorDiff = Math.max(
            worstTensorDiff,
            Math.abs(encoded.tokens[r * 97 + c] - fx.tokens[r][c])
          );
        }
      }

      const scaled = scaleForTimeTrouble(
        fx.self_elo,
        fx.temperature,
        fx.bot_clock_ms,
        profile.clock_buckets ?? [],
        fx.time_trouble_scaling
      );
      const maiaSe = toMaiaElo(scaled.effectiveSelfElo, profile.elo_offset);
      const maiaOe = toMaiaElo(fx.oppo_elo, profile.elo_offset);
      if (
        maiaSe !== fx.scaled.effective_maia_self_elo ||
        maiaOe !== fx.scaled.effective_maia_oppo_elo
      ) {
        throw new Error(`Elo scaling mismatch on fixture ${fx.id}`);
      }

      const out = await session.run({
        tokens: new ort.Tensor("float32", encoded.tokens, [1, 64, 97]),
        self_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaSe)]), [1]),
        oppo_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaOe)]), [1]),
      });

      const logitsMove = out.logits_move.data as Float32Array;
      const logitsValue = out.logits_value.data as Float32Array;
      const signals = policySignalsFromMaskedLogits(logitsMove, logitsValue, encoded.legalMoves);
      const probMap = new Map(signals.legalProbs.map((x) => [x.uci, x.prob]));

      for (const ref of fx.top5) {
        const got = probMap.get(ref.uci) ?? 0;
        worstProbDiff = Math.max(worstProbDiff, Math.abs(got - ref.prob));
      }

      const tactical = extractMoveTacticalFlags(
        encoded.game,
        fx.eval_move_uci,
        encoded.lastToSquare
      );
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

      for (let k = 0; k < fx.features.length; k++) {
        worstFeatureDiff = Math.max(worstFeatureDiff, Math.abs(feat[k] - fx.features[k]));
      }

      const modelFeat = feat.slice(0, thinkModel.mean.length);
      const mlpOut = forwardThinkTimeMlp(thinkModel, modelFeat, fx.gru_prev_hidden ?? null);
      for (let c = 0; c < mlpOut.mus.length; c++) {
        worstMlpDiff = Math.max(
          worstMlpDiff,
          Math.abs(mlpOut.mixLogits[c] - fx.think_mlp.mix_logits[c]),
          Math.abs(mlpOut.mus[c] - fx.think_mlp.mus[c]),
          Math.abs(mlpOut.logSigmas[c] - fx.think_mlp.log_sigmas[c])
        );
      }
      worstMlpDiff = Math.max(
        worstMlpDiff,
        Math.abs(mlpOut.premoveLogit - fx.think_mlp.premove_logit)
      );
      if (fx.think_mlp.next_hidden && mlpOut.nextHidden) {
        for (let hIdx = 0; hIdx < fx.think_mlp.next_hidden.length; hIdx++) {
          worstMlpDiff = Math.max(
            worstMlpDiff,
            Math.abs(mlpOut.nextHidden[hIdx] - fx.think_mlp.next_hidden[hIdx])
          );
        }
      }
    }

    await session.release();

    const pass =
      worstTensorDiff < 1e-6 &&
      worstFeatureDiff < 1e-5 &&
      worstMlpDiff < 1e-4 &&
      worstProbDiff < 1e-3;

    statusEl.textContent = pass ? "PASS" : "FAIL";
    resultEl.textContent = JSON.stringify(
      {
        ok: pass,
        count: fixtures.length,
        worstTensorDiff,
        worstFeatureDiff,
        worstMlpDiff,
        worstProbDiff,
      },
      null,
      2
    );
  } catch (err) {
    statusEl.textContent = "ERROR";
    resultEl.textContent = JSON.stringify({
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

void runBrowserParity();
