import * as ort from "onnxruntime-web/wasm";
import {
  buildMoveToIdx,
  replayBoardAndEncode,
  toMaiaElo,
} from "./encoder";
import { buildThinkFeatures, extractMoveTacticalFlags } from "./features";
import { policySignalsFromMaskedLogits, sampleFromMaskedLogits } from "./sampler";
import {
  evaluateResignation,
  forwardThinkTimeMlp,
  sampleThinkTimeMs,
  scaleForTimeTrouble,
} from "./timing";
import type {
  InitProgress,
  ModelInfo,
  ModelManifest,
  MoveRequest,
  MoveResponse,
  PlayerProfile,
  ThinkTimeModelJson,
} from "./types";

ort.env.wasm.wasmPaths = "/ort/";
ort.env.wasm.numThreads = 1;

let session: ort.InferenceSession | null = null;
let moveToIdx: Map<string, number> | null = null;
let thinkModel: ThinkTimeModelJson | null = null;
let profile: PlayerProfile | null = null;
let modelInfo: ModelInfo | null = null;

// Per-game worker state for pacing streakiness, GRU hidden state & consecutive low-WDL resignation
let trackedMovesLen = -1;
let prevSampledThinkMs = 0;
let botThinkHistorySec: number[] = [];
let gruHiddenState: Float64Array | null = null;
let gruStateHistory: Float64Array[] = [];
let lowWdlStreak = 0;

function emitProgress(progress: InitProgress) {
  self.postMessage({ type: "progress", progress });
}

async function fetchJsonChecked<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} loading ${url}`);
  }
  const contentType = resp.headers.get("content-type") || "";
  const text = await resp.text();
  if (contentType.includes("text/html") || text.trimStart().startsWith("<")) {
    throw new Error(
      `Model asset missing at ${url} (server returned HTML instead of JSON)`
    );
  }
  try {
    return JSON.parse(text) as T;
  } catch (err) {
    throw new Error(`Invalid JSON in ${url}: ${err instanceof Error ? err.message : String(err)}`);
  }
}

async function fetchModelBytesWithProgress(
  url: string,
  expectedBytes: number,
  onBytes: (loaded: number, total: number) => void
): Promise<Uint8Array> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch model ${url} (${resp.status})`);
  }
  const headerLen = Number(resp.headers.get("content-length") || 0);
  const total = headerLen > 0 ? headerLen : expectedBytes;

  if (!resp.body) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    onBytes(buf.byteLength, Math.max(total, buf.byteLength));
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      loaded += value.byteLength;
      onBytes(loaded, Math.max(total, loaded));
    }
  }

  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

async function initEngine() {
  if (session && profile && moveToIdx && thinkModel) {
    self.postMessage({ type: "ready", profile, modelInfo });
    return;
  }

  emitProgress({
    phase: "manifest",
    loadedBytes: 0,
    totalBytes: 0,
    message: "Loading model manifest...",
  });

  const manifest = await fetchJsonChecked<ModelManifest>("/models/manifest.json", {
    cache: "no-cache",
  });

  emitProgress({
    phase: "assets",
    loadedBytes: 0,
    totalBytes: manifest.model.bytes,
    message: "Loading profile & move vocabulary...",
  });

  const [movesList, thinkJson, profileJson] = await Promise.all([
    fetchJsonChecked<string[]>(`/models/${manifest.moves.file}`),
    fetchJsonChecked<ThinkTimeModelJson>(`/models/${manifest.thinkTime.file}`),
    fetchJsonChecked<PlayerProfile>(`/models/${manifest.profile.file}`),
  ]);

  moveToIdx = buildMoveToIdx(movesList);
  thinkModel = thinkJson;
  profile = profileJson;
  modelInfo = {
    modelVersion: manifest.modelVersion ?? `v${manifest.version}`,
    arm: manifest.arm,
    precision: manifest.precision,
    modelShaShort: manifest.model.sha256.slice(0, 8),
    timingArch:
      manifest.trainingConfig?.timingArch ??
      (thinkJson.arch === "gru" ? `gru-h${thinkJson.hidden_dim ?? 64}-k${thinkJson.num_components ?? 3}` : "mlp-k3"),
    gitCommit: manifest.gitCommit,
  };

  const modelBytes = await fetchModelBytesWithProgress(
    `/models/${manifest.model.file}`,
    manifest.model.bytes,
    (loaded, total) => {
      emitProgress({
        phase: "model",
        loadedBytes: loaded,
        totalBytes: total,
        message: "Loading model...",
      });
    }
  );

  emitProgress({
    phase: "session",
    loadedBytes: manifest.model.bytes,
    totalBytes: manifest.model.bytes,
    message: "Warming up...",
  });

  session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
  });

  emitProgress({
    phase: "warmup",
    loadedBytes: manifest.model.bytes,
    totalBytes: manifest.model.bytes,
    message: "Warming up...",
  });

  // Silent warm-up inference on startpos
  const warmPos = replayBoardAndEncode([], moveToIdx);
  const warmFeeds = {
    tokens: new ort.Tensor("float32", warmPos.tokens, [1, 64, 97]),
    self_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(toMaiaElo(profile.default_elo, profile.elo_offset))]), [1]),
    oppo_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(toMaiaElo(profile.default_elo, profile.elo_offset))]), [1]),
  };
  await session.run(warmFeeds);

  emitProgress({
    phase: "ready",
    loadedBytes: manifest.model.bytes,
    totalBytes: manifest.model.bytes,
    message: "Ready",
  });
  self.postMessage({ type: "ready", profile, modelInfo });
}

async function handlePredict(req: MoveRequest): Promise<MoveResponse> {
  if (!session || !moveToIdx || !profile) {
    throw new Error("Browser engine is not initialized");
  }

  const t0 = performance.now();

  // Reset per-game pacing, GRU state & resignation streak on new game or undo
  if (req.moves.length <= 1) {
    prevSampledThinkMs = 0;
    botThinkHistorySec = [];
    gruHiddenState = null;
    gruStateHistory = [];
    lowWdlStreak = 0;
  } else if (req.moves.length < trackedMovesLen) {
    const keepCount = Math.floor(req.moves.length / 2);
    botThinkHistorySec = botThinkHistorySec.slice(0, keepCount);
    gruStateHistory = gruStateHistory.slice(0, keepCount);
    gruHiddenState = keepCount > 0 ? gruStateHistory[keepCount - 1] ?? null : null;
    prevSampledThinkMs =
      keepCount > 0 ? Math.round(botThinkHistorySec[keepCount - 1] * 1000.0) : 0;
    lowWdlStreak = 0;
  }
  trackedMovesLen = req.moves.length;

  const pos = replayBoardAndEncode(req.moves, moveToIdx);
  if (pos.game.isGameOver()) {
    return {
      move: null,
      think_time_ms: 0,
      is_premove: false,
      game_over: true,
      fen: pos.game.fen(),
      diagnostics: null,
    };
  }

  const { effectiveSelfElo, effectiveTemp } = scaleForTimeTrouble(
    req.self_elo,
    req.temperature,
    req.bot_clock_ms,
    profile.clock_buckets ?? [],
    req.time_trouble_scaling
  );

  const eloOffset = profile.elo_offset ?? 200;
  const maiaSelfElo = toMaiaElo(effectiveSelfElo, eloOffset);
  const maiaOppoElo = toMaiaElo(req.oppo_elo, eloOffset);

  const feeds = {
    tokens: new ort.Tensor("float32", pos.tokens, [1, 64, 97]),
    self_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaSelfElo)]), [1]),
    oppo_elos: new ort.Tensor("int64", BigInt64Array.from([BigInt(maiaOppoElo)]), [1]),
  };
  const outputs = await session.run(feeds);
  const logitsMove = outputs.logits_move.data as Float32Array;
  const logitsValue = outputs.logits_value.data as Float32Array;

  const signals = policySignalsFromMaskedLogits(logitsMove, logitsValue, pos.legalMoves);

  // Evaluate resignation rule before committing a move
  const resignCheck = evaluateResignation({
    allowBotResign: req.allow_bot_resign ?? true,
    ply: req.moves.length,
    botMaterialDeficit: pos.sideMaterialDeficit,
    wdlWinProb: signals.wdlWinProb,
    playerClockMs: req.player_clock_ms,
    prevStreak: lowWdlStreak,
    config: profile.resignation,
  });
  lowWdlStreak = resignCheck.nextStreak;

  const chosenUci = sampleFromMaskedLogits(logitsMove, pos.legalMoves, effectiveTemp, req.top_p);
  const tactical = extractMoveTacticalFlags(pos.game, chosenUci, pos.lastToSquare);

  // Feed the bot's own previous sampled think_time_ms back into the next turn's feature vector
  const botPrevMs = req.moves.length > 1 && prevSampledThinkMs > 0 ? prevSampledThinkMs : req.bot_prev_think_ms;
  const elapsedMs = performance.now() - t0;

  const { thinkTimeMs, isPremove, rawThinkMs, nextHidden } = sampleThinkTimeMs(thinkModel, {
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
    selfClkSec: req.bot_clock_ms / 1000.0,
    oppoClkSec: req.player_clock_ms / 1000.0,
    baseSec: req.base_sec,
    incSec: req.inc_sec,
    selfPrevThinkSec: botPrevMs / 1000.0,
    oppoPrevThinkSec: req.player_prev_think_ms / 1000.0,
    selfThinkHistory: botThinkHistorySec,
    botClockMs: req.bot_clock_ms,
    inferenceMs: elapsedMs,
    allowBotFlagging: req.allow_bot_flagging ?? true,
    prevHidden: gruHiddenState,
  });

  prevSampledThinkMs = rawThinkMs;
  botThinkHistorySec.push(rawThinkMs / 1000.0);
  if (nextHidden) {
    gruHiddenState = nextHidden;
    gruStateHistory.push(nextHidden);
  }
  const totalInferMs = Math.round(performance.now() - t0);

  if (resignCheck.shouldResign) {
    return {
      move: null,
      think_time_ms: Math.min(1200, thinkTimeMs),
      is_premove: false,
      game_over: true,
      resigned: true,
      fen: pos.game.fen(),
      diagnostics: {
        effective_self_elo: maiaSelfElo,
        effective_temperature: Number(effectiveTemp.toFixed(3)),
        policy_entropy: Number(signals.entropy.toFixed(3)),
        top_move_prob: Number(signals.top1Prob.toFixed(3)),
        prob_gap: Number(signals.probGap.toFixed(3)),
        wdl_win_prob: Number(signals.wdlWinProb.toFixed(3)),
        raw_think_ms: rawThinkMs,
        inference_ms: totalInferMs,
      },
    };
  }

  pos.game.move({
    from: chosenUci.slice(0, 2),
    to: chosenUci.slice(2, 4),
    promotion: chosenUci.length === 5 ? chosenUci[4] : undefined,
  });

  return {
    move: chosenUci,
    think_time_ms: thinkTimeMs,
    is_premove: isPremove,
    game_over: pos.game.isGameOver(),
    resigned: false,
    fen: pos.game.fen(),
    diagnostics: {
      effective_self_elo: maiaSelfElo,
      effective_temperature: Number(effectiveTemp.toFixed(3)),
      policy_entropy: Number(signals.entropy.toFixed(3)),
      top_move_prob: Number(signals.top1Prob.toFixed(3)),
      prob_gap: Number(signals.probGap.toFixed(3)),
      wdl_win_prob: Number(signals.wdlWinProb.toFixed(3)),
      raw_think_ms: rawThinkMs,
      inference_ms: totalInferMs,
    },
  };
}

// Re-export buildThinkFeatures usage check for tree-shaking clarity
void buildThinkFeatures;
void forwardThinkTimeMlp;

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data as { type: string; id?: number; request?: MoveRequest };
  try {
    if (msg.type === "init") {
      await initEngine();
    } else if (msg.type === "predict" && msg.id !== undefined && msg.request) {
      const response = await handlePredict(msg.request);
      self.postMessage({ type: "result", id: msg.id, response });
    }
  } catch (err) {
    const errorMessage = err instanceof Error ? err.message : String(err);
    self.postMessage({ type: "error", id: msg.id, error: errorMessage });
  }
};
