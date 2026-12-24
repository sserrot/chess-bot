export interface TimeControlPreset {
  label: string;
  time_control: string;
  base_sec: number;
  inc_sec: number;
  count: number;
}

export interface ClockBucket {
  name: string;
  min_clk_sec: number;
  max_clk_sec: number;
  count: number;
  base_nll: number;
  calibrated_nll: number;
  top1_pct: number;
  premove_pct: number;
  elo_delta: number;
  temp_delta: number;
}

export interface ResignationConfig {
  min_material_deficit: number;
  min_ply: number;
  wdl_win_prob_threshold: number;
  consecutive_moves: number;
  min_opponent_clock_ms: number;
  sample_count?: number;
}

export interface EloHistoryPoint {
  ym: string;
  elo: number;
  games: number;
}

export interface PlayerProfile {
  profile_name?: string;
  player?: string;
  default_elo: number;
  elo_offset: number;
  default_temperature?: number;
  default_top_p?: number;
  premove_rate_pct: number;
  timing_stats?: {
    median_opening_sec: number;
    median_middlegame_sec: number;
    median_endgame_sec: number;
  };
  time_control?: {
    label: string;
    time_control: string;
    base_sec: number;
    inc_sec: number;
  };
  clock_buckets?: ClockBucket[];
  resignation?: ResignationConfig;
  elo_history?: EloHistoryPoint[];
}

export interface ManifestEntry {
  file: string;
  bytes: number;
  sha256: string;
}

export interface ManifestTrainingConfig {
  policyModel: string;
  klWeight?: number;
  wdlKlWeight?: number;
  whiteMove2?: string | null;
  temperature?: number;
  topP?: number;
  timingArch?: string;
  timingFeatures?: number;
  trainedGames?: number | null;
}

export interface ModelManifest {
  version: number;
  precision: string;
  modelVersion?: string;
  arm?: string;
  gitCommit?: string;
  exportedAt?: string;
  trainingConfig?: ManifestTrainingConfig;
  model: ManifestEntry;
  thinkTime: ManifestEntry;
  moves: ManifestEntry;
  profile: ManifestEntry;
}

export interface ModelInfo {
  modelVersion: string;
  arm?: string;
  precision: string;
  modelShaShort: string;
  timingArch?: string;
  gitCommit?: string;
}

export type ThinkTimeLayer =
  | { type: "linear"; weight: number[][]; bias: number[] }
  | { type: "layernorm"; weight: number[]; bias: number[]; eps: number }
  | { type: "silu" };

export interface ThinkTimeLinearWeights {
  weight: number[][];
  bias: number[];
}

export interface ThinkTimeLayerNormWeights {
  weight: number[];
  bias: number[];
  eps: number;
}

export interface ThinkTimeGruWeights {
  weight_ih: number[][];
  bias_ih: number[];
  weight_hh: number[][];
  bias_hh: number[];
}

export interface ThinkTimeModelJson {
  version?: number;
  arch?: "mlp" | "gru";
  hidden_dim?: number;
  num_components?: number;
  feature_names: string[];
  mean: number[];
  std: number[];
  log_eps: number;
  log_sigma_min: number;
  log_sigma_max: number;
  sigma_clip?: number;
  allow_move1_premove?: boolean;
  layers?: ThinkTimeLayer[];
  in_linear?: ThinkTimeLinearWeights;
  in_norm?: ThinkTimeLayerNormWeights;
  gru?: ThinkTimeGruWeights;
  head_linear1?: ThinkTimeLinearWeights;
  head_norm1?: ThinkTimeLayerNormWeights;
  head_linear2?: ThinkTimeLinearWeights;
}

export interface ThinkTimeMlpOutput {
  mixLogits: number[];
  mus: number[];
  logSigmas: number[];
  premoveLogit: number;
  nextHidden?: Float64Array;
}

export interface Diagnostics {
  effective_self_elo: number;
  effective_temperature: number;
  policy_entropy: number;
  top_move_prob: number;
  prob_gap: number;
  wdl_win_prob: number;
  raw_think_ms: number;
  inference_ms: number;
}

export interface MoveRequest {
  moves: string[];
  bot_clock_ms: number;
  player_clock_ms: number;
  base_sec: number;
  inc_sec: number;
  bot_prev_think_ms: number;
  player_prev_think_ms: number;
  self_elo: number;
  oppo_elo: number;
  temperature: number;
  top_p: number;
  time_trouble_scaling: boolean;
  allow_bot_resign?: boolean;
  allow_bot_flagging?: boolean;
}

export interface MoveResponse {
  move: string | null;
  think_time_ms: number;
  is_premove: boolean;
  game_over: boolean;
  resigned?: boolean;
  fen: string;
  diagnostics: Diagnostics | null;
}

export interface InitProgress {
  phase: "manifest" | "assets" | "model" | "session" | "warmup" | "ready";
  loadedBytes: number;
  totalBytes: number;
  message: string;
}
