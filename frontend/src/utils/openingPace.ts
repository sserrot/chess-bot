/**
 * Human opening-pace floor for live browser playback.
 *
 * Chess.com does not deduct clock time on move 1 (ply 0/1), so the trained
 * ThinkTimeGRU model learns a high move-1 "premove" probability (~80-150 ms).
 * Subtracting WASM inference time can produce <70 ms instant replies that feel
 * robotic and cut off the player's own 110 ms piece-slide animation mid-flight.
 *
 * This helper keeps the pure GRU model & Python parity untouched while ensuring
 * early opening replies take a realistic human reaction time (and never shorten
 * longer model-sampled thinks).
 */
export function applyHumanOpeningFloorMs(
  ply: number,
  sampledDelayMs: number,
  botClockMs: number,
  rng: () => number = Math.random
): number {
  const safeDelay = Math.max(0, sampledDelayMs);
  const u = Math.max(0, Math.min(1, rng()));

  let floorMs: number;
  if (ply <= 1) {
    // Move 1: 0.70s - 1.25s human reaction to game start / first move
    floorMs = 700 + u * 550;
  } else if (ply <= 3) {
    // Move 2: 0.48s - 0.85s familiar opening follow-up
    floorMs = 480 + u * 370;
  } else if (ply <= 5) {
    // Move 3: 0.36s - 0.62s smooth blitz opening rhythm
    floorMs = 360 + u * 260;
  } else if (ply <= 7) {
    // Move 4: 0.28s - 0.48s transition into early middlegame
    floorMs = 280 + u * 200;
  } else {
    // Never interrupt the player's 110ms slide animation mid-flight, while
    // keeping time-scramble premoves (<15s) fast and snappy.
    floorMs = botClockMs < 15_000 ? 120 : 180;
  }

  return Math.round(Math.max(safeDelay, floorMs));
}
