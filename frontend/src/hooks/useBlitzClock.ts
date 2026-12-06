import { useCallback, useEffect, useRef, useState } from "react";
import type { Chess } from "chess.js";

export type ChessColor = "w" | "b";

export interface TimeoutResult {
  flaggedColor: ChessColor;
  isDrawInsufficient: boolean;
}

interface ClockSnapshot {
  whiteMs: number;
  blackMs: number;
  activeColor: ChessColor | null;
  lastTickPerfNow: number | null;
}

export function formatBlitzClock(ms: number): string {
  const clamped = Math.max(0, ms);
  if (clamped < 20_000) {
    const totalTenths = Math.floor(clamped / 100);
    const secs = Math.floor(totalTenths / 10);
    const tenths = totalTenths % 10;
    const mins = Math.floor(secs / 60);
    const remSecs = secs % 60;
    return `${mins}:${String(remSecs).padStart(2, "0")}.${tenths}`;
  }
  const totalSecs = Math.ceil(clamped / 1000);
  const mins = Math.floor(totalSecs / 60);
  const remSecs = totalSecs % 60;
  return `${mins}:${String(remSecs).padStart(2, "0")}`;
}

export function hasSufficientMatingMaterial(game: Chess, color: ChessColor): boolean {
  let bishops = 0;
  let knights = 0;
  for (const row of game.board()) {
    for (const sq of row) {
      if (!sq || sq.color !== color) continue;
      if (sq.type === "p" || sq.type === "r" || sq.type === "q") return true;
      if (sq.type === "b") bishops += 1;
      if (sq.type === "n") knights += 1;
    }
  }
  return bishops >= 2 || (bishops >= 1 && knights >= 1);
}

export function useBlitzClock(
  baseSec: number,
  onTimeout: (result: TimeoutResult) => void,
  gameRef: React.MutableRefObject<Chess>
) {
  const initialMs = Math.round(baseSec * 1000);
  const snapshotRef = useRef<ClockSnapshot>({
    whiteMs: initialMs,
    blackMs: initialMs,
    activeColor: null,
    lastTickPerfNow: null,
  });

  const [displayClocks, setDisplayClocks] = useState({
    whiteMs: initialMs,
    blackMs: initialMs,
    activeColor: null as ChessColor | null,
  });
  const onTimeoutRef = useRef(onTimeout);
  onTimeoutRef.current = onTimeout;

  const computeLive = useCallback((snap: ClockSnapshot, now: number) => {
    const elapsed =
      snap.activeColor && snap.lastTickPerfNow !== null
        ? Math.max(0, now - snap.lastTickPerfNow)
        : 0;
    return {
      whiteMs: snap.activeColor === "w" ? Math.max(0, snap.whiteMs - elapsed) : snap.whiteMs,
      blackMs: snap.activeColor === "b" ? Math.max(0, snap.blackMs - elapsed) : snap.blackMs,
      activeColor: snap.activeColor,
    };
  }, []);

  useEffect(() => {
    const id = window.setInterval(() => {
      const snap = snapshotRef.current;
      if (!snap.activeColor || snap.lastTickPerfNow === null) return;
      const live = computeLive(snap, performance.now());
      setDisplayClocks((prev) => {
        if (
          prev.activeColor === live.activeColor &&
          formatBlitzClock(prev.whiteMs) === formatBlitzClock(live.whiteMs) &&
          formatBlitzClock(prev.blackMs) === formatBlitzClock(live.blackMs) &&
          (prev.whiteMs < 20_000) === (live.whiteMs < 20_000) &&
          (prev.blackMs < 20_000) === (live.blackMs < 20_000)
        ) {
          return prev;
        }
        return live;
      });

      const flagged =
        snap.activeColor === "w" && live.whiteMs <= 0
          ? "w"
          : snap.activeColor === "b" && live.blackMs <= 0
            ? "b"
            : null;
      if (flagged) {
        snapshotRef.current = {
          whiteMs: live.whiteMs,
          blackMs: live.blackMs,
          activeColor: null,
          lastTickPerfNow: null,
        };
        const oppColor: ChessColor = flagged === "w" ? "b" : "w";
        const isDrawInsufficient = !hasSufficientMatingMaterial(gameRef.current, oppColor);
        onTimeoutRef.current({ flaggedColor: flagged, isDrawInsufficient });
      }
    }, 50);
    return () => window.clearInterval(id);
  }, [computeLive, gameRef]);

  const resetClock = useCallback((newBaseSec: number, startActiveColor: ChessColor | null = null) => {
    const ms = Math.round(newBaseSec * 1000);
    const now = startActiveColor ? performance.now() : null;
    snapshotRef.current = {
      whiteMs: ms,
      blackMs: ms,
      activeColor: startActiveColor,
      lastTickPerfNow: now,
    };
    setDisplayClocks({ whiteMs: ms, blackMs: ms, activeColor: startActiveColor });
  }, []);

  const stopClock = useCallback(() => {
    const snap = snapshotRef.current;
    const live = computeLive(snap, performance.now());
    snapshotRef.current = {
      whiteMs: live.whiteMs,
      blackMs: live.blackMs,
      activeColor: null,
      lastTickPerfNow: null,
    };
    setDisplayClocks({ whiteMs: live.whiteMs, blackMs: live.blackMs, activeColor: null });
  }, [computeLive]);

  const commitMoveClock = useCallback(
    (
      movedColor: ChessColor,
      nextColor: ChessColor | null,
      extraDeductionMs = 0
    ): { clkAfterMs: number; thinkMs: number; whiteMs: number; blackMs: number } => {
      const now = performance.now();
      const snap = snapshotRef.current;
      const wasActive = snap.activeColor === movedColor && snap.lastTickPerfNow !== null;
      const elapsed = wasActive ? Math.max(0, now - snap.lastTickPerfNow!) : 0;
      const thinkMs = Math.round(elapsed + extraDeductionMs);

      const baseBefore = movedColor === "w" ? snap.whiteMs : snap.blackMs;
      const clkAfter = Math.max(0, baseBefore - elapsed - extraDeductionMs);

      const whiteMs = movedColor === "w" ? clkAfter : snap.whiteMs;
      const blackMs = movedColor === "b" ? clkAfter : snap.blackMs;

      snapshotRef.current = {
        whiteMs,
        blackMs,
        activeColor: nextColor,
        lastTickPerfNow: nextColor ? now : null,
      };
      setDisplayClocks({ whiteMs, blackMs, activeColor: nextColor });
      return {
        clkAfterMs: Math.round(clkAfter),
        thinkMs,
        whiteMs: Math.round(whiteMs),
        blackMs: Math.round(blackMs),
      };
    },
    []
  );

  const restoreClockSnapshot = useCallback(
    (whiteMs: number, blackMs: number, activeColor: ChessColor | null) => {
      snapshotRef.current = {
        whiteMs,
        blackMs,
        activeColor,
        lastTickPerfNow: activeColor ? performance.now() : null,
      };
      setDisplayClocks({ whiteMs, blackMs, activeColor });
    },
    []
  );

  return {
    displayClocks,
    snapshotRef,
    resetClock,
    stopClock,
    commitMoveClock,
    restoreClockSnapshot,
  };
}
