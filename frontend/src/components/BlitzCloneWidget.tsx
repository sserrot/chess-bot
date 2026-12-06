import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type React from "react";
import { Chess, type PieceSymbol, type Square } from "chess.js";
import {
  Chessboard,
  type PieceDropHandlerArgs,
  type SquareHandlerArgs,
} from "react-chessboard";
import {
  formatBlitzClock,
  useBlitzClock,
  type ChessColor,
  type TimeoutResult,
} from "../hooks/useBlitzClock";
import { usePremove } from "../hooks/usePremove";
import { buildTimedPgn } from "../utils/pgnExport";
import { normalizeCastlingTarget } from "../utils/castling";
import { applyHumanOpeningFloorMs } from "../utils/openingPace";
import { createEngineClient } from "../engine/client";
import type { EloHistoryPoint, InitProgress, ModelInfo } from "../engine/types";
import { EloTimelineChart, formatYearMonth } from "./EloTimelineChart";

type Color = "white" | "black";
type CapturablePiece = Exclude<PieceSymbol, "k">;

const BLITZ_BASE_SEC = 180;
const SOURCE_REPO_URL = ((import.meta.env.VITE_SOURCE_URL as string | undefined) ?? "").trim();
const CLONE_NAME =
  ((import.meta.env.VITE_CLONE_NAME as string | undefined) ?? "").trim() || "Blitz Clone";

const PIECE_VALUES: Record<PieceSymbol, number> = {
  p: 1,
  n: 3,
  b: 3,
  r: 5,
  q: 9,
  k: 0,
};

const PIECE_ORDER: Record<CapturablePiece, number> = {
  q: 0,
  r: 1,
  b: 2,
  n: 3,
  p: 4,
};

const PIECE_GLYPHS: Record<CapturablePiece, string> = {
  q: "♛",
  r: "♜",
  b: "♝",
  n: "♞",
  p: "♟",
};

// Lightweight CSS wood-grain textures (zero runtime SVG filter cost)
const LIGHT_WOOD_SQUARE_STYLE: React.CSSProperties = {
  backgroundColor: "#e6d2b0",
  backgroundImage:
    "repeating-linear-gradient(177deg, rgba(138, 92, 50, 0.045) 0px, rgba(138, 92, 50, 0.045) 2px, transparent 2px, transparent 7px)",
};

const DARK_WOOD_SQUARE_STYLE: React.CSSProperties = {
  backgroundColor: "#855536",
  backgroundImage:
    "repeating-linear-gradient(177deg, rgba(36, 18, 8, 0.08) 0px, rgba(36, 18, 8, 0.08) 2px, transparent 2px, transparent 6px)",
};

const LIGHT_NOTATION_STYLE: React.CSSProperties = { color: "#6f4428", fontWeight: 700 };
const DARK_NOTATION_STYLE: React.CSSProperties = { color: "#f3e5cc", fontWeight: 700 };
const DROP_SQUARE_STYLE: React.CSSProperties = {
  boxShadow: "inset 0 0 1px 4px rgba(236, 208, 139, 0.78)",
};

const BOARD_STYLE: React.CSSProperties = {
  display: "grid",
  gridTemplateColumns: "repeat(8, 1fr)",
  gridTemplateRows: "repeat(8, 1fr)",
  width: "100%",
  height: "100%",
  aspectRatio: "1 / 1",
  overflow: "hidden",
  position: "relative",
};

// IMPORTANT: overflow must stay "visible" so react-chessboard pieces animate smoothly across square boundaries
const SQUARE_STYLE: React.CSSProperties = {
  aspectRatio: "1 / 1",
  width: "100%",
  height: "100%",
  padding: 0,
  margin: 0,
  border: "none",
  display: "flex",
  justifyContent: "center",
  alignItems: "center",
  position: "relative",
  overflow: "visible",
};

interface MemoBoardProps {
  fen: string;
  boardOrientation: Color;
  allowDragging: boolean;
  squareStyles: Record<string, React.CSSProperties>;
  onPieceDrop: (args: PieceDropHandlerArgs) => boolean;
  onSquareClick: (args: SquareHandlerArgs) => void;
  onSquareRightClick: (args: SquareHandlerArgs) => void;
}

// Isolated from 20Hz clock re-renders so piece dragging and slide animations never stutter
const MemoChessboard = memo(function MemoChessboard({
  fen,
  boardOrientation,
  allowDragging,
  squareStyles,
  onPieceDrop,
  onSquareClick,
  onSquareRightClick,
}: MemoBoardProps) {
  const options = useMemo(
    () => ({
      position: fen,
      boardOrientation,
      allowDragging,
      dragActivationDistance: 5,
      animationDurationInMs: 110,
      squareStyles,
      lightSquareStyle: LIGHT_WOOD_SQUARE_STYLE,
      darkSquareStyle: DARK_WOOD_SQUARE_STYLE,
      lightSquareNotationStyle: LIGHT_NOTATION_STYLE,
      darkSquareNotationStyle: DARK_NOTATION_STYLE,
      dropSquareStyle: DROP_SQUARE_STYLE,
      boardStyle: BOARD_STYLE,
      squareStyle: SQUARE_STYLE,
      onPieceDrop,
      onSquareClick,
      onSquareRightClick,
    }),
    [
      fen,
      boardOrientation,
      allowDragging,
      squareStyles,
      onPieceDrop,
      onSquareClick,
      onSquareRightClick,
    ]
  );

  return <Chessboard options={options} />;
});

function computeMaterialState(game: Chess) {
  const capturedByWhite: CapturablePiece[] = [];
  const capturedByBlack: CapturablePiece[] = [];

  for (const move of game.history({ verbose: true })) {
    if (!move.captured || move.captured === "k") continue;
    if (move.color === "w") {
      capturedByWhite.push(move.captured);
    } else {
      capturedByBlack.push(move.captured);
    }
  }

  capturedByWhite.sort((a, b) => PIECE_ORDER[a] - PIECE_ORDER[b]);
  capturedByBlack.sort((a, b) => PIECE_ORDER[a] - PIECE_ORDER[b]);

  let whitePoints = 0;
  let blackPoints = 0;
  for (const row of game.board()) {
    for (const sq of row) {
      if (!sq) continue;
      const val = PIECE_VALUES[sq.type];
      if (sq.color === "w") whitePoints += val;
      else blackPoints += val;
    }
  }

  return {
    capturedByWhite,
    capturedByBlack,
    whiteDiff: whitePoints - blackPoints,
    blackDiff: blackPoints - whitePoints,
  };
}

function findCheckedKingSquare(game: Chess): string | null {
  if (!game.inCheck()) return null;
  const turn = game.turn();
  for (const row of game.board()) {
    for (const sq of row) {
      if (sq && sq.type === "k" && sq.color === turn) {
        return sq.square;
      }
    }
  }
  return null;
}

function MaterialBadge({ diff }: { diff: number }) {
  const color = diff > 0 ? "#a9cf99" : diff < 0 ? "#f29d96" : "#9c8a74";
  const bg =
    diff > 0
      ? "rgba(142, 179, 128, 0.16)"
      : diff < 0
        ? "rgba(224, 108, 101, 0.16)"
        : "rgba(176, 158, 136, 0.12)";
  return (
    <span className="material-badge" style={{ color, background: bg }}>
      {diff > 0 ? `+${diff}` : `${diff}`}
    </span>
  );
}

const PlayerRibbon = memo(function PlayerRibbon({
  label,
  elo,
  eloLabel,
  captured,
  capturedPieceColor,
  diff,
  isActive,
  isThinking,
}: {
  label: string;
  elo?: number;
  eloLabel?: string;
  captured: CapturablePiece[];
  capturedPieceColor: ChessColor;
  diff: number;
  isActive: boolean;
  isThinking: boolean;
}) {
  return (
    <div className={`player-ribbon${isActive ? " active" : ""}${isThinking ? " thinking" : ""}`}>
      <div className="player-identity">
        <span className="turn-pip" aria-hidden="true" />
        <span className="player-name">{label}</span>
        {elo !== undefined && (
          <span
            className="elo-chip"
            title={eloLabel ?? "Bot rating (blitz)"}
            aria-label={`${eloLabel ?? "Bot rating (blitz)"}: ${elo}`}
          >
            {eloLabel ? (
              <>
                <span className="elo-chip-full">{eloLabel}: </span>
                <span>{elo}</span>
                <span className="elo-chip-short"> blitz</span>
              </>
            ) : (
              elo
            )}
          </span>
        )}
        {isThinking && <span className="thinking-tag">thinking…</span>}
        {captured.length > 0 && (
          <span
            className={`captured-strip ${capturedPieceColor === "w" ? "light-pieces" : "dark-pieces"}`}
          >
            {captured.map((p, idx) => (
              <span key={`${p}-${idx}`}>{PIECE_GLYPHS[p]}</span>
            ))}
          </span>
        )}
      </div>
      <MaterialBadge diff={diff} />
    </div>
  );
});

const PhysicalTwinClock = memo(function PhysicalTwinClock({
  whiteLabel,
  blackLabel,
  whiteMs,
  blackMs,
  activeColor,
}: {
  whiteLabel: string;
  blackLabel: string;
  whiteMs: number;
  blackMs: number;
  activeColor: ChessColor | null;
}) {
  const whiteActive = activeColor === "w";
  const blackActive = activeColor === "b";
  const whiteLow = whiteActive && whiteMs < 20_000;
  const blackLow = blackActive && blackMs < 20_000;

  return (
    <div className="twin-clock-wrap" aria-label="Blitz twin chess clock">
      <div className="clock-plungers" aria-hidden="true">
        <div className={`clock-plunger${whiteActive ? "" : " pressed"}`} />
        <div className={`clock-plunger${blackActive ? "" : " pressed"}`} />
      </div>
      <div className="twin-clock-housing">
        <div className="twin-clock-plate">
          <span>Chronometer</span>
          <span className="brass-badge">3+0 Blitz</span>
        </div>
        <div className="twin-clock-screens">
          <div className={`clock-lcd${whiteActive ? " active" : ""}${whiteLow ? " low-time" : ""}`}>
            <div className="clock-lcd-label">
              {whiteActive && <span style={{ color: whiteLow ? "#991b1b" : "#3f6212" }}>●</span>}
              <span>{whiteLabel}</span>
            </div>
            <div className="clock-lcd-digits">{formatBlitzClock(whiteMs)}</div>
          </div>
          <div className={`clock-lcd${blackActive ? " active" : ""}${blackLow ? " low-time" : ""}`}>
            <div className="clock-lcd-label">
              {blackActive && <span style={{ color: blackLow ? "#991b1b" : "#3f6212" }}>●</span>}
              <span>{blackLabel}</span>
            </div>
            <div className="clock-lcd-digits">{formatBlitzClock(blackMs)}</div>
          </div>
        </div>
      </div>
    </div>
  );
});

function buildGameFromUci(uciMoves: string[]): Chess {
  const chess = new Chess();
  for (const uci of uciMoves) {
    chess.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length === 5 ? uci[4] : undefined,
    });
  }
  return chess;
}

export interface BlitzCloneWidgetProps {
  embedded?: boolean;
  onToggleStandalone?: () => void;
}

export function BlitzCloneWidget({
  embedded = false,
  onToggleStandalone,
}: BlitzCloneWidgetProps) {
  const engineClient = useMemo(() => createEngineClient(), []);

  const [engineReady, setEngineReady] = useState(false);
  const [initProgress, setInitProgress] = useState<InitProgress | null>({
    phase: "manifest",
    loadedBytes: 0,
    totalBytes: 0,
    message: "Loading model...",
  });

  const [uciMoves, setUciMoves] = useState<string[]>([]);
  const [clockHistoryMs, setClockHistoryMs] = useState<number[]>([]);
  const [playerColor, setPlayerColor] = useState<Color>("white");

  // Profile-calibrated engine defaults (val-fitted T=1.03, top_p=0.95)
  const [selfElo, setSelfElo] = useState(1650);
  const [oppoElo, setOppoElo] = useState(1650);
  const [temperature, setTemperature] = useState(1.03);
  const [topP, setTopP] = useState(0.95);
  const [eloHistory, setEloHistory] = useState<EloHistoryPoint[]>([]);
  const [selectedEraIdx, setSelectedEraIdx] = useState<number | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);

  const [timeoutResult, setTimeoutResult] = useState<TimeoutResult | null>(null);
  const [resignedBy, setResignedBy] = useState<ChessColor | null>(null);
  const [confirmingResign, setConfirmingResign] = useState(false);
  const [overlayDismissed, setOverlayDismissed] = useState(false);
  const [lastBotThinkMs, setLastBotThinkMs] = useState<number>(0);
  const [lastPlayerThinkMs, setLastPlayerThinkMs] = useState<number>(0);
  const [copyMsg, setCopyMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const game = useMemo(() => buildGameFromUci(uciMoves), [uciMoves]);
  const gameFlags = useMemo(() => {
    const isGameOver = game.isGameOver();
    const isCheckmate = isGameOver && game.isCheckmate();
    const isDraw = isGameOver && !isCheckmate && game.isDraw();
    return {
      fen: game.fen(),
      turn: game.turn(),
      isGameOver,
      isCheckmate,
      isDraw,
      isCheck: game.isCheck(),
      isStalemate: isDraw && game.isStalemate(),
      isThreefold: isDraw && game.isThreefoldRepetition(),
      isInsufficient: isDraw && game.isInsufficientMaterial(),
      checkedKingSquare: findCheckedKingSquare(game),
    };
  }, [game]);
  const sanHistory = useMemo(() => game.history(), [game]);
  const fen = gameFlags.fen;
  const gameRef = useRef(game);
  gameRef.current = game;

  const botTimerRef = useRef<number | null>(null);
  const clockTimelineSnapshotsRef = useRef<{ whiteMs: number; blackMs: number }[]>([]);
  const clockHistoryMsRef = useRef<number[]>(clockHistoryMs);
  clockHistoryMsRef.current = clockHistoryMs;
  const movesScrollRef = useRef<HTMLDivElement | null>(null);

  const playerTurn: ChessColor = playerColor === "white" ? "w" : "b";
  const botTurn: ChessColor = playerTurn === "w" ? "b" : "w";
  const isPlayerTurn = gameFlags.turn === playerTurn;
  const isGameEnded = gameFlags.isGameOver || timeoutResult !== null || resignedBy !== null;
  const isBotWaiting = engineReady && !isGameEnded && !isPlayerTurn && !error;

  const {
    premove,
    selectedSquare,
    setSelectedSquare,
    queuePremove,
    clearPremove,
    premoveSquareStyles,
  } = usePremove();
  const premoveRef = useRef(premove);
  premoveRef.current = premove;
  const selectedSquareRef = useRef(selectedSquare);
  selectedSquareRef.current = selectedSquare;

  const cancelBotTimer = useCallback(() => {
    if (botTimerRef.current !== null) {
      window.clearTimeout(botTimerRef.current);
      botTimerRef.current = null;
    }
  }, []);

  const handleTimeout = useCallback(
    (res: TimeoutResult) => {
      cancelBotTimer();
      clearPremove();
      setTimeoutResult(res);
    },
    [cancelBotTimer, clearPremove]
  );

  const {
    displayClocks,
    snapshotRef,
    resetClock,
    stopClock,
    commitMoveClock,
    restoreClockSnapshot,
  } = useBlitzClock(BLITZ_BASE_SEC, handleTimeout, gameRef);

  const settingsRef = useRef({
    selfElo,
    oppoElo,
    temperature,
    topP,
    lastBotThinkMs,
    lastPlayerThinkMs,
  });
  settingsRef.current = {
    selfElo,
    oppoElo,
    temperature,
    topP,
    lastBotThinkMs,
    lastPlayerThinkMs,
  };

  const startInit = useCallback(() => {
    setError(null);
    setEngineReady(false);
    setInitProgress({
      phase: "manifest",
      loadedBytes: 0,
      totalBytes: 0,
      message: "Loading model...",
    });
    let active = true;
    engineClient
      .init((prog) => {
        if (active) setInitProgress(prog);
      })
      .then((prof) => {
        if (!active) return;
        const hist = prof.elo_history ?? [];
        setEloHistory(hist);
        if (hist.length > 0) {
          const latestIdx = hist.length - 1;
          setSelectedEraIdx(latestIdx);
          setSelfElo(hist[latestIdx].elo);
          setOppoElo(hist[latestIdx].elo);
        } else {
          setSelectedEraIdx(null);
          setSelfElo(prof.default_elo);
          setOppoElo(prof.default_elo);
        }
        if (prof.default_temperature !== undefined) {
          setTemperature(prof.default_temperature);
        }
        if (prof.default_top_p !== undefined) {
          setTopP(prof.default_top_p);
        }
        setModelInfo(engineClient.getModelInfo());
        setEngineReady(true);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to initialize chess engine");
      });
    return () => {
      active = false;
    };
  }, [engineClient]);

  useEffect(() => startInit(), [startInit]);

  useEffect(() => {
    if (typeof document !== "undefined" && !embedded) {
      document.title = `${CLONE_NAME} — 3+0 Blitz Chess`;
    }
  }, [embedded]);

  useEffect(() => {
    if (!isGameEnded) {
      setOverlayDismissed(false);
    } else {
      setConfirmingResign(false);
    }
  }, [isGameEnded]);

  useEffect(() => {
    if (!confirmingResign) return;
    const id = window.setTimeout(() => setConfirmingResign(false), 5000);
    return () => window.clearTimeout(id);
  }, [confirmingResign]);

  useEffect(() => {
    setConfirmingResign(false);
  }, [uciMoves.length]);

  useEffect(() => {
    if (gameFlags.isGameOver) {
      stopClock();
      clearPremove();
      cancelBotTimer();
    }
  }, [gameFlags.isGameOver, stopClock, clearPremove, cancelBotTimer]);

  useEffect(() => {
    const el = movesScrollRef.current;
    if (el) {
      el.scrollTop = el.scrollHeight;
    }
  }, [uciMoves.length]);

  const executePlayerMove = useCallback(
    (
      from: string,
      to: string,
      promotion = "q",
      isPremoveExec = false
    ): { ok: boolean; wasKingOntoRook: boolean } => {
      if (!engineReady) return { ok: false, wasKingOntoRook: false };
      const probe = new Chess(gameRef.current.fen());
      const norm = normalizeCastlingTarget(probe, from, to);
      try {
        const move = probe.move({ from: norm.from, to: norm.to, promotion });
        const uci = `${move.from}${move.to}${move.promotion ?? ""}`;
        const nextActive: ChessColor | null = probe.isGameOver() ? null : botTurn;
        const deduction = isPremoveExec ? 100 : 0;
        const clkInfo = commitMoveClock(playerTurn, nextActive, deduction);
        clockTimelineSnapshotsRef.current.push({
          whiteMs: clkInfo.whiteMs,
          blackMs: clkInfo.blackMs,
        });
        setLastPlayerThinkMs(clkInfo.thinkMs);
        setClockHistoryMs((prev) => [...prev, clkInfo.clkAfterMs]);
        setUciMoves((prev) => [...prev, uci]);
        return { ok: true, wasKingOntoRook: norm.wasKingOntoRook };
      } catch {
        return { ok: false, wasKingOntoRook: false };
      }
    },
    [botTurn, commitMoveClock, engineReady, playerTurn]
  );

  useEffect(() => {
    if (!engineReady || isGameEnded || isPlayerTurn) return;

    const controller = new AbortController();
    const reqStartPerf = performance.now();
    const {
      selfElo: sElo,
      oppoElo: oElo,
      temperature: temp,
      topP: p,
      lastBotThinkMs: prevBotMs,
      lastPlayerThinkMs: prevPlayerMs,
    } = settingsRef.current;

    const snap = snapshotRef.current;
    const botClkMs = botTurn === "w" ? snap.whiteMs : snap.blackMs;
    const playerClkMs = playerTurn === "w" ? snap.whiteMs : snap.blackMs;

    setError((prev) => (prev === null ? prev : null));

    engineClient
      .requestMove(
        {
          moves: uciMoves,
          bot_clock_ms: Math.round(botClkMs),
          player_clock_ms: Math.round(playerClkMs),
          base_sec: BLITZ_BASE_SEC,
          inc_sec: 0,
          bot_prev_think_ms: prevBotMs,
          player_prev_think_ms: prevPlayerMs,
          self_elo: sElo,
          oppo_elo: oElo,
          temperature: temp,
          top_p: p,
          time_trouble_scaling: true,
          allow_bot_resign: true,
          allow_bot_flagging: true,
        },
        controller.signal
      )
      .then((data) => {
        if (controller.signal.aborted) return;

        if (data.resigned) {
          const delayMs = Math.max(250, data.think_time_ms - (performance.now() - reqStartPerf));
          cancelBotTimer();
          botTimerRef.current = window.setTimeout(() => {
            botTimerRef.current = null;
            if (controller.signal.aborted) return;
            clearPremove();
            stopClock();
            setResignedBy(botTurn);
          }, delayMs);
          return;
        }

        if (!data.move) {
          return;
        }

        const elapsedMs = performance.now() - reqStartPerf;
        const rawRemainingDelay = Math.max(0, data.think_time_ms - elapsedMs);
        const remainingDelay = applyHumanOpeningFloorMs(
          uciMoves.length,
          rawRemainingDelay,
          botClkMs
        );

        cancelBotTimer();
        botTimerRef.current = window.setTimeout(() => {
          botTimerRef.current = null;
          if (controller.signal.aborted) return;

          const probe = new Chess(gameRef.current.fen());
          const botMove = data.move!;
          probe.move({
            from: botMove.slice(0, 2),
            to: botMove.slice(2, 4),
            promotion: botMove.length === 5 ? botMove[4] : undefined,
          });

          const nextAfterBot: ChessColor | null = probe.isGameOver() ? null : playerTurn;
          const botClkInfo = commitMoveClock(botTurn, nextAfterBot, 0);
          clockTimelineSnapshotsRef.current.push({
            whiteMs: botClkInfo.whiteMs,
            blackMs: botClkInfo.blackMs,
          });
          setLastBotThinkMs(botClkInfo.thinkMs);

          const nextUciMoves = [...uciMoves, botMove];
          const nextClockHistory = [...clockHistoryMsRef.current, botClkInfo.clkAfterMs];

          const queued = premoveRef.current;
          if (queued && !probe.isGameOver()) {
            let premoveWorked = false;
            try {
              const normPm = normalizeCastlingTarget(probe, queued.from, queued.to);
              const pmObj = probe.move({
                from: normPm.from,
                to: normPm.to,
                promotion: queued.promotion ?? "q",
              });
              const pmUci = `${pmObj.from}${pmObj.to}${pmObj.promotion ?? ""}`;
              const nextAfterPm: ChessColor | null = probe.isGameOver() ? null : botTurn;
              const pmClkInfo = commitMoveClock(playerTurn, nextAfterPm, 100);
              clockTimelineSnapshotsRef.current.push({
                whiteMs: pmClkInfo.whiteMs,
                blackMs: pmClkInfo.blackMs,
              });
              setLastPlayerThinkMs(pmClkInfo.thinkMs);
              nextUciMoves.push(pmUci);
              nextClockHistory.push(pmClkInfo.clkAfterMs);
              premoveWorked = true;
            } catch {
              premoveWorked = false;
            }
            clearPremove();
            if (premoveWorked) {
              setClockHistoryMs(nextClockHistory);
              setUciMoves(nextUciMoves);
              return;
            }
          }

          setClockHistoryMs(nextClockHistory);
          setUciMoves(nextUciMoves);
        }, remainingDelay);
      })
      .catch((err) => {
        if (err.name !== "AbortError") {
          setError(err.message || "Failed to evaluate bot move");
        }
      });

    return () => {
      controller.abort();
      cancelBotTimer();
    };
  }, [
    engineReady,
    engineClient,
    uciMoves,
    isPlayerTurn,
    isGameEnded,
    botTurn,
    playerTurn,
    snapshotRef,
    commitMoveClock,
    cancelBotTimer,
    clearPremove,
    stopClock,
  ]);

  const interactionRef = useRef({
    engineReady,
    isGameEnded,
    isPlayerTurn,
    playerTurn,
    executePlayerMove,
  });
  interactionRef.current = {
    engineReady,
    isGameEnded,
    isPlayerTurn,
    playerTurn,
    executePlayerMove,
  };

  const onPieceDrop = useCallback(
    ({ sourceSquare, targetSquare }: PieceDropHandlerArgs): boolean => {
      const { engineReady: ready, isGameEnded: ended, isPlayerTurn: myTurn, executePlayerMove: play } =
        interactionRef.current;
      if (!ready || !targetSquare || ended) return false;
      setSelectedSquare(null);
      if (myTurn) {
        const res = play(sourceSquare, targetSquare, "q", false);
        // Returning false when king-onto-rook was remapped prevents react-chessboard
        // from briefly rendering the king on the rook square before animating to g1/c1.
        return res.ok && !res.wasKingOntoRook;
      }
      return queuePremove(sourceSquare, targetSquare, "q");
    },
    [queuePremove, setSelectedSquare]
  );

  const onSquareClick = useCallback(
    ({ square, piece }: SquareHandlerArgs) => {
      const {
        engineReady: ready,
        isGameEnded: ended,
        isPlayerTurn: myTurn,
        playerTurn: myColor,
        executePlayerMove: play,
      } = interactionRef.current;
      if (!ready || ended) return;
      const curSelected = selectedSquareRef.current;
      if (myTurn) {
        if (curSelected && curSelected !== square) {
          if (play(curSelected, square, "q", false).ok) {
            setSelectedSquare(null);
            return;
          }
        }
        if (piece && piece.pieceType.startsWith(myColor)) {
          setSelectedSquare(curSelected === square ? null : square);
        } else {
          setSelectedSquare(null);
        }
      } else {
        if (curSelected && curSelected !== square) {
          queuePremove(curSelected, square, "q");
          return;
        }
        if (premoveRef.current) {
          clearPremove();
        }
        if (piece && piece.pieceType.startsWith(myColor)) {
          setSelectedSquare(square);
        } else {
          setSelectedSquare(null);
        }
      }
    },
    [clearPremove, queuePremove, setSelectedSquare]
  );

  const onSquareRightClick = useCallback(() => {
    clearPremove();
  }, [clearPremove]);

  function startNewGame(color: Color) {
    if (!engineReady) return;
    cancelBotTimer();
    clearPremove();
    setError(null);
    setTimeoutResult(null);
    setResignedBy(null);
    setConfirmingResign(false);
    setOverlayDismissed(false);
    setLastBotThinkMs(0);
    setLastPlayerThinkMs(0);
    clockTimelineSnapshotsRef.current = [];
    setClockHistoryMs([]);
    setPlayerColor(color);
    setUciMoves([]);
    resetClock(BLITZ_BASE_SEC, color === "black" ? "w" : null);
  }

  function handleUndo() {
    if (!engineReady || isBotWaiting || uciMoves.length === 0 || timeoutResult || resignedBy) return;
    clearPremove();
    const pliesToRemove = isPlayerTurn && uciMoves.length >= 2 ? 2 : 1;
    const nextLen = uciMoves.length - pliesToRemove;
    clockTimelineSnapshotsRef.current = clockTimelineSnapshotsRef.current.slice(0, nextLen);
    const lastSnap = clockTimelineSnapshotsRef.current[nextLen - 1];
    const initMs = Math.round(BLITZ_BASE_SEC * 1000);
    const wMs = lastSnap ? lastSnap.whiteMs : initMs;
    const bMs = lastSnap ? lastSnap.blackMs : initMs;
    const nextTurn: ChessColor | null = nextLen === 0 && playerColor === "white" ? null : playerTurn;
    restoreClockSnapshot(wMs, bMs, nextTurn);
    setClockHistoryMs((prev) => prev.slice(0, nextLen));
    setUciMoves((prev) => prev.slice(0, nextLen));
  }

  function handleResignClick() {
    if (isGameEnded || uciMoves.length === 0) return;
    if (!confirmingResign) {
      setConfirmingResign(true);
      return;
    }
    cancelBotTimer();
    clearPremove();
    stopClock();
    setConfirmingResign(false);
    setResignedBy(playerTurn);
  }

  const pgnResult = useMemo(() => {
    if (resignedBy) return resignedBy === "w" ? "0-1" : "1-0";
    if (timeoutResult) {
      if (timeoutResult.isDrawInsufficient) return "1/2-1/2";
      return timeoutResult.flaggedColor === "w" ? "0-1" : "1-0";
    }
    if (gameFlags.isCheckmate) return gameFlags.turn === "w" ? "0-1" : "1-0";
    if (gameFlags.isDraw) return "1/2-1/2";
    return "*";
  }, [gameFlags.isCheckmate, gameFlags.isDraw, gameFlags.turn, resignedBy, timeoutResult]);

  function handleCopyPgn() {
    const pgn = buildTimedPgn({
      uciMoves,
      clockHistoryMs,
      whiteName: playerColor === "white" ? "You" : CLONE_NAME,
      blackName: playerColor === "black" ? "You" : CLONE_NAME,
      result: pgnResult,
      eventName: CLONE_NAME,
    });
    navigator.clipboard.writeText(pgn).then(() => {
      setCopyMsg("Copied timed PGN!");
      window.setTimeout(() => setCopyMsg(null), 2000);
    });
  }

  function handleDownloadPgn() {
    const pgn = buildTimedPgn({
      uciMoves,
      clockHistoryMs,
      whiteName: playerColor === "white" ? "You" : CLONE_NAME,
      blackName: playerColor === "black" ? "You" : CLONE_NAME,
      result: pgnResult,
      eventName: CLONE_NAME,
    });
    const blob = new Blob([pgn], { type: "application/x-chess-pgn" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "blitz_clone_game.pgn";
    a.click();
    URL.revokeObjectURL(url);
  }

  const gameOverBanner = useMemo(() => {
    if (!isGameEnded) return null;
    const playerSideLabel = playerColor === "white" ? "White" : "Black";
    if (resignedBy) {
      if (resignedBy === botTurn) {
        return {
          badge: pgnResult,
          title: `${CLONE_NAME} Resigned`,
          subtitle: `You win as ${playerSideLabel}`,
          outcome: "win" as const,
        };
      }
      return {
        badge: pgnResult,
        title: "You Resigned",
        subtitle: `${CLONE_NAME} wins`,
        outcome: "loss" as const,
      };
    }
    if (timeoutResult) {
      if (timeoutResult.isDrawInsufficient) {
        return {
          badge: "½-½",
          title: "Draw on Time",
          subtitle: "Timeout vs. insufficient material",
          outcome: "draw" as const,
        };
      }
      if (timeoutResult.flaggedColor === botTurn) {
        return {
          badge: pgnResult,
          title: `${CLONE_NAME} Flagged`,
          subtitle: "You win on time",
          outcome: "win" as const,
        };
      }
      return {
        badge: pgnResult,
        title: "Time Expired",
        subtitle: `${CLONE_NAME} wins on time`,
        outcome: "loss" as const,
      };
    }
    if (gameFlags.isCheckmate) {
      const playerWon = gameFlags.turn === botTurn;
      return {
        badge: pgnResult,
        title: playerWon ? "Checkmate — You Win" : "Checkmate",
        subtitle: playerWon ? `Victory as ${playerSideLabel}` : `${CLONE_NAME} wins`,
        outcome: playerWon ? ("win" as const) : ("loss" as const),
      };
    }
    if (gameFlags.isDraw) {
      const reason = gameFlags.isStalemate
        ? "Stalemate"
        : gameFlags.isThreefold
          ? "Threefold Repetition"
          : gameFlags.isInsufficient
            ? "Insufficient Material"
            : "Draw";
      return {
        badge: "½-½",
        title: reason,
        subtitle: "Game drawn",
        outcome: "draw" as const,
      };
    }
    return null;
  }, [botTurn, gameFlags, isGameEnded, pgnResult, playerColor, resignedBy, timeoutResult]);

  const statusText = (() => {
    if (!engineReady) {
      if (error) return "Failed to load model";
      if (initProgress?.phase === "model" && initProgress.totalBytes > 0) {
        const loadedMb = (initProgress.loadedBytes / (1024 * 1024)).toFixed(1);
        const totalMb = (initProgress.totalBytes / (1024 * 1024)).toFixed(1);
        return `Loading model... ${loadedMb} / ${totalMb} MB`;
      }
      return initProgress?.message ?? "Warming up...";
    }
    if (resignedBy) {
      if (resignedBy === botTurn) {
        return `${CLONE_NAME} resigned — You win (${botTurn === "w" ? "Black" : "White"})`;
      }
      return `You resigned — ${resignedBy === "w" ? "Black" : "White"} wins`;
    }
    if (timeoutResult) {
      if (timeoutResult.isDrawInsufficient) return "Draw — Timeout vs Insufficient Material";
      return `${timeoutResult.flaggedColor === "w" ? "White" : "Black"} flagged — ${timeoutResult.flaggedColor === "w" ? "Black" : "White"} wins`;
    }
    if (gameFlags.isCheckmate) {
      return `Checkmate — ${gameFlags.turn === "w" ? "Black" : "White"} wins`;
    }
    if (gameFlags.isDraw) return "Draw";
    if (isBotWaiting) return premove ? "Clone thinking… (premove queued)" : "Clone is thinking…";
    return `${gameFlags.turn === "w" ? "White" : "Black"} to move${gameFlags.isCheck ? " (Check)" : ""}`;
  })();

  const loadingPct =
    initProgress && initProgress.totalBytes > 0
      ? Math.min(100, Math.round((initProgress.loadedBytes / initProgress.totalBytes) * 100))
      : 0;

  const material = useMemo(() => computeMaterialState(game), [game]);

  const mergedSquareStyles = useMemo<Record<string, React.CSSProperties>>(() => {
    const styles: Record<string, React.CSSProperties> = {};
    if (uciMoves.length > 0) {
      const last = uciMoves[uciMoves.length - 1];
      const fromSq = last.slice(0, 2);
      const toSq = last.slice(2, 4);
      styles[fromSq] = { backgroundColor: "rgba(232, 198, 102, 0.44)" };
      styles[toSq] = { backgroundColor: "rgba(232, 198, 102, 0.56)" };
    }
    if (gameFlags.checkedKingSquare) {
      styles[gameFlags.checkedKingSquare] = {
        background:
          "radial-gradient(circle, rgba(220, 38, 38, 0.72) 0%, rgba(153, 27, 27, 0.35) 68%, transparent 100%)",
      };
    }
    if (isPlayerTurn && selectedSquare && !isGameEnded) {
      const legalTargets = game.moves({ square: selectedSquare as Square, verbose: true });
      for (const m of legalTargets) {
        const isCapture = Boolean(m.captured);
        styles[m.to] = {
          ...(styles[m.to] ?? {}),
          background: isCapture
            ? "radial-gradient(circle, transparent 74%, rgba(16, 12, 8, 0.34) 76%)"
            : "radial-gradient(circle, rgba(16, 12, 8, 0.28) 21%, transparent 23%)",
        };
        if (m.flags.includes("k") || m.flags.includes("q")) {
          const rookSq =
            m.color === "w"
              ? m.flags.includes("k")
                ? "h1"
                : "a1"
              : m.flags.includes("k")
                ? "h8"
                : "a8";
          styles[rookSq] = {
            ...(styles[rookSq] ?? {}),
            background: "radial-gradient(circle, transparent 74%, rgba(16, 12, 8, 0.30) 76%)",
          };
        }
      }
    }
    return { ...styles, ...premoveSquareStyles };
  }, [game, gameFlags.checkedKingSquare, isGameEnded, isPlayerTurn, premoveSquareStyles, selectedSquare, uciMoves]);

  const handleSelectEraIndex = useCallback(
    (idx: number) => {
      const pt = eloHistory[idx];
      if (!pt) return;
      setSelectedEraIdx(idx);
      setSelfElo(pt.elo);
      setOppoElo(pt.elo);
    },
    [eloHistory]
  );

  const activeEra =
    selectedEraIdx !== null && eloHistory[selectedEraIdx] ? eloHistory[selectedEraIdx] : null;
  const isHistoricalEra =
    activeEra !== null && selectedEraIdx !== null && selectedEraIdx < eloHistory.length - 1;
  const cloneBaseLabel = isHistoricalEra
    ? `${CLONE_NAME} · ${formatYearMonth(activeEra.ym)}`
    : CLONE_NAME;

  const topIsWhite = playerColor === "black";
  const topBarProps = topIsWhite
    ? {
        label: `${cloneBaseLabel} (White)`,
        elo: selfElo,
        eloLabel: "Bot rating (blitz)",
        captured: material.capturedByWhite,
        capturedPieceColor: "b" as const,
        diff: material.whiteDiff,
        isActive: !isGameEnded && gameFlags.turn === "w",
        isThinking: isBotWaiting,
      }
    : {
        label: `${cloneBaseLabel} (Black)`,
        elo: selfElo,
        eloLabel: "Bot rating (blitz)",
        captured: material.capturedByBlack,
        capturedPieceColor: "w" as const,
        diff: material.blackDiff,
        isActive: !isGameEnded && gameFlags.turn === "b",
        isThinking: isBotWaiting,
      };

  const bottomBarProps = topIsWhite
    ? {
        label: "You (Black)",
        captured: material.capturedByBlack,
        capturedPieceColor: "w" as const,
        diff: material.blackDiff,
        isActive: !isGameEnded && gameFlags.turn === "b",
        isThinking: false,
      }
    : {
        label: "You (White)",
        captured: material.capturedByWhite,
        capturedPieceColor: "b" as const,
        diff: material.whiteDiff,
        isActive: !isGameEnded && gameFlags.turn === "w",
        isThinking: false,
      };

  const totalMoveRows = Math.ceil(sanHistory.length / 2);

  return (
    <div
      id="play-board"
      className={embedded ? "embedded-board-shell" : "vienna-shell"}
    >
      <div className={embedded ? "embedded-board-bar" : "vienna-header"}>
        <div className="vienna-brand">
          <div className="vienna-emblem" aria-hidden="true">
            ♞
          </div>
          <div>
            {embedded ? (
              <div className="vienna-title">{CLONE_NAME}</div>
            ) : (
              <h1 className="vienna-title">{CLONE_NAME}</h1>
            )}
          </div>
        </div>

        <div className="vienna-header-actions">
          <span
            className={`status-indicator${engineReady ? " ready" : ""}`}
            role="status"
            aria-label={engineReady ? "Status: Ready" : "Status: Loading"}
            title={engineReady ? "Ready" : "Loading"}
          >
            <span className="status-dot" aria-hidden="true" />
          </span>
          <button
            type="button"
            className="btn btn-brass"
            onClick={() => startNewGame("white")}
            disabled={!engineReady}
          >
            Play White
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => startNewGame("black")}
            disabled={!engineReady}
          >
            Play Black
          </button>
          {onToggleStandalone && (
            <button
              type="button"
              className="btn btn-ghost"
              onClick={onToggleStandalone}
              title={embedded ? "Open distraction-free board view" : "Back to the full article"}
            >
              {embedded ? "Board only ⤢" : "← Read the post"}
            </button>
          )}
        </div>
      </div>

      <div className="app-layout">
        {/* Left: Board & Ribbons */}
        <div className="board-column">
          {!engineReady && (
            <div className="loading-banner">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span style={{ fontSize: 13, fontWeight: 600, color: error ? "#f29d96" : "#ecd08b" }}>
                  {statusText}
                </span>
                {error && (
                  <button type="button" className="btn btn-sm" onClick={() => startInit()}>
                    Retry
                  </button>
                )}
              </div>
              <div className="loading-track">
                <div
                  className="loading-fill"
                  style={{
                    width: `${initProgress?.phase === "session" || initProgress?.phase === "warmup" ? 100 : loadingPct}%`,
                    background: error ? "#e06c65" : undefined,
                  }}
                />
              </div>
            </div>
          )}

          <PlayerRibbon {...topBarProps} />

          <div className="wood-board-frame">
            <div className="wood-board-inlay">
              <MemoChessboard
                fen={fen}
                boardOrientation={playerColor}
                allowDragging={engineReady && !isGameEnded}
                squareStyles={mergedSquareStyles}
                onPieceDrop={onPieceDrop}
                onSquareClick={onSquareClick}
                onSquareRightClick={onSquareRightClick}
              />
              {gameOverBanner && !overlayDismissed && (
                <div
                  className="board-result-overlay"
                  role="dialog"
                  aria-live="assertive"
                  aria-label={gameOverBanner.title}
                  onClick={() => setOverlayDismissed(true)}
                >
                  <div
                    className={`board-result-card outcome-${gameOverBanner.outcome}`}
                    onClick={(e) => e.stopPropagation()}
                  >
                    <button
                      type="button"
                      className="board-result-close"
                      aria-label="Dismiss result overlay"
                      onClick={() => setOverlayDismissed(true)}
                    >
                      ×
                    </button>
                    <div className="board-result-badge">{gameOverBanner.badge}</div>
                    <h2 className="board-result-title">{gameOverBanner.title}</h2>
                    <p className="board-result-subtitle">{gameOverBanner.subtitle}</p>
                    <div className="board-result-actions">
                      <button
                        type="button"
                        className="btn btn-brass btn-sm"
                        onClick={() => startNewGame(playerColor)}
                      >
                        Play Again
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm"
                        onClick={() =>
                          startNewGame(playerColor === "white" ? "black" : "white")
                        }
                      >
                        Switch Sides
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          <PlayerRibbon {...bottomBarProps} />

          <div className="board-footer-bar">
            <span className="status-readout">{statusText}</span>
            <div style={{ display: "flex", gap: 8, flexShrink: 0 }}>
              {confirmingResign ? (
                <>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setConfirmingResign(false)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={handleResignClick}
                    aria-label="Confirm resignation"
                  >
                    Confirm Resign
                  </button>
                </>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={handleUndo}
                    disabled={!engineReady || isBotWaiting || uciMoves.length === 0 || isGameEnded}
                  >
                    ↩ Undo
                  </button>
                  <button
                    type="button"
                    className="btn btn-sm btn-danger"
                    onClick={handleResignClick}
                    disabled={!engineReady || isGameEnded || uciMoves.length === 0}
                  >
                    ⚑ Resign
                  </button>
                </>
              )}
            </div>
          </div>

          {error && <p style={{ color: "#f29d96", fontSize: 13, margin: 0 }}>{error}</p>}
        </div>

        {/* Right: Physical Twin Blitz Clock + Play Me Over Time Scrubber + Scoresheet */}
        <div className="side-column">
          <PhysicalTwinClock
            whiteLabel={playerColor === "white" ? "You (W)" : "Clone (W)"}
            blackLabel={playerColor === "black" ? "You (B)" : "Clone (B)"}
            whiteMs={displayClocks.whiteMs}
            blackMs={displayClocks.blackMs}
            activeColor={displayClocks.activeColor}
          />

          {eloHistory.length >= 2 && selectedEraIdx !== null && (
            <EloTimelineChart
              history={eloHistory}
              selectedIndex={selectedEraIdx}
              onSelectIndex={handleSelectEraIndex}
              disabled={!engineReady}
            />
          )}

          <div className="espresso-card scoresheet-card">
            <div className="scoresheet-header">
              <div className="scoresheet-header-left">
                <span className="scoresheet-title">Scoresheet</span>
                <span className="scoresheet-hint">Right-click to cancel premove</span>
              </div>
              <div className="scoresheet-pgn-actions">
                {copyMsg && <span className="scoresheet-copy-msg">{copyMsg}</span>}
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleCopyPgn}
                  disabled={uciMoves.length === 0}
                >
                  Copy PGN
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={handleDownloadPgn}
                  disabled={uciMoves.length === 0}
                >
                  .pgn
                </button>
              </div>
            </div>

            <div className="tab-body">
              <div ref={movesScrollRef} className="moves-scroll">
                {totalMoveRows === 0 ? (
                  <div
                    style={{
                      height: "100%",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontSize: 13,
                      color: "#8e7b66",
                      textAlign: "center",
                      padding: "0 14px",
                      lineHeight: 1.5,
                    }}
                  >
                    Make your first move on the board to start the 3+0 clock. Drag or click pieces during the clone&apos;s turn to queue a premove.
                  </div>
                ) : (
                  <div className="moves-grid">
                    {Array.from({ length: totalMoveRows }, (_, i) => {
                      const isLatest = i === totalMoveRows - 1;
                      return (
                        <div key={i} className={`move-pair${isLatest ? " move-row-latest" : ""}`}>
                          <span className="move-cell" style={{ color: "#7f6e5b" }}>
                            {i + 1}.
                          </span>
                          <span
                            className="move-cell"
                            style={{ color: "#f4ebdc", fontWeight: isLatest ? 700 : 500 }}
                          >
                            {sanHistory[i * 2] ?? ""}
                          </span>
                          <span
                            className="move-cell"
                            style={{ color: "#cbbba5", fontWeight: isLatest ? 700 : 400 }}
                          >
                            {sanHistory[i * 2 + 1] ?? ""}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>

            <footer className="vienna-footer">
              <span title={modelInfo?.gitCommit ? `Build ${modelInfo.gitCommit}` : undefined}>
                {modelInfo
                  ? `${modelInfo.modelVersion} · ${modelInfo.modelShaShort} · Local WASM · AGPL-3.0`
                  : "Runs locally in-browser · AGPL-3.0"}
              </span>
              {SOURCE_REPO_URL && (
                <a href={SOURCE_REPO_URL} target="_blank" rel="noreferrer">
                  Source ↗
                </a>
              )}
            </footer>
          </div>
        </div>
      </div>
    </div>
  );
}
