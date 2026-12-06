import { Chess, type PieceSymbol } from "chess.js";

export const DEFAULT_ELO_OFFSET = 200;
export const HISTORY_LEN = 8;
export const PER_BOARD_DIM = 12;
export const TOKEN_DIM = HISTORY_LEN * PER_BOARD_DIM + 1; // 97 (last col is 0.0 ponder label)

export const PIECE_MAP: Record<PieceSymbol, number> = {
  p: 1,
  n: 2,
  b: 3,
  r: 4,
  q: 5,
  k: 6,
};

export const PIECE_VALUES: Record<PieceSymbol, number> = {
  p: 1,
  n: 3,
  b: 3,
  r: 5,
  q: 9,
  k: 0,
};

export interface LegalMoveEntry {
  uci: string;
  maiaIdx: number;
}

export interface EncodedPosition {
  game: Chess;
  tokens: Float32Array; // [64 * 97] row-major (64, 97)
  legalMoves: LegalMoveEntry[];
  lastToSquare: string | null;
  totalMaterial: number;
  sideMaterialDeficit: number; // opponent_material - side_to_move_material
}

export function toMaiaElo(chesscomElo: number, eloOffset: number = DEFAULT_ELO_OFFSET): number {
  return Math.max(0, Math.min(5000, Math.trunc(chesscomElo) + eloOffset));
}

export function mirrorSquare(sq: string): string {
  const file = sq[0];
  const rank = String(9 - Number(sq[1]));
  return `${file}${rank}`;
}

export function mirrorMove(moveUci: string): string {
  const start = mirrorSquare(moveUci.slice(0, 2));
  const end = mirrorSquare(moveUci.slice(2, 4));
  const promo = moveUci.length > 4 ? moveUci.slice(4) : "";
  return `${start}${end}${promo}`;
}

export function buildMoveToIdx(allMoves: string[]): Map<string, number> {
  const map = new Map<string, number>();
  for (let i = 0; i < allMoves.length; i++) {
    map.set(allMoves[i], i);
  }
  return map;
}

/**
 * Port of maia3.dataset.tokenize_board(board):
 * Returns a [64 * 12] Float32Array (square 0=a1..63=h8, 12 one-hot piece channels),
 * mirrored vertically + color-swapped whenever Black is to move.
 */
export function tokenizeBoard(game: Chess): Float32Array {
  const tokens = new Float32Array(64 * PER_BOARD_DIM);
  const isBlackTurn = game.turn() === "b";
  const grid = game.board(); // row 0 = rank 8, row 7 = rank 1

  for (let rowIdx = 0; rowIdx < 8; rowIdx++) {
    const rank = 7 - rowIdx; // python-chess rank: 0=rank1..7=rank8
    for (let file = 0; file < 8; file++) {
      const piece = grid[rowIdx][file];
      if (!piece) continue;
      const sq = isBlackTurn ? rowIdx * 8 + file : rank * 8 + file;
      const mapped = PIECE_MAP[piece.type]; // 1..6
      const isMirroredBlack = isBlackTurn ? piece.color === "w" : piece.color === "b";
      const channel = mapped - 1 + (isMirroredBlack ? 6 : 0); // 0..11
      tokens[sq * PER_BOARD_DIM + channel] = 1.0;
    }
  }
  return tokens;
}

export function computeMaterialTotals(game: Chess): {
  totalMaterial: number;
  whiteMaterial: number;
  blackMaterial: number;
} {
  let whiteMaterial = 0;
  let blackMaterial = 0;
  for (const row of game.board()) {
    for (const piece of row) {
      if (!piece) continue;
      const val = PIECE_VALUES[piece.type];
      if (piece.color === "w") whiteMaterial += val;
      else blackMaterial += val;
    }
  }
  return {
    totalMaterial: whiteMaterial + blackMaterial,
    whiteMaterial,
    blackMaterial,
  };
}

/**
 * Replay UCI moves from startpos, build Maia-3's 8-ply front-padded (64, 97) input tensor,
 * and collect legal move indices into the Maia-3 move vocabulary.
 */
export function replayBoardAndEncode(
  uciMoves: string[],
  moveToIdx: Map<string, number>
): EncodedPosition {
  const game = new Chess();
  const history: Float32Array[] = [tokenizeBoard(game)];
  let lastToSquare: string | null = null;

  for (const uci of uciMoves) {
    if (uci.length < 4 || uci.length > 5) {
      throw new Error(`Malformed UCI move: ${uci}`);
    }
    const moveObj = game.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length === 5 ? uci[4] : undefined,
    });
    if (!moveObj) {
      throw new Error(`Illegal move in sequence: ${uci}`);
    }
    lastToSquare = moveObj.to;
    history.push(tokenizeBoard(game));
    if (history.length > HISTORY_LEN) {
      history.shift();
    }
  }

  // Front-pad with earliest board in window if < 8 slots, matching maia3.dataset.get_historical_tokens
  const tokens = new Float32Array(64 * TOKEN_DIM); // initialized to 0 (includes col 96 = 0)
  const padCount = HISTORY_LEN - history.length;
  for (let slot = 0; slot < HISTORY_LEN; slot++) {
    const src = slot < padCount ? history[0] : history[slot - padCount];
    const colOffset = slot * PER_BOARD_DIM;
    for (let sq = 0; sq < 64; sq++) {
      const dstBase = sq * TOKEN_DIM + colOffset;
      const srcBase = sq * PER_BOARD_DIM;
      for (let c = 0; c < PER_BOARD_DIM; c++) {
        tokens[dstBase + c] = src[srcBase + c];
      }
    }
  }

  const isBlackTurn = game.turn() === "b";
  const legalMoves: LegalMoveEntry[] = [];
  for (const m of game.moves({ verbose: true })) {
    const uci = `${m.from}${m.to}${m.promotion ?? ""}`;
    const maiaUci = isBlackTurn ? mirrorMove(uci) : uci;
    const maiaIdx = moveToIdx.get(maiaUci);
    if (maiaIdx !== undefined) {
      legalMoves.push({ uci, maiaIdx });
    }
  }

  const mat = computeMaterialTotals(game);
  const sideMaterialDeficit = isBlackTurn
    ? mat.whiteMaterial - mat.blackMaterial
    : mat.blackMaterial - mat.whiteMaterial;

  return {
    game,
    tokens,
    legalMoves,
    lastToSquare,
    totalMaterial: mat.totalMaterial,
    sideMaterialDeficit,
  };
}
