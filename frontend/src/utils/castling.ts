import type { Chess, Square } from "chess.js";

interface CastleSpec {
  rookSq: Square;
  targetSq: Square;
  color: "w" | "b";
}

const KING_TO_ROOK_CASTLE: Record<string, CastleSpec> = {
  "e1->h1": { rookSq: "h1", targetSq: "g1", color: "w" },
  "e1->a1": { rookSq: "a1", targetSq: "c1", color: "w" },
  "e8->h8": { rookSq: "h8", targetSq: "g8", color: "b" },
  "e8->a8": { rookSq: "a8", targetSq: "c8", color: "b" },
};

/**
 * Translate Chess.com / Lichess "king onto rook" castling gestures
 * (e1->h1, e1->a1, e8->h8, e8->a8) into standard two-square UCI castling
 * (e1->g1, e1->c1, e8->g8, e8->c8) when the king and rook of the side to move
 * are on their home squares.
 *
 * Legality (castling rights, empty path, not in/through check) is still enforced
 * by chess.js when applying the normalized move.
 */
export function normalizeCastlingTarget(
  game: Chess,
  from: string,
  to: string
): { from: string; to: string; wasKingOntoRook: boolean } {
  const spec = KING_TO_ROOK_CASTLE[`${from}->${to}`];
  if (!spec) {
    return { from, to, wasKingOntoRook: false };
  }
  const fromPiece = game.get(from as Square);
  const rookPiece = game.get(spec.rookSq);
  if (
    fromPiece &&
    fromPiece.type === "k" &&
    fromPiece.color === spec.color &&
    game.turn() === spec.color &&
    rookPiece &&
    rookPiece.type === "r" &&
    rookPiece.color === spec.color
  ) {
    return { from, to: spec.targetSq, wasKingOntoRook: true };
  }
  return { from, to, wasKingOntoRook: false };
}
