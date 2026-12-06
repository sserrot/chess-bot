import { Chess } from "chess.js";
import { describe, expect, it } from "vitest";
import { normalizeCastlingTarget } from "./castling";

describe("normalizeCastlingTarget", () => {
  it("normalizes White king-onto-rook gestures for kingside and queenside castling", () => {
    const fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1";
    const game = new Chess(fen);

    const oo = normalizeCastlingTarget(game, "e1", "h1");
    expect(oo).toEqual({ from: "e1", to: "g1", wasKingOntoRook: true });
    expect(new Chess(fen).move({ from: oo.from, to: oo.to }).san).toBe("O-O");

    const ooo = normalizeCastlingTarget(game, "e1", "a1");
    expect(ooo).toEqual({ from: "e1", to: "c1", wasKingOntoRook: true });
    expect(new Chess(fen).move({ from: ooo.from, to: ooo.to }).san).toBe("O-O-O");
  });

  it("normalizes Black king-onto-rook gestures for kingside and queenside castling", () => {
    const fen = "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1";
    const game = new Chess(fen);

    const oo = normalizeCastlingTarget(game, "e8", "h8");
    expect(oo).toEqual({ from: "e8", to: "g8", wasKingOntoRook: true });
    expect(new Chess(fen).move({ from: oo.from, to: oo.to }).san).toBe("O-O");

    const ooo = normalizeCastlingTarget(game, "e8", "a8");
    expect(ooo).toEqual({ from: "e8", to: "c8", wasKingOntoRook: true });
    expect(new Chess(fen).move({ from: ooo.from, to: ooo.to }).san).toBe("O-O-O");
  });

  it("leaves standard two-square castling and non-castling moves untouched", () => {
    const game = new Chess("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1");
    expect(normalizeCastlingTarget(game, "e1", "g1")).toEqual({
      from: "e1",
      to: "g1",
      wasKingOntoRook: false,
    });
    expect(normalizeCastlingTarget(game, "e2", "e4")).toEqual({
      from: "e2",
      to: "e4",
      wasKingOntoRook: false,
    });
  });

  it("still rejects illegal castling via chess.js when rights are lost or squares are blocked", () => {
    const noRights = new Chess("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w - - 0 1");
    const norm = normalizeCastlingTarget(noRights, "e1", "h1");
    expect(() => noRights.move({ from: norm.from, to: norm.to })).toThrow();

    const blocked = new Chess("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1");
    const normBlocked = normalizeCastlingTarget(blocked, "e1", "h1");
    expect(() => blocked.move({ from: normBlocked.from, to: normBlocked.to })).toThrow();
  });

  it("does not normalize if the target rook is an enemy rook or missing", () => {
    const enemyRook = new Chess("4k3/8/8/8/8/8/8/4K2r w - - 0 1");
    expect(normalizeCastlingTarget(enemyRook, "e1", "h1")).toEqual({
      from: "e1",
      to: "h1",
      wasKingOntoRook: false,
    });
  });
});
