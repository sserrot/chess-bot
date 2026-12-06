// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { usePremove } from "./usePremove";

describe("usePremove", () => {
  it("queues, highlights, and cancels premoves cleanly", () => {
    const { result } = renderHook(() => usePremove());

    expect(result.current.premove).toBeNull();
    expect(result.current.selectedSquare).toBeNull();
    expect(result.current.premoveSquareStyles).toEqual({});

    // Selecting a square highlights it
    act(() => {
      result.current.setSelectedSquare("e2");
    });
    expect(result.current.premoveSquareStyles).toHaveProperty("e2");

    // Same-square premove is rejected and clears selection
    act(() => {
      const ok = result.current.queuePremove("e2", "e2");
      expect(ok).toBe(false);
    });
    expect(result.current.premove).toBeNull();
    expect(result.current.selectedSquare).toBeNull();

    // Valid premove queues move and highlights both from/to squares
    act(() => {
      const ok = result.current.queuePremove("e2", "e4", "q");
      expect(ok).toBe(true);
    });
    expect(result.current.premove).toEqual({ from: "e2", to: "e4", promotion: "q" });
    expect(Object.keys(result.current.premoveSquareStyles).sort()).toEqual(["e2", "e4"]);

    // Canceling clears premove and styles
    act(() => {
      result.current.clearPremove();
    });
    expect(result.current.premove).toBeNull();
    expect(result.current.premoveSquareStyles).toEqual({});
  });
});
