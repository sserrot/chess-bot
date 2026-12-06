// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { Chess } from "chess.js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  formatBlitzClock,
  hasSufficientMatingMaterial,
  useBlitzClock,
} from "./useBlitzClock";

describe("formatBlitzClock", () => {
  it("formats >= 20s rounded up to whole seconds and < 20s with tenths", () => {
    expect(formatBlitzClock(180_000)).toBe("3:00");
    expect(formatBlitzClock(20_001)).toBe("0:21");
    expect(formatBlitzClock(19_999)).toBe("0:19.9");
    expect(formatBlitzClock(5_050)).toBe("0:05.0");
    expect(formatBlitzClock(0)).toBe("0:00.0");
    expect(formatBlitzClock(-500)).toBe("0:00.0");
  });
});

describe("hasSufficientMatingMaterial", () => {
  it("detects sufficient vs insufficient mating material", () => {
    const kvsk = new Chess("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    expect(hasSufficientMatingMaterial(kvsk, "w")).toBe(false);
    expect(hasSufficientMatingMaterial(kvsk, "b")).toBe(false);

    const kbnvsk = new Chess("4k3/8/8/8/8/8/8/2B1K1N1 w - - 0 1");
    expect(hasSufficientMatingMaterial(kbnvsk, "w")).toBe(true);

    const kbvsk = new Chess("4k3/8/8/8/8/8/8/2B1K3 w - - 0 1");
    expect(hasSufficientMatingMaterial(kbvsk, "w")).toBe(false);

    const kpvsk = new Chess("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1");
    expect(hasSufficientMatingMaterial(kpvsk, "w")).toBe(true);
  });
});

describe("useBlitzClock (3+0)", () => {
  let fakeNow = 1000;

  beforeEach(() => {
    fakeNow = 1000;
    vi.useFakeTimers();
    vi.spyOn(performance, "now").mockImplementation(() => fakeNow);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.useRealTimers();
  });

  it("commits moves without increment, deducts premoves, and stops cleanly", () => {
    const gameRef = { current: new Chess() };
    const onTimeout = vi.fn();

    const { result } = renderHook(() => useBlitzClock(180, onTimeout, gameRef));
    expect(result.current.displayClocks).toEqual({
      whiteMs: 180_000,
      blackMs: 180_000,
      activeColor: null,
    });

    // Move 1 White (before clock starts -> 0ms elapsed) activates Black's clock
    act(() => {
      const info = result.current.commitMoveClock("w", "b", 0);
      expect(info.whiteMs).toBe(180_000);
      expect(info.blackMs).toBe(180_000);
    });
    expect(result.current.displayClocks.activeColor).toBe("b");

    // Advance 2.5s while Black thinks, then commit Black's move -> White's turn
    fakeNow += 2500;
    act(() => {
      const info = result.current.commitMoveClock("b", "w", 0);
      expect(info.thinkMs).toBe(2500);
      expect(info.blackMs).toBe(177_500);
    });

    // White plays an instant premove (0ms elapsed + 100ms premove deduction)
    act(() => {
      const info = result.current.commitMoveClock("w", "b", 100);
      expect(info.thinkMs).toBe(100);
      expect(info.whiteMs).toBe(179_900);
    });

    // Stop freezes clocks
    fakeNow += 1200;
    act(() => {
      result.current.stopClock();
    });
    expect(result.current.displayClocks.activeColor).toBeNull();
    expect(result.current.displayClocks.blackMs).toBe(176_300);
  });

  it("triggers timeout callback with insufficient-material check when clock reaches zero", () => {
    const bareKings = new Chess("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const gameRef = { current: bareKings };
    const onTimeout = vi.fn();

    const { result } = renderHook(() => useBlitzClock(1, onTimeout, gameRef));
    act(() => {
      result.current.resetClock(1, "w");
    });

    fakeNow += 1050;
    act(() => {
      vi.advanceTimersByTime(60);
    });

    expect(onTimeout).toHaveBeenCalledTimes(1);
    expect(onTimeout).toHaveBeenCalledWith({
      flaggedColor: "w",
      isDrawInsufficient: true,
    });
  });
});
