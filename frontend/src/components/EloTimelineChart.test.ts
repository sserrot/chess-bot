import { describe, expect, it } from "vitest";
import {
  findNearestHistoryIndex,
  formatYearMonth,
  ymToContinuousYear,
} from "./EloTimelineChart";

describe("EloTimelineChart helpers", () => {
  it("formats YYYY-MM strings into human-readable month labels", () => {
    expect(formatYearMonth("2021-01")).toBe("Jan 2021");
    expect(formatYearMonth("2024-04")).toBe("Apr 2024");
    expect(formatYearMonth("2026-11")).toBe("Nov 2026");
  });

  it("converts YYYY-MM into continuous calendar years", () => {
    expect(ymToContinuousYear("2021-01")).toBeCloseTo(2021.0, 6);
    expect(ymToContinuousYear("2021-07")).toBeCloseTo(2021.5, 6);
  });

  it("maps x-axis fractions to nearest monthly history point even across hiatus gaps", () => {
    const pts = [
      { ym: "2021-01", elo: 700, games: 100 },
      { ym: "2022-01", elo: 1400, games: 120 },
      { ym: "2024-01", elo: 1500, games: 90 },
    ];
    expect(findNearestHistoryIndex(pts, 0)).toBe(0);
    expect(findNearestHistoryIndex(pts, 1 / 3)).toBe(1);
    expect(findNearestHistoryIndex(pts, 0.99)).toBe(2);
    // Midpoint between 2022-01 (t=1/3) and 2024-01 (t=1) is 2023-01 (t=2/3)
    expect(findNearestHistoryIndex(pts, 0.55)).toBe(1);
    expect(findNearestHistoryIndex(pts, 0.8)).toBe(2);
  });
});
