import { describe, expect, it } from "vitest";
import { applyHumanOpeningFloorMs } from "./openingPace";

describe("applyHumanOpeningFloorMs", () => {
  it("enforces realistic human opening reaction floors on moves 1-4", () => {
    expect(applyHumanOpeningFloorMs(0, 60, 180_000, () => 0)).toBe(700);
    expect(applyHumanOpeningFloorMs(1, 60, 180_000, () => 1)).toBe(1250);
    expect(applyHumanOpeningFloorMs(2, 55, 180_000, () => 0)).toBe(480);
    expect(applyHumanOpeningFloorMs(3, 55, 180_000, () => 1)).toBe(850);
    expect(applyHumanOpeningFloorMs(4, 50, 180_000, () => 0.5)).toBe(490);
    expect(applyHumanOpeningFloorMs(6, 50, 180_000, () => 0.5)).toBe(380);
  });

  it("never shortens longer model-sampled think times", () => {
    expect(applyHumanOpeningFloorMs(1, 2400, 180_000, () => 0.5)).toBe(2400);
    expect(applyHumanOpeningFloorMs(3, 1950, 180_000, () => 0.5)).toBe(1950);
    expect(applyHumanOpeningFloorMs(12, 4200, 120_000, () => 0.5)).toBe(4200);
  });

  it("keeps later moves animation-safe and fast in time scrambles", () => {
    expect(applyHumanOpeningFloorMs(10, 40, 90_000, () => 0.5)).toBe(180);
    expect(applyHumanOpeningFloorMs(30, 40, 8_000, () => 0.5)).toBe(120);
  });
});
