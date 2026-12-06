import { describe, expect, it } from "vitest";
import { softmaxWithTemperature } from "./ArticleVisuals";

describe("ArticleVisuals math helpers", () => {
  it("computes valid probability distributions that sharpen as temperature drops", () => {
    const logits = [2.55, 1.88, 1.32, 0.78, 0.32];
    const cold = softmaxWithTemperature(logits, 0.35);
    const calibrated = softmaxWithTemperature(logits, 1.03);
    const hot = softmaxWithTemperature(logits, 1.45);

    expect(cold.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(calibrated.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(hot.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);

    // Lower temperature concentrates mass on top-1 move
    expect(cold[0]).toBeGreaterThan(0.8);
    expect(cold[0]).toBeGreaterThan(calibrated[0]);
    expect(calibrated[0]).toBeGreaterThan(hot[0]);
  });
});
