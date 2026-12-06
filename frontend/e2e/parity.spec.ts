import { expect, test } from "@playwright/test";

test("passes all 25 ONNX parity fixtures in real browser WASM", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));

  await page.goto("/parity.html");
  await expect(page.locator("#parity-status")).toHaveText(/^(PASS|FAIL|ERROR)$/, {
    timeout: 45_000,
  });

  const status = await page.locator("#parity-status").innerText();
  const payloadText = await page.locator("#parity-result").innerText();
  const payload = JSON.parse(payloadText) as {
    ok: boolean;
    count: number;
    worstTensorDiff: number;
    worstFeatureDiff: number;
    worstMlpDiff: number;
    worstProbDiff: number;
    error?: string;
  };

  expect(status, payloadText).toBe("PASS");
  expect(payload.ok).toBe(true);
  expect(payload.count).toBe(25);
  expect(payload.worstTensorDiff).toBeLessThan(1e-6);
  expect(payload.worstFeatureDiff).toBeLessThan(1e-5);
  expect(payload.worstMlpDiff).toBeLessThan(1e-4);
  expect(payload.worstProbDiff).toBeLessThan(1e-3);
  expect(errors).toEqual([]);
  console.log(
    `[Browser WASM parity] tensor=${payload.worstTensorDiff.toExponential(2)}, ` +
      `features=${payload.worstFeatureDiff.toExponential(2)}, ` +
      `mlp=${payload.worstMlpDiff.toExponential(2)}, ` +
      `top5Prob=${payload.worstProbDiff.toExponential(2)}`
  );
});

test("loads 3+0 blitz UI and plays 1. e4 with WASM reply", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));

  await page.goto("/");
  await expect(page.getByRole("status", { name: "Status: Ready" })).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText("Status: Ready")).toHaveCount(0);
  await expect(page.getByText("3+0 Blitz", { exact: true })).toBeVisible();

  // Interactive Elo-over-time timeline is rendered and responds to scrubbing
  const slider = page.getByRole("slider", { name: "Select month on rating timeline" });
  await expect(slider).toBeVisible();
  const initialEraText = await slider.getAttribute("aria-valuetext");
  expect(initialEraText).toBeTruthy();
  await slider.focus();
  await page.keyboard.press("Home");
  const earliestEraText = await slider.getAttribute("aria-valuetext");
  expect(earliestEraText).toBeTruthy();
  expect(earliestEraText).not.toBe(initialEraText);
  await page.getByRole("button", { name: "Back to current" }).click();
  await expect(slider).toHaveAttribute("aria-valuetext", initialEraText!);

  // Standalone board-only view renders without the blog post toggle or subtitle
  await expect(page.getByRole("heading", { name: /Blitz Clone|Clone/i })).toBeVisible();
  await expect(page.getByText(/Trained on 13,047/i)).toHaveCount(0);
  await expect(page.getByRole("button", { name: /Read the post/i })).toHaveCount(0);

  await page.locator("#chessboard-square-e2").click();
  await page.locator("#chessboard-square-e4").click();

  await expect(page.getByText("1.", { exact: true })).toBeVisible();
  await expect(page.getByText("White to move")).toBeVisible({ timeout: 15_000 });

  // Develop kingside and verify king-onto-rook castling (e1 -> h1 -> O-O)
  await page.locator("#chessboard-square-g1").click();
  await page.locator("#chessboard-square-f3").click();
  await expect(page.getByText("2.", { exact: true })).toBeVisible();
  await expect(page.getByText("White to move")).toBeVisible({ timeout: 15_000 });

  await page.locator("#chessboard-square-f1").click();
  await page.locator("#chessboard-square-e2").click();
  await expect(page.getByText("3.", { exact: true })).toBeVisible();
  await expect(page.getByText("White to move")).toBeVisible({ timeout: 15_000 });

  await page.locator("#chessboard-square-e1").click();
  await page.locator("#chessboard-square-h1").click();
  await expect(page.locator(".moves-grid")).toContainText("O-O");

  // Resign requires confirmation; Cancel aborts, Confirm Resign shows centered overlay
  await page.getByRole("button", { name: /Resign/i }).click();
  const overlay = page.locator(".wood-board-inlay .board-result-overlay");
  await expect(overlay).toHaveCount(0);
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect(page.getByRole("button", { name: /Resign/i })).toBeVisible();

  await page.getByRole("button", { name: /Resign/i }).click();
  await page.getByRole("button", { name: "Confirm resignation" }).click();
  await expect(overlay).toBeVisible();
  await expect(overlay.getByRole("heading", { name: "You Resigned" })).toBeVisible();
  await overlay.getByRole("button", { name: "Dismiss result overlay" }).click();
  await expect(overlay).toHaveCount(0);
  expect(errors).toEqual([]);
});

test("recording moves on mobile does not scroll or shift the board", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/");
  await expect(page.getByRole("status", { name: "Status: Ready" })).toBeVisible({ timeout: 30_000 });
  expect(await page.evaluate(() => window.scrollY)).toBe(0);

  const board = page.locator(".wood-board-frame");
  const initialBox = await board.boundingBox();
  expect(initialBox).not.toBeNull();

  await page.locator("#chessboard-square-e2").click();
  await page.locator("#chessboard-square-e4").click();
  await expect(page.getByText("1.", { exact: true })).toBeVisible();

  // Board must not jump vertically while the clone is thinking
  const thinkingBox = await board.boundingBox();
  expect(Math.abs((thinkingBox?.y ?? -999) - initialBox!.y)).toBeLessThan(0.5);

  await expect(page.getByText("White to move")).toBeVisible({ timeout: 15_000 });

  const afterBox = await board.boundingBox();
  expect(Math.abs((afterBox?.y ?? -999) - initialBox!.y)).toBeLessThan(0.5);
  expect(await page.evaluate(() => window.scrollY)).toBe(0);
});
