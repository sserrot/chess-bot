import { Chess } from "chess.js";

function formatClkComment(ms: number): string {
  const totalTenths = Math.max(0, Math.round(ms / 100));
  const tenths = totalTenths % 10;
  const totalSecs = Math.floor(totalTenths / 10);
  const hrs = Math.floor(totalSecs / 3600);
  const mins = Math.floor((totalSecs % 3600) / 60);
  const secs = totalSecs % 60;
  return `${hrs}:${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function buildTimedPgn({
  uciMoves,
  clockHistoryMs,
  whiteName,
  blackName,
  result,
  eventName = "Personal Blitz Clone",
}: {
  uciMoves: string[];
  clockHistoryMs: number[];
  whiteName: string;
  blackName: string;
  result: string;
  eventName?: string;
}): string {
  const chess = new Chess();
  const now = new Date();
  const dateStr = `${now.getUTCFullYear()}.${String(now.getUTCMonth() + 1).padStart(2, "0")}.${String(now.getUTCDate()).padStart(2, "0")}`;

  const headers = [
    `[Event "${eventName}"]`,
    `[Site "Browser WASM"]`,
    `[Date "${dateStr}"]`,
    `[White "${whiteName}"]`,
    `[Black "${blackName}"]`,
    `[Result "${result}"]`,
    `[TimeControl "180"]`,
  ];

  const tokens: string[] = [];
  for (let i = 0; i < uciMoves.length; i++) {
    const uci = uciMoves[i];
    const move = chess.move({
      from: uci.slice(0, 2),
      to: uci.slice(2, 4),
      promotion: uci.length === 5 ? uci[4] : undefined,
    });
    const moveNum = Math.floor(i / 2) + 1;
    const prefix = i % 2 === 0 ? `${moveNum}. ` : `${moveNum}... `;
    const clkMs = clockHistoryMs[i];
    const clkTag = clkMs !== undefined ? ` {[%clk ${formatClkComment(clkMs)}]}` : "";
    tokens.push(`${prefix}${move.san}${clkTag}`);
  }
  tokens.push(result);

  return `${headers.join("\n")}\n\n${tokens.join(" ")}\n`;
}
