import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import type React from "react";
import type { EloHistoryPoint } from "../engine/types";

const MONTH_NAMES = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
];

export function formatYearMonth(ym: string): string {
  const [yStr, mStr] = ym.split("-");
  const monthIdx = Number(mStr) - 1;
  const mon = MONTH_NAMES[monthIdx] ?? mStr;
  return `${mon} ${yStr}`;
}

export function ymToContinuousYear(ym: string): number {
  const [yStr, mStr] = ym.split("-");
  const y = Number(yStr);
  const m = Number(mStr);
  if (!Number.isFinite(y) || !Number.isFinite(m)) return 0;
  return y + (m - 1) / 12;
}

export function findNearestHistoryIndex(
  points: EloHistoryPoint[],
  xFrac: number
): number {
  if (points.length <= 1) return 0;
  const clamped = Math.max(0, Math.min(1, xFrac));
  const tMin = ymToContinuousYear(points[0].ym);
  const tMax = ymToContinuousYear(points[points.length - 1].ym);
  const targetT = tMin + clamped * (tMax - tMin);

  let bestIdx = 0;
  let bestDist = Infinity;
  for (let i = 0; i < points.length; i++) {
    const dist = Math.abs(ymToContinuousYear(points[i].ym) - targetT);
    if (dist < bestDist) {
      bestDist = dist;
      bestIdx = i;
    }
  }
  return bestIdx;
}

interface EloTimelineChartProps {
  history: EloHistoryPoint[];
  selectedIndex: number;
  onSelectIndex: (index: number) => void;
  disabled?: boolean;
}

const CHART_HEIGHT = 114;
const PAD_LEFT = 40;
const PAD_RIGHT = 16;
const PAD_TOP = 14;
const PAD_BOTTOM = 24;

export const EloTimelineChart = memo(function EloTimelineChart({
  history,
  selectedIndex,
  onSelectIndex,
  disabled = false,
}: EloTimelineChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const svgRef = useRef<SVGSVGElement | null>(null);
  const [chartWidth, setChartWidth] = useState(880);
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const updateWidth = () => {
      const next = Math.max(280, Math.round(el.clientWidth));
      setChartWidth(next);
    };
    updateWidth();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(updateWidth);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const safeIdx = Math.max(0, Math.min(history.length - 1, selectedIndex));
  const latestIdx = history.length - 1;
  const selected = history[safeIdx];
  const hovered = hoverIndex !== null ? history[hoverIndex] : null;
  const isCurrent = safeIdx === latestIdx;

  const geometry = useMemo(() => {
    if (history.length < 2) return null;
    const times = history.map((pt) => ymToContinuousYear(pt.ym));
    const elos = history.map((pt) => pt.elo);
    const tMin = times[0];
    const tMax = times[times.length - 1];
    const tSpan = Math.max(1e-6, tMax - tMin);

    const minElo = Math.min(...elos);
    const maxElo = Math.max(...elos);
    const yMin = Math.floor((minElo - 70) / 200) * 200;
    const yMax = Math.ceil((maxElo + 70) / 200) * 200;
    const ySpan = Math.max(200, yMax - yMin);

    const plotW = Math.max(120, chartWidth - PAD_LEFT - PAD_RIGHT);
    const plotH = CHART_HEIGHT - PAD_TOP - PAD_BOTTOM;

    const toX = (t: number) => PAD_LEFT + ((t - tMin) / tSpan) * plotW;
    const toY = (elo: number) => PAD_TOP + (1 - (elo - yMin) / ySpan) * plotH;

    const coords = history.map((pt, i) => ({
      x: toX(times[i]),
      y: toY(pt.elo),
      pt,
    }));

    const linePath = coords
      .map((c, i) => `${i === 0 ? "M" : "L"}${c.x.toFixed(1)},${c.y.toFixed(1)}`)
      .join(" ");

    const baselineY = PAD_TOP + plotH;
    const areaPath =
      `${linePath} L${coords[coords.length - 1].x.toFixed(1)},${baselineY.toFixed(1)} ` +
      `L${coords[0].x.toFixed(1)},${baselineY.toFixed(1)} Z`;

    // Clean Y reference ticks (every 400 Elo inside range, or every 200 if tight)
    const step = ySpan > 800 ? 400 : 200;
    const yTicks: { elo: number; y: number }[] = [];
    for (let v = yMin + step; v < yMax; v += step) {
      yTicks.push({ elo: v, y: toY(v) });
    }

    // Calendar year ticks along bottom
    const startYear = Math.ceil(tMin);
    const endYear = Math.floor(tMax);
    const yearTicks: { year: number; x: number }[] = [];
    for (let y = startYear; y <= endYear; y++) {
      yearTicks.push({ year: y, x: toX(y) });
    }

    // Peak point
    let peakIdx = 0;
    for (let i = 1; i < history.length; i++) {
      if (history[i].elo > history[peakIdx].elo) peakIdx = i;
    }

    return {
      coords,
      linePath,
      areaPath,
      yTicks,
      yearTicks,
      baselineY,
      plotW,
      peakIdx,
    };
  }, [chartWidth, history]);

  const indexFromClientX = useCallback(
    (clientX: number): number => {
      const svg = svgRef.current;
      if (!svg || history.length < 2) return 0;
      const rect = svg.getBoundingClientRect();
      const plotW = Math.max(1, rect.width - PAD_LEFT - PAD_RIGHT);
      const frac = (clientX - rect.left - PAD_LEFT) / plotW;
      return findNearestHistoryIndex(history, frac);
    },
    [history]
  );

  const handlePointerDown = useCallback(
    (ev: React.PointerEvent<SVGSVGElement>) => {
      if (disabled || history.length < 2) return;
      ev.currentTarget.setPointerCapture(ev.pointerId);
      setIsDragging(true);
      const idx = indexFromClientX(ev.clientX);
      setHoverIndex(idx);
      onSelectIndex(idx);
    },
    [disabled, history.length, indexFromClientX, onSelectIndex]
  );

  const handlePointerMove = useCallback(
    (ev: React.PointerEvent<SVGSVGElement>) => {
      if (disabled || history.length < 2) return;
      const idx = indexFromClientX(ev.clientX);
      setHoverIndex(idx);
      if (isDragging) {
        onSelectIndex(idx);
      }
    },
    [disabled, history.length, indexFromClientX, isDragging, onSelectIndex]
  );

  const handlePointerUp = useCallback((ev: React.PointerEvent<SVGSVGElement>) => {
    if (ev.currentTarget.hasPointerCapture(ev.pointerId)) {
      ev.currentTarget.releasePointerCapture(ev.pointerId);
    }
    setIsDragging(false);
  }, []);

  const handleKeyDown = useCallback(
    (ev: React.KeyboardEvent<HTMLDivElement>) => {
      if (disabled || history.length < 2) return;
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        onSelectIndex(Math.max(0, safeIdx - 1));
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        onSelectIndex(Math.min(latestIdx, safeIdx + 1));
      } else if (ev.key === "Home") {
        ev.preventDefault();
        onSelectIndex(0);
      } else if (ev.key === "End") {
        ev.preventDefault();
        onSelectIndex(latestIdx);
      }
    },
    [disabled, history.length, latestIdx, onSelectIndex, safeIdx]
  );

  if (!geometry || !selected) return null;

  const selCoord = geometry.coords[safeIdx];
  const hovCoord =
    hoverIndex !== null && hoverIndex !== safeIdx ? geometry.coords[hoverIndex] : null;
  const peakCoord = geometry.coords[geometry.peakIdx];

  return (
    <section className="elo-timeline-card" aria-label="Blitz rating over time">
      <div className="elo-timeline-header">
        <div className="elo-timeline-title-group">
          <h2 className="elo-timeline-title">Play Me Over Time</h2>
          <span className="elo-era-pill" data-testid="elo-era-readout">
            <strong>{formatYearMonth(selected.ym)}</strong>
            <span className="elo-era-sep">·</span>
            <span>{selected.elo} Elo</span>
            {isCurrent && <span className="elo-era-current">Current</span>}
          </span>
          <span className="elo-era-games">{selected.games} games that month</span>
        </div>

        <div className="elo-timeline-actions">
          {hovered && hoverIndex !== safeIdx && (
            <span className="elo-hover-preview">
              {formatYearMonth(hovered.ym)} · {hovered.elo}
            </span>
          )}
          {!isCurrent && (
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => onSelectIndex(latestIdx)}
              disabled={disabled}
            >
              Back to current
            </button>
          )}
        </div>
      </div>

      <div
        ref={containerRef}
        className={`elo-chart-stage${disabled ? " disabled" : ""}`}
        tabIndex={disabled ? -1 : 0}
        role="slider"
        aria-label="Select month on rating timeline"
        aria-valuemin={0}
        aria-valuemax={latestIdx}
        aria-valuenow={safeIdx}
        aria-valuetext={`${formatYearMonth(selected.ym)}, ${selected.elo} Elo`}
        onKeyDown={handleKeyDown}
      >
        <svg
          ref={svgRef}
          className="elo-chart-svg"
          width={chartWidth}
          height={CHART_HEIGHT}
          viewBox={`0 0 ${chartWidth} ${CHART_HEIGHT}`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={() => {
            if (!isDragging) setHoverIndex(null);
          }}
        >
          <defs>
            <linearGradient id="eloBrassFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#d4a853" stopOpacity="0.30" />
              <stop offset="100%" stopColor="#d4a853" stopOpacity="0.02" />
            </linearGradient>
          </defs>

          {/* Horizontal Elo reference gridlines */}
          {geometry.yTicks.map((t) => (
            <g key={t.elo}>
              <line
                x1={PAD_LEFT}
                x2={chartWidth - PAD_RIGHT}
                y1={t.y}
                y2={t.y}
                stroke="rgba(176, 158, 136, 0.14)"
                strokeDasharray="3 4"
              />
              <text
                x={PAD_LEFT - 7}
                y={t.y + 3.5}
                textAnchor="end"
                className="elo-axis-label"
              >
                {t.elo}
              </text>
            </g>
          ))}

          {/* Baseline */}
          <line
            x1={PAD_LEFT}
            x2={chartWidth - PAD_RIGHT}
            y1={geometry.baselineY}
            y2={geometry.baselineY}
            stroke="rgba(176, 158, 136, 0.22)"
          />

          {/* Calendar year ticks */}
          {geometry.yearTicks.map((yt) => (
            <g key={yt.year}>
              <line
                x1={yt.x}
                x2={yt.x}
                y1={geometry.baselineY}
                y2={geometry.baselineY + 4}
                stroke="rgba(176, 158, 136, 0.35)"
              />
              <text
                x={yt.x}
                y={CHART_HEIGHT - 6}
                textAnchor="middle"
                className="elo-axis-label"
              >
                {yt.year}
              </text>
            </g>
          ))}

          {/* Area & main rating curve */}
          <path d={geometry.areaPath} fill="url(#eloBrassFill)" />
          <path
            d={geometry.linePath}
            fill="none"
            stroke="#d4a853"
            strokeWidth={2}
            strokeLinejoin="round"
            strokeLinecap="round"
          />

          {/* Subtle peak marker */}
          {geometry.peakIdx !== safeIdx && (
            <circle
              cx={peakCoord.x}
              cy={peakCoord.y}
              r={2.8}
              fill="#201711"
              stroke="rgba(236, 208, 139, 0.72)"
              strokeWidth={1.3}
            />
          )}

          {/* Hover ghost marker */}
          {hovCoord && (
            <g pointerEvents="none">
              <line
                x1={hovCoord.x}
                x2={hovCoord.x}
                y1={PAD_TOP}
                y2={geometry.baselineY}
                stroke="rgba(236, 208, 139, 0.28)"
                strokeDasharray="2 3"
              />
              <circle
                cx={hovCoord.x}
                cy={hovCoord.y}
                r={4}
                fill="#201711"
                stroke="#ecd08b"
                strokeWidth={1.6}
              />
            </g>
          )}

          {/* Active selected era marker */}
          <g pointerEvents="none">
            <line
              x1={selCoord.x}
              x2={selCoord.x}
              y1={PAD_TOP}
              y2={geometry.baselineY}
              stroke="rgba(236, 208, 139, 0.65)"
              strokeWidth={1.25}
            />
            <circle cx={selCoord.x} cy={selCoord.y} r={9} fill="rgba(236, 208, 139, 0.18)" />
            <circle
              cx={selCoord.x}
              cy={selCoord.y}
              r={5}
              fill="#f4ebdc"
              stroke="#d4a853"
              strokeWidth={2.2}
            />
          </g>
        </svg>
      </div>

      <p className="elo-timeline-caption">
        Click or drag any month to set the clone to my blitz rating from that era.
      </p>
    </section>
  );
});
