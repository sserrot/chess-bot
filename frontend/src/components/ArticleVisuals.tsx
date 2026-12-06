import { useMemo, useState } from "react";

/* -------------------------------------------------------------------------- */
/* Shared math helpers (exported for unit tests)                              */
/* -------------------------------------------------------------------------- */

export function softmaxWithTemperature(logits: number[], temperature: number): number[] {
  const t = Math.max(0.05, temperature);
  const scaled = logits.map((l) => l / t);
  const maxVal = Math.max(...scaled);
  const exps = scaled.map((v) => Math.exp(v - maxVal));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

function logNormalPdf(x: number, mu: number, sigma: number): number {
  if (x <= 0.02) return 0;
  const lx = Math.log(x);
  const z = (lx - mu) / sigma;
  return Math.exp(-0.5 * z * z) / (x * sigma * Math.sqrt(2 * Math.PI));
}

/* -------------------------------------------------------------------------- */
/* 1. Pivot #1: Repertoire Drift Visual                                       */
/* -------------------------------------------------------------------------- */

export function RepertoireDriftVisual() {
  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Pivot 1 · Data Diagnosis</div>
          <h3 className="viz-title">Why the First Test Looked Broken as White</h3>
        </div>
      </div>

      <div className="drift-grid">
        <div className="drift-panel">
          <div className="drift-panel-title">12,000-Game Habit</div>
          <div className="drift-stat-row">
            <span>White: 1.e4 → 2.Nc3</span>
            <strong className="tone-brass">93%</strong>
          </div>
          <div className="bar-track">
            <div className="bar-fill brass" style={{ width: "93%" }} />
          </div>
          <div className="drift-stat-row" style={{ marginTop: 10 }}>
            <span>Black: 1...g6 (Modern / Pirc)</span>
            <strong className="tone-brass">96%</strong>
          </div>
          <div className="bar-track">
            <div className="bar-fill brass" style={{ width: "96%" }} />
          </div>
        </div>

        <div className="drift-panel">
          <div className="drift-panel-title">Newest 750 Games (Win Rate as White)</div>
          <div className="drift-stat-row">
            <span>My usual 2.Nc3</span>
            <strong className="tone-sage">51.0% score</strong>
          </div>
          <div className="bar-track">
            <div className="bar-fill sage" style={{ width: "76%" }} />
          </div>
          <div className="drift-stat-row" style={{ marginTop: 10 }}>
            <span>Brief 2.d4 side-quest</span>
            <strong className="tone-crimson">44.2% score</strong>
          </div>
          <div className="bar-track">
            <div className="bar-fill crimson" style={{ width: "54%" }} />
          </div>
        </div>
      </div>

      <figcaption className="viz-caption">
        Instead of bolting on a hardcoded opening book, we skipped moves 1–10 of those off-repertoire White experiments during training while keeping every middlegame intact.
      </figcaption>
    </figure>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. Pivot #2: Capacity Ladder Slider + Layer Visualizer                     */
/* -------------------------------------------------------------------------- */

interface LadderStep {
  id: string;
  label: string;
  shortLabel: string;
  paramsLabel: string;
  unfrozenBlocks: number; // 0..6 (plus head=true if >0 or id==='head')
  headUnfrozen: boolean;
  headlineTop1: number;
  m11Gain: number;
  opening15: number;
  mid1115: number;
  matchScore: string;
  note: string;
}

const LADDER_STEPS: LadderStep[] = [
  {
    id: "generic",
    label: "Generic Maia-3",
    shortLabel: "Base",
    paramsLabel: "0 tuned weights",
    unfrozenBlocks: 0,
    headUnfrozen: false,
    headlineTop1: 57.78,
    m11Gain: 0.0,
    opening15: 68.3,
    mid1115: 53.55,
    matchScore: "50.0% (reference)",
    note: "Plays plausible 1650 blitz, but none of my openings or middlegame habits.",
  },
  {
    id: "head",
    label: "Output Layer Only",
    shortLabel: "Head",
    paramsLabel: "132k weights (2.6%)",
    unfrozenBlocks: 0,
    headUnfrozen: true,
    headlineTop1: 62.26,
    m11Gain: 0.97,
    opening15: 94.61,
    mid1115: 54.98,
    matchScore: "45.2% (lost strength)",
    note: "Nailed my openings right away, but barely moved middlegame accuracy — and actually dipped in real match strength.",
  },
  {
    id: "lora32",
    label: "LoRA Rank 32 + Head",
    shortLabel: "LoRA r32",
    paramsLabel: "1.05M weights (17%)",
    unfrozenBlocks: 4,
    headUnfrozen: true,
    headlineTop1: 63.14,
    m11Gain: 1.79,
    opening15: 95.24,
    mid1115: 57.2,
    matchScore: "45.0% (dropped strength)",
    note: "Matched full fine-tuning on top-1 accuracy, but had worse NLL, higher value drift, and lost 3.2 pts of playing strength against generic Maia.",
  },
  {
    id: "last2",
    label: "Last 2 Blocks + Head",
    shortLabel: "Last 2",
    paramsLabel: "1.29M weights (25%)",
    unfrozenBlocks: 2,
    headUnfrozen: true,
    headlineTop1: 62.53,
    m11Gain: 1.2,
    opening15: 94.85,
    mid1115: 55.6,
    matchScore: "Improving",
    note: "Unfreezing just the top two transformer blocks immediately tightened middlegame predictions.",
  },
  {
    id: "last4",
    label: "Last 4 Blocks + Head",
    shortLabel: "Last 4",
    paramsLabel: "2.44M weights (48%)",
    unfrozenBlocks: 4,
    headUnfrozen: true,
    headlineTop1: 62.75,
    m11Gain: 1.37,
    opening15: 95.02,
    mid1115: 56.3,
    matchScore: "Improving",
    note: "Steady gains again — personal style clearly lives deeper than the final layer.",
  },
  {
    id: "full2stage",
    label: "Full Network (Two-Stage)",
    shortLabel: "Full 2-stage",
    paramsLabel: "5.10M weights (100%)",
    unfrozenBlocks: 8,
    headUnfrozen: true,
    headlineTop1: 62.93,
    m11Gain: 1.57,
    opening15: 95.15,
    mid1115: 56.85,
    matchScore: "Strong",
    note: "Warming the head first and then unfreezing everything helped — yet still trailed one-stage training.",
  },
  {
    id: "full1stage",
    label: "Full Network (Plain SFT)",
    shortLabel: "Full SFT",
    paramsLabel: "5.10M weights (100%)",
    unfrozenBlocks: 8,
    headUnfrozen: true,
    headlineTop1: 63.12,
    m11Gain: 1.73,
    opening15: 95.28,
    mid1115: 57.2,
    matchScore: "48.2% held / 47.5% rel",
    note: "Big step up over head-only and LoRA (+2.40 pts on novel boards), but unanchored full fine-tuning slightly drifted the value head and collapsed 1...g6 to a robotic 100%.",
  },
  {
    id: "kl010",
    label: "Full + KL & WDL Anchors (Winner)",
    shortLabel: "KL+WDL",
    paramsLabel: "5.10M weights (100%)",
    unfrozenBlocks: 8,
    headUnfrozen: true,
    headlineTop1: 63.28,
    m11Gain: 1.91,
    opening15: 95.41,
    mid1115: 57.09,
    matchScore: "48.0% held / 47.9% rel",
    note: "Adding light KL & WDL anchors to base Maia won every phase (+2.59 pts on novel boards), cut value drift by 58%, restored natural 96.6% 1...g6 variety, and boosted move-11 strength to 48.5% (+2.2 pts).",
  },
];

const PHASE_COMPARISON = [
  { phase: "Moves 1–5", generic: 68.3, clone: 95.41 },
  { phase: "6–10", generic: 54.23, clone: 69.77 },
  { phase: "11–15", generic: 53.55, clone: 57.09 },
  { phase: "16–20", generic: 55.01, clone: 57.11 },
  { phase: "21–30", generic: 56.82, clone: 57.98 },
  { phase: "31–40", generic: 58.3, clone: 60.39 },
  { phase: "41+", generic: 60.44, clone: 61.67 },
];

export function CapacityLadderExplorer() {
  const [stepIdx, setStepIdx] = useState(7);
  const step = LADDER_STEPS[stepIdx];

  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Interactive · Pivot 2</div>
          <h3 className="viz-title">How Much of the Neural Net Did We Retrain?</h3>
        </div>
        <span className="viz-badge">{step.paramsLabel}</span>
      </div>

      {/* Interactive slider */}
      <div className="slider-wrap">
        <div className="slider-top-row">
          <strong className="tone-brass">{step.label}</strong>
          <span className="slider-hint">Drag slider or click a step</span>
        </div>
        <input
          type="range"
          className="vienna-range"
          min={0}
          max={LADDER_STEPS.length - 1}
          step={1}
          value={stepIdx}
          aria-label="Retrained model depth"
          onChange={(e) => setStepIdx(Number(e.target.value))}
        />
        <div className="slider-stops">
          {LADDER_STEPS.map((s, idx) => (
            <button
              key={s.id}
              type="button"
              className={`stop-pill${idx === stepIdx ? " active" : ""}`}
              onClick={() => setStepIdx(idx)}
            >
              {s.shortLabel}
            </button>
          ))}
        </div>
      </div>

      {/* Visual network layers diagram */}
      <div className="layer-diagram" aria-label="Network layers frozen vs unfrozen">
        <div className="layer-node input-node">Board<br />8 plies</div>
        <span className="layer-arrow" aria-hidden="true">→</span>
        {[1, 2, 3, 4, 5, 6, 7, 8].map((blk) => {
          const isUnfrozen = step.id === "lora32" || blk > 8 - step.unfrozenBlocks;
          return (
            <div
              key={blk}
              className={`layer-node${isUnfrozen ? " unfrozen" : " frozen"}`}
              title={`Transformer block ${blk}: ${step.id === "lora32" ? "LoRA adapter" : isUnfrozen ? "retrained" : "frozen"}`}
            >
              B{blk}
            </div>
          );
        })}
        <span className="layer-arrow" aria-hidden="true">→</span>
        <div className={`layer-node head-node${step.headUnfrozen ? " unfrozen" : " frozen"}`}>
          Move<br />Head
        </div>
      </div>

      {/* Key metrics */}
      <div className="metric-strip-3">
        <div className="metric-box">
          <div className="metric-label">Exact Move Match (Test)</div>
          <div className="metric-value">{step.headlineTop1.toFixed(2)}%</div>
          <div className="metric-sub">
            {stepIdx === 0 ? "Baseline" : `+${(step.headlineTop1 - 57.78).toFixed(2)} pts vs generic`}
          </div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Moves 11+ Lift</div>
          <div className="metric-value tone-brass">
            {step.m11Gain > 0 ? `+${step.m11Gain.toFixed(2)} pts` : "0.00 pts"}
          </div>
          <div className="metric-sub">Moves 11–15: {step.mid1115.toFixed(1)}%</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Playing Strength</div>
          <div className="metric-value" style={{ fontSize: 14.5 }}>
            {step.matchScore}
          </div>
          <div className="metric-sub">Moves 1–5: {step.opening15.toFixed(1)}%</div>
        </div>
      </div>

      <p className="viz-callout">{step.note}</p>

      {/* Move-phase breakdown bars */}
      <div className="phase-bars-block">
        <div className="phase-bars-header">
          <span>Where the gains show up across a game (Full Winner vs. Generic Maia)</span>
          <span className="legend-inline">
            <span><i className="dot muted" /> Generic</span>
            <span><i className="dot brass" /> Clone</span>
          </span>
        </div>
        <div className="phase-bars-grid">
          {PHASE_COMPARISON.map((row) => (
            <div key={row.phase} className="phase-col">
              <div className="phase-pair">
                <div
                  className="phase-bar muted"
                  style={{ height: `${row.generic}%` }}
                  title={`Generic: ${row.generic}%`}
                />
                <div
                  className="phase-bar brass"
                  style={{ height: `${row.clone}%` }}
                  title={`Clone: ${row.clone}%`}
                />
              </div>
              <div className="phase-delta">+{(row.clone - row.generic).toFixed(1)}</div>
              <div className="phase-name">{row.phase}</div>
            </div>
          ))}
        </div>
      </div>
    </figure>
  );
}

/* -------------------------------------------------------------------------- */
/* 3. Pivot #3: Live Temperature Trap Slider                                  */
/* -------------------------------------------------------------------------- */

const SAMPLE_MOVES = [
  { san: "Qd2", logit: 2.55, tag: "Natural plan" },
  { san: "Be3", logit: 1.88, tag: "Solid dev" },
  { san: "Nf3", logit: 1.32, tag: "Flexible" },
  { san: "a3", logit: 0.78, tag: "Slow prophylactic" },
  { san: "h4", logit: 0.32, tag: "Wild flank push" },
];

export function TemperatureTrapExplorer() {
  const [temp, setTemp] = useState(1.03);

  const probs = useMemo(
    () => softmaxWithTemperature(SAMPLE_MOVES.map((m) => m.logit), temp),
    [temp]
  );

  const regime =
    temp <= 0.5
      ? {
          tone: "crimson",
          badge: "Too Rigid · Crushed at 38.7%",
          desc: "At T = 0.35, the #1 move hogs almost all the probability. Generic Maia turned robotic and razor-sharp (playing 1.e4 500/500 times), while the clone got locked into repetitive habits and lost 29% of the moves I actually play.",
        }
      : temp <= 1.15
        ? {
            tone: "sage",
            badge: "Calibrated Sweet Spot · 47.9% (2k) / 48.5% (m11)",
            desc: "Around T = 1.03 (fitted on unseen games; testing T = 0.98 on KL+WDL dipped to 46.7%, so we kept 1.03), the clone keeps natural human spread (99.7% 2.Nc3, 96.6% 1...g6) and scores 47.9% over 2k full games and 48.5% from move 11.",
          }
        : {
            tone: "brass",
            badge: "Too Noisy · Drifting Toward Blunders",
            desc: "Pushing temperature too high flattens the probabilities, giving fringe moves like h4 way too much weight and leaking tactical blunders.",
          };

  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Interactive · Pivot 3</div>
          <h3 className="viz-title">The Temperature Trap: Why “Confident” Got Crushed</h3>
        </div>
        <span className={`viz-badge ${regime.tone}`}>{regime.badge}</span>
      </div>

      <div className="slider-wrap">
        <div className="slider-top-row">
          <span>
            Sampling temperature: <strong className="tone-brass">T = {temp.toFixed(2)}</strong>
          </span>
          <div className="preset-mini-row">
            <button
              type="button"
              className={`stop-pill${Math.abs(temp - 0.35) < 0.02 ? " active" : ""}`}
              onClick={() => setTemp(0.35)}
            >
              Old 0.35
            </button>
            <button
              type="button"
              className={`stop-pill${Math.abs(temp - 1.03) < 0.02 ? " active" : ""}`}
              onClick={() => setTemp(1.03)}
            >
              Shipped 1.03
            </button>
            <button
              type="button"
              className={`stop-pill${Math.abs(temp - 1.45) < 0.02 ? " active" : ""}`}
              onClick={() => setTemp(1.45)}
            >
              Wild 1.45
            </button>
          </div>
        </div>
        <input
          type="range"
          className="vienna-range"
          min={0.25}
          max={1.5}
          step={0.01}
          value={temp}
          aria-label="Sampling temperature"
          onChange={(e) => setTemp(Number(e.target.value))}
        />
      </div>

      <div className="prob-bars-list">
        {SAMPLE_MOVES.map((m, i) => {
          const pct = probs[i] * 100;
          return (
            <div key={m.san} className="prob-row">
              <div className="prob-move">
                <strong>{m.san}</strong>
                <span>{m.tag}</span>
              </div>
              <div className="bar-track prob-track">
                <div
                  className={`bar-fill ${i === 0 ? "brass" : "sage"}`}
                  style={{ width: `${Math.max(1.5, pct)}%` }}
                />
              </div>
              <span className="prob-pct">{pct.toFixed(1)}%</span>
            </div>
          );
        })}
      </div>

      <p className="viz-callout">{regime.desc}</p>
    </figure>
  );
}

/* -------------------------------------------------------------------------- */
/* 4. Style Fingerprint Dumbbell Chart (Full Game vs Move 11+ Only)           */
/* -------------------------------------------------------------------------- */

interface TraitRow {
  label: string;
  unit: string;
  min: number;
  max: number;
  generic: number;
  real: number;
  clone: number;
  note: string;
}

const MOVE11_TRAITS: TraitRow[] = [
  {
    label: "Queen moves (moves 11–40)",
    unit: "%",
    min: 14,
    max: 21,
    generic: 16.28,
    real: 18.54,
    clone: 18.37,
    note: "0.92 closeness on unseen games",
  },
  {
    label: "Piece retreats",
    unit: "%",
    min: 12,
    max: 16.5,
    generic: 13.5,
    real: 15.23,
    clone: 15.09,
    note: "0.92 closeness on unseen games",
  },
  {
    label: "Pawn pushes (moves 11–40)",
    unit: "%",
    min: 18.5,
    max: 24,
    generic: 22.48,
    real: 20.36,
    clone: 19.71,
    note: "1.31 closeness (fewer pawn moves, more piece play)",
  },
];

const FULL_GAME_TRAITS: TraitRow[] = [
  {
    label: "Castles kingside",
    unit: "%",
    min: 70,
    max: 96,
    generic: 77.75,
    real: 87.95,
    clone: 91.55,
    note: "Almost always castles early on the kingside (1.35 closeness)",
  },
  {
    label: "Bishop-takes-Knight trades",
    unit: "/100g",
    min: 50,
    max: 82,
    generic: 56.2,
    real: 69.64,
    clone: 73.8,
    note: "Happily gives up the bishop pair (1.31 closeness)",
  },
  {
    label: "First to reach +3 material",
    unit: "%",
    min: 45,
    max: 62,
    generic: 49.6,
    real: 58.1,
    clone: 53.6,
    note: "Often grabs the early edge",
  },
  {
    label: "Converts a +3 lead into a win",
    unit: "%",
    min: 72,
    max: 88,
    generic: 84.5,
    real: 75.7,
    clone: 79.1,
    note: "Even inherited my habit of blowing winning games",
  },
];

export function StyleFingerprintVisual() {
  const [mode, setMode] = useState<"move11" | "full">("move11");
  const rows = mode === "move11" ? MOVE11_TRAITS : FULL_GAME_TRAITS;

  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Beyond Openings · Style Proof</div>
          <h3 className="viz-title">Does It Still Play Like Me After Move 10?</h3>
        </div>
        <div className="segmented-toggle" role="tablist" aria-label="Style scope">
          <button
            type="button"
            role="tab"
            aria-selected={mode === "move11"}
            className={`seg-btn${mode === "move11" ? " active" : ""}`}
            onClick={() => setMode("move11")}
          >
            Move 11+ Only
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={mode === "full"}
            className={`seg-btn${mode === "full" ? " active" : ""}`}
            onClick={() => setMode("full")}
          >
            Full Game
          </button>
        </div>
      </div>

      <div className="dumbbell-legend">
        <span><i className="dot muted" /> Generic Maia</span>
        <span><i className="dot sage-ring" /> Real Me</span>
        <span><i className="dot brass" /> My Clone</span>
      </div>

      <div className="dumbbell-list">
        {rows.map((r) => {
          const pct = (v: number) =>
            Math.max(2, Math.min(98, ((v - r.min) / (r.max - r.min)) * 100));
          const gX = pct(r.generic);
          const mX = pct(r.real);
          const cX = pct(r.clone);
          const bridgeLeft = Math.min(gX, cX);
          const bridgeWidth = Math.abs(cX - gX);
          return (
            <div key={r.label} className="dumbbell-row">
              <div className="dumbbell-meta">
                <strong>{r.label}</strong>
                <span>{r.note}</span>
              </div>
              <div className="dumbbell-track">
                <div
                  className="dumbbell-bridge"
                  style={{ left: `${bridgeLeft}%`, width: `${bridgeWidth}%` }}
                />
                <div
                  className="dumbbell-dot muted"
                  style={{ left: `${gX}%` }}
                  title={`Generic Maia: ${r.generic}${r.unit}`}
                />
                <div
                  className="dumbbell-dot sage-ring"
                  style={{ left: `${mX}%` }}
                  title={`Real Me: ${r.real}${r.unit}`}
                />
                <div
                  className="dumbbell-dot brass"
                  style={{ left: `${cX}%` }}
                  title={`My Clone: ${r.clone}${r.unit}`}
                />
              </div>
              <div className="dumbbell-nums">
                <span>Gen {r.generic.toFixed(1)}{r.unit}</span>
                <span className="tone-sage">Me {r.real.toFixed(1)}{r.unit}</span>
                <span className="tone-brass">Clone {r.clone.toFixed(1)}{r.unit}</span>
              </div>
            </div>
          );
        })}
      </div>

      <figcaption className="viz-caption">
        {mode === "move11"
          ? "Dropped cold into move 11 of unseen test games (zero opening help), the held-out KL+WDL clone lands at 0.92 median closeness to my real continuations (distance |c−1| = 0.08, zero overshoots)."
          : "Across 2,000 full games from move 1, KL+WDL trimmed full-game overshoot from 1.45 down to 1.38 (distance |c−1| = 0.38 vs. 0.45 in v1; retreats 1.75) while keeping natural 96.6% 1...g6 variety and my habit of fumbling some +3 leads."}
      </figcaption>
    </figure>
  );
}

/* -------------------------------------------------------------------------- */
/* 5. Pivot #4: 1-Peak vs 3-Gear Think-Time Curve + Turing Test Scoreboard    */
/* -------------------------------------------------------------------------- */

export function ThinkTimeRhythmExplorer() {
  const [modelVer, setModelVer] = useState<"v2" | "v1">("v2");

  const curves = useMemo(() => {
    const W = 520;
    const H = 132;
    const padL = 12;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const maxSec = 7.5;
    const steps = 110;

    // Illustrative recapture distribution matching actual test medians:
    // v1 (K=1): single smeared curve around 1.63s
    // v2 (K=3): 46% snap (~0.45s), 36% normal (~1.55s), 18% verify (~4.1s) -> median ~1.37s
    const xs: number[] = [];
    const v1Vals: number[] = [];
    const g1Vals: number[] = [];
    const g2Vals: number[] = [];
    const g3Vals: number[] = [];
    const v2Vals: number[] = [];

    for (let i = 0; i <= steps; i++) {
      const x = 0.04 + (i / steps) * maxSec;
      xs.push(x);
      v1Vals.push(logNormalPdf(x, Math.log(1.63), 0.72));
      const c1 = 0.45 * logNormalPdf(x, Math.log(0.45), 0.44);
      const c2 = 0.37 * logNormalPdf(x, Math.log(1.55), 0.38);
      const c3 = 0.18 * logNormalPdf(x, Math.log(4.1), 0.32);
      g1Vals.push(c1);
      g2Vals.push(c2);
      g3Vals.push(c3);
      v2Vals.push(c1 + c2 + c3);
    }

    const peakY = Math.max(...v1Vals, ...v2Vals) * 1.08;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const toX = (sec: number) => padL + (sec / maxSec) * plotW;
    const toY = (val: number) => padT + (1 - val / peakY) * plotH;
    const baseY = padT + plotH;

    const toLine = (arr: number[]) =>
      arr.map((v, i) => `${i === 0 ? "M" : "L"}${toX(xs[i]).toFixed(1)},${toY(v).toFixed(1)}`).join(" ");
    const toArea = (arr: number[]) =>
      `${toLine(arr)} L${toX(xs[xs.length - 1]).toFixed(1)},${baseY.toFixed(1)} L${toX(xs[0]).toFixed(1)},${baseY.toFixed(1)} Z`;

    return {
      W,
      H,
      baseY,
      toX,
      v1Line: toLine(v1Vals),
      v1Area: toArea(v1Vals),
      v2Line: toLine(v2Vals),
      v2Area: toArea(v2Vals),
      g1Area: toArea(g1Vals),
      g2Area: toArea(g2Vals),
      g3Area: toArea(g3Vals),
    };
  }, []);

  const turingRows = [
    { label: "Real me (same times, shuffled order)", pct: 1.6, tone: "muted" },
    { label: "My clone v2.1 (same times, shuffled order)", pct: 1.9, tone: "muted" },
    { label: "Real Chess.com opponents", pct: 6.7, tone: "muted" },
    { label: "Real me (unseen test games)", pct: 70.8, tone: "sage" },
    { label: "My clone v2.1 GRU (1,995 timed 3+0 games)", pct: 93.4, tone: "brass" },
  ];

  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Interactive · Pivot 4</div>
          <h3 className="viz-title">Clock Rhythm: 1 Bell Curve vs. 3 Human Gears</h3>
        </div>
        <div className="segmented-toggle" role="tablist" aria-label="Think-time model version">
          <button
            type="button"
            role="tab"
            aria-selected={modelVer === "v1"}
            className={`seg-btn${modelVer === "v1" ? " active" : ""}`}
            onClick={() => setModelVer("v1")}
          >
            v1 · Single Curve
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={modelVer === "v2"}
            className={`seg-btn${modelVer === "v2" ? " active" : ""}`}
            onClick={() => setModelVer("v2")}
          >
            v2.1 · Causal GRU + 3-Gear
          </button>
        </div>
      </div>

      <div className="curve-box">
        <svg
          viewBox={`0 0 ${curves.W} ${curves.H}`}
          className="curve-svg"
          role="img"
          aria-label="Think time distribution on a recapture position"
        >
          {[0, 1, 2, 3, 4, 5, 6, 7].map((sec) => (
            <g key={sec}>
              <line
                x1={curves.toX(sec)}
                x2={curves.toX(sec)}
                y1={10}
                y2={curves.baseY}
                stroke="rgba(176, 158, 136, 0.1)"
              />
              <text
                x={curves.toX(sec)}
                y={curves.H - 5}
                textAnchor="middle"
                className="elo-axis-label"
              >
                {sec}s
              </text>
            </g>
          ))}

          {modelVer === "v1" ? (
            <>
              <path d={curves.v1Area} fill="rgba(224, 108, 101, 0.22)" />
              <path d={curves.v1Line} fill="none" stroke="#e06c65" strokeWidth={2.2} />
              <text x={curves.toX(2.4)} y={30} className="curve-anno crimson">
                Smeared average (1.63s)
              </text>
            </>
          ) : (
            <>
              <path d={curves.g1Area} fill="rgba(142, 179, 128, 0.24)" />
              <path d={curves.g2Area} fill="rgba(212, 168, 83, 0.18)" />
              <path d={curves.g3Area} fill="rgba(224, 108, 101, 0.2)" />
              <path d={curves.v2Line} fill="none" stroke="#ecd08b" strokeWidth={2.3} />
              <text x={curves.toX(0.55)} y={24} className="curve-anno sage">
                1. Reflex snap
              </text>
              <text x={curves.toX(1.7)} y={52} className="curve-anno brass">
                2. Normal
              </text>
              <text x={curves.toX(4.15)} y={84} className="curve-anno crimson">
                3. Double-check
              </text>
            </>
          )}
        </svg>

        <div className="gate-pills">
          <span className={`gate-pill ${modelVer === "v2" ? "pass" : "fail"}`}>
            Recaptures (held-out): {modelVer === "v2" ? "1.46s sampled (real 1.50s)" : "1.63s / 1.76s"}
          </span>
          <span className={`gate-pill ${modelVer === "v2" ? "pass" : "fail"}`}>
            Under 10s left: {modelVer === "v2" ? "0.76s ✓ (real 0.80s)" : "0.96s / 1.06s"}
          </span>
          <span className="gate-pill pass">
            Complex middlegame: {modelVer === "v2" ? "4.50s (actual 4.40s)" : "4.30s"}
          </span>
        </div>
      </div>

      {/* Turing test scoreboard */}
      <div className="turing-block">
        <div className="turing-title">
          Player-vs-Opponents Clock Detector (adversarial Real-vs-Clone AUC cut from 0.95 → 0.75 test / 0.58 val; 0.52 shuffled)
        </div>
        <div className="prob-bars-list">
          {turingRows.map((row) => (
            <div key={row.label} className="turing-row">
              <span className="turing-label">{row.label}</span>
              <div className="bar-track">
                <div className={`bar-fill ${row.tone}`} style={{ width: `${row.pct}%` }} />
              </div>
              <strong className={`turing-pct tone-${row.tone}`}>{row.pct.toFixed(1)}%</strong>
            </div>
          ))}
        </div>
      </div>
    </figure>
  );
}

/* -------------------------------------------------------------------------- */
/* 6. Era Calibration & Instinct vs. Deep Thought Charts                      */
/* -------------------------------------------------------------------------- */

const ERA_ARENA_ROWS = [
  { era: "Jan 2021", elo: 700, score: 33.5, delta: "-119", calibrated: false },
  { era: "Mar 2021", elo: 950, score: 43.2, delta: "-47", calibrated: false },
  { era: "Mid 2021", elo: 1150, score: 50.5, delta: "+3", calibrated: true },
  { era: "2022–23", elo: 1380, score: 51.0, delta: "+7", calibrated: true },
  { era: "2024–25", elo: 1500, score: 46.5, delta: "-24", calibrated: true },
  { era: "Now", elo: 1660, score: 49.2, delta: "-5", calibrated: true },
];

export function EraCalibrationChart() {
  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">Pivot 5 · Testing the Time Machine</div>
          <h3 className="viz-title">Does Scrubbing to Past Years Really Match That Rating?</h3>
        </div>
        <span className="viz-badge sage">1,200 calibration games</span>
      </div>

      <div className="arena-chart">
        <div className="arena-legend-row">
          <span className="arena-legend-dash" aria-hidden="true" />
          <span>Dashed line = 50% (dead even with Generic Maia at that rating)</span>
        </div>

        <div className="arena-vals-row">
          {ERA_ARENA_ROWS.map((row) => (
            <div key={row.era} className="arena-val">
              {row.score.toFixed(1)}%
            </div>
          ))}
        </div>

        <div className="arena-plot-area">
          <div
            className="arena-midline"
            style={{ bottom: `${(50 / 65) * 100}%` }}
            aria-hidden="true"
          />
          <div className="arena-bars-plot">
            {ERA_ARENA_ROWS.map((row) => (
              <div key={row.era} className="arena-bar-slot">
                <div
                  className={`arena-bar ${row.calibrated ? "brass" : "crimson"}`}
                  style={{ height: `${Math.min(100, (row.score / 65) * 100)}%` }}
                />
              </div>
            ))}
          </div>
        </div>

        <div className="arena-labels-row">
          {ERA_ARENA_ROWS.map((row) => (
            <div key={row.era} className="arena-label-cell">
              <div className="arena-elo">{row.elo}</div>
              <div className="arena-era">{row.era}</div>
            </div>
          ))}
        </div>
      </div>

      <figcaption className="viz-caption">
        From 1150 to 1660 (mid-2021 through today), the clone scores right around 50% against generic Maia at that exact rating. Below ~950 (early 2021), sparse training data makes it play noticeably softer than a real 700.
      </figcaption>
    </figure>
  );
}

const INSTINCT_SLICES = [
  { bucket: "≤ 0.2s", sub: "Reflex / premove", pct: 90.4 },
  { bucket: "0.2–1s", sub: "Fast instinct", pct: 80.0 },
  { bucket: "1–3s", sub: "Blitz flow", pct: 66.5 },
  { bucket: "3–8s", sub: "Calculation", pct: 50.4 },
  { bucket: "> 8s", sub: "Deep think", pct: 36.5 },
];

export function InstinctVsThoughtChart() {
  return (
    <figure className="viz-card">
      <div className="viz-header">
        <div>
          <div className="viz-kicker">The Humbling Takeaway</div>
          <h3 className="viz-title">How Predictable I Am vs. How Long I Think</h3>
        </div>
      </div>

      <div className="prob-bars-list">
        {INSTINCT_SLICES.map((s) => (
          <div key={s.bucket} className="prob-row">
            <div className="prob-move">
              <strong>{s.bucket}</strong>
              <span>{s.sub}</span>
            </div>
            <div className="bar-track prob-track">
              <div
                className={`bar-fill ${s.pct >= 75 ? "brass" : s.pct >= 50 ? "sage" : "muted"}`}
                style={{ width: `${s.pct}%` }}
              />
            </div>
            <span className="prob-pct">{s.pct.toFixed(1)}%</span>
          </div>
        ))}
      </div>

      <figcaption className="viz-caption">
        Exact move match rate on unseen games, split by how long I actually spent on the move. Instinct is 90% learnable; 10-second blitz ideas stay stubbornly human.
      </figcaption>
    </figure>
  );
}
