import { BlitzCloneWidget } from "./BlitzCloneWidget";
import {
  CapacityLadderExplorer,
  EraCalibrationChart,
  InstinctVsThoughtChart,
  RepertoireDriftVisual,
  StyleFingerprintVisual,
  TemperatureTrapExplorer,
  ThinkTimeRhythmExplorer,
} from "./ArticleVisuals";

const SOURCE_REPO_URL = ((import.meta.env.VITE_SOURCE_URL as string | undefined) ?? "").trim();

const PIVOT_CARDS = [
  {
    num: "01",
    href: "#pivot-1",
    title: "The Phantom Slump",
    summary: "A losing 2.d4 side-quest hid inside our test games.",
  },
  {
    num: "02",
    href: "#pivot-2",
    title: "Unfreeze the Whole Brain",
    summary: "Full fine-tuning with KL & WDL anchors beat head-only, LoRA, and plain SFT.",
  },
  {
    num: "03",
    href: "#pivot-3",
    title: "The Temperature Trap",
    summary: "Hardcoded T = 0.35 got crushed 38.7%; fitted 1.03 recovered to 48%.",
  },
  {
    num: "04",
    href: "#pivot-4",
    title: "Clock Rhythm & Resignations",
    summary: "A 3-gear clock, opponent pacing, and refitted resignations fixed blitz feel.",
  },
  {
    num: "05",
    href: "#pivot-5",
    title: "Quality Over Compression",
    summary: "Skipped lossy INT8 and oversized 23M weights; stress-tested the 2021–2026 time machine.",
  },
];

export function BlogPost({ onOpenBoardOnly }: { onOpenBoardOnly: () => void }) {
  return (
    <div className="essay-page">
      {/* Slim editorial top bar */}
      <nav className="site-nav" aria-label="Site navigation">
        <div className="site-nav-inner">
          <a href="#top" className="site-logo">
            <span className="site-logo-mark" aria-hidden="true">
              ♞
            </span>
            <span>sserrot.me</span>
          </a>
          <div className="site-nav-links">
            <a href="#play-board">Play</a>
            <a href="#pivots">5 Pivots</a>
            <button type="button" className="nav-action-btn" onClick={onOpenBoardOnly}>
              Board only
            </button>
            {SOURCE_REPO_URL && (
              <a href={SOURCE_REPO_URL} target="_blank" rel="noreferrer">
                GitHub ↗
              </a>
            )}
          </div>
        </div>
      </nav>

      {/* Editorial Hero */}
      <header id="top" className="essay-hero">
        <div className="essay-eyebrow">Interactive Post · Personal Chess AI</div>
        <h1 className="essay-h1">
          Teaching a Chess Bot to Play Like Me (and Think on My Clock)
        </h1>
        <p className="essay-lead">
          Over the last six years, I played <strong>13,047 games of 3+0 blitz chess</strong> —
          nearly half a million moves, each stamped to a tenth of a second. I wanted to see if a
          neural net could learn my openings, my middlegame habits, and even my clock rhythm, then
          run <strong>entirely inside a browser tab</strong> with no server behind it.
        </p>

        <div className="hero-stats-strip">
          <div className="hero-stat">
            <strong>13,047</strong>
            <span>3+0 blitz games</span>
          </div>
          <div className="hero-stat">
            <strong>63.3%</strong>
            <span>exact move match</span>
          </div>
          <div className="hero-stat">
            <strong>+2.6 pts</strong>
            <span>lift on novel boards</span>
          </div>
          <div className="hero-stat">
            <strong>100%</strong>
            <span>in-browser WASM</span>
          </div>
        </div>
      </header>

      {/* Embedded Live Playable Board (Full breakout width) */}
      <section className="essay-breakout" aria-label="Interactive blitz chess clone">
        <BlitzCloneWidget embedded onToggleStandalone={onOpenBoardOnly} />
        <p className="embed-hint-line">
          Make a move above to start a 3+0 game, or drag the timeline below the board to face
          earlier versions of me from 2021 to 2026. Scroll down for how it was built — and the five
          times real data forced us to change course.
        </p>
      </section>

      {/* Main Article Prose */}
      <article className="essay-body">
        <p>
          Playing Stockfish feels like playing a calculator. Playing{" "}
          <a href="https://github.com/CSSLab/maia3" target="_blank" rel="noreferrer">
            Maia-3
          </a>{" "}
          feels like playing a believable human at your rating — just not <em>you</em>.
        </p>
        <p>
          My goal was to personalize Maia-3 (a compact 5-million-parameter chess neural net) on my
          own archive, pair it with a tiny clock-rhythm model so it pauses, rushes, and flags like I
          do, and ship the whole thing as static files so anyone can play me right inside this post.
        </p>
        <p>
          Getting there wasn&apos;t a straight line. Almost every reasonable first guess looked fine
          on paper and then tripped over real data once we actually tested it. Here is the clean
          breakdown of what we tried, what surprised us, and how we adjusted course.
        </p>

        {/* Course-correction roadmap */}
        <section id="pivots" className="roadmap-section">
          <h2 className="essay-h2">The Build in Five Course Corrections</h2>
          <div className="pivot-grid">
            {PIVOT_CARDS.map((card) => (
              <a key={card.num} href={card.href} className="pivot-card">
                <span className="pivot-num">{card.num}</span>
                <strong>{card.title}</strong>
                <span>{card.summary}</span>
              </a>
            ))}
          </div>
        </section>

        {/* Architecture overview */}
        <section className="essay-section">
          <h2 className="essay-h2">First: How It Runs With Zero Backend</h2>
          <p>
            Instead of paying for a GPU server, the entire bot runs locally inside your browser tab
            using WebAssembly (<code>onnxruntime-web</code>). When this page loads, your browser
            fetches four small static files and caches them:
          </p>
          <div className="arch-strip">
            <div className="arch-node">
              <span className="arch-tag">20.2 MB</span>
              <strong>Chess Brain</strong>
              <p>Fine-tuned Maia-3 predicting human move probabilities from the last 8 positions.</p>
            </div>
            <span className="arch-arrow" aria-hidden="true">
              →
            </span>
            <div className="arch-node">
              <span className="arch-tag">265 KB</span>
              <strong>Clock Brain</strong>
              <p>3-gear rhythm model turning position complexity and recent pace into a think time.</p>
            </div>
            <span className="arch-arrow" aria-hidden="true">
              →
            </span>
            <div className="arch-node">
              <span className="arch-tag">37 KB</span>
              <strong>Profile &amp; Elo Curve</strong>
              <p>Low-clock panic adjustments, resignation rule, and anonymized monthly ratings.</p>
            </div>
          </div>
          <p>
            Computing a move in the browser only takes a few milliseconds. The board then waits out
            the sampled human think time (subtracting inference time so the clock stays honest)
            while letting you queue premoves just like on a live chess server.
          </p>
        </section>

        {/* Pivot 1 */}
        <section id="pivot-1" className="essay-section">
          <div className="section-kicker">Course Correction 01</div>
          <h2 className="essay-h2">The Phantom Opening Slump</h2>
          <div className="pivot-summary-box">
            <div>
              <strong>First try:</strong> Split all 13,047 games strictly by time (oldest ~11.5k to
              train, next 750 to tune, newest 750 locked away as the final exam) and fine-tune on
              everything.
            </div>
            <div>
              <strong>Surprise:</strong> Huge improvement as Black (+5.8 pts), weirdly flat as
              White.
            </div>
            <div>
              <strong>Pivot:</strong> Filter out off-repertoire White opening experiments from moves
              1–10 during training while keeping every middlegame intact — no hardcoded opening
              book.
            </div>
          </div>
          <p>
            Digging into the archive explained the lopsided score immediately. For roughly 12,000
            games, I was a creature of extreme habit: <code>1.e4</code> followed by{" "}
            <code>2.Nc3</code> as White (~93%), and <code>1...g6</code> as Black (~96%).
          </p>
          <p>
            Then, right inside my newest 750 games — the exact final-exam window — I went on a brief{" "}
            <code>2.d4</code> experiment as White and got beat up with it (scoring{" "}
            <strong>44.2%</strong> vs. <strong>51.0%</strong> with my usual <code>2.Nc3</code>).
            That forced a real design choice: clone my brief losing detour, or clone the repertoire
            I built over 12,000 games? Skipping only moves 1–10 of those detours let the model learn
            my real repertoire purely in its weights.
          </p>
          <RepertoireDriftVisual />
        </section>

        {/* Pivot 2 */}
        <section id="pivot-2" className="essay-section">
          <div className="section-kicker">Course Correction 02</div>
          <h2 className="essay-h2">“Just Tune the Last Layer” Was Wrong</h2>
          <div className="pivot-summary-box">
            <div>
              <strong>First assumption:</strong> Personal chess style mostly lives in openings, so
              freezing the neural net and retraining only the final output layer (132k weights)
              should be plenty.
            </div>
            <div>
              <strong>What the data showed:</strong> Unfreezing deeper layers improved middlegame
              predictions at every step — and head-only actually <em>lost</em> playing strength in
              real games.
            </div>
            <div>
              <strong>Pivot:</strong> Unfreeze all 5.1M weights directly from base Maia in a single
              3-epoch run — and add light KL &amp; value-head anchors to base Maia so the clone
              learns my habits without forgetting chess or collapsing into robotic repetition.
            </div>
          </div>
          <p>
            Drag the slider below to step through the full progression we ran on the exact same
            split — including head-only, rank-32 LoRA, plain full fine-tuning, and our final{" "}
            <strong>KL + WDL anchored</strong> upgrade. Notice how unfreezing all 5.1 million
            weights helped well past move 10, and anchoring lightly to base Maia lifted accuracy in
            every single phase (<strong>+2.59 pts</strong> even on novel boards seen fewer than 5
            times), cut value-head drift by <strong>58%</strong>, restored my natural{" "}
            <strong>96.6%</strong> <code>1...g6</code> variety instead of robotic 100% mode
            collapse, and boosted move-11 strength by +2.2 pts.
          </p>
          <CapacityLadderExplorer />

          <details className="nerd-drawer">
            <summary>Under the hood: KL+WDL anchors, LoRA check, data saturation &amp; a 100× GPU speedup</summary>
            <p>
              We also tested LoRA adapters (ranks 8 and 32 on all attention and MLP layers, plus
              trainable move head): rank 32 tied plain SFT on top-1 accuracy (<strong>63.14%</strong>)
              but had worse log-loss and dropped to <strong>45.0%</strong> playing strength against
              generic Maia, so we rejected it. Adding forward policy KL (<code>0.10</code>) plus WDL
              value-head KL (<code>0.50</code>) against frozen base Maia-3 cleared all 7 automated
              promotion gates over plain SFT (<strong>63.28%</strong> headline,{" "}
              <strong>+1.91 pts</strong> moves 11+, <strong>56.94%</strong> middlegame,{" "}
              <strong>61.23%</strong> endgame). On data size, accuracy plateaued right around 8,000
              games (hitting <strong>65.45%</strong> on pure <code>2.Nc3</code> windows). While
              profiling the first run, we also caught a 256-iteration Python loop inside upstream
              Maia-3&apos;s promotion indexing that ate 42% of every step — vectorizing it dropped
              that step from <code>64.7 ms</code> to <code>0.61 ms</code> and brought a full
              5.1M-parameter epoch down to ~73 seconds on a single RTX 3080 (~90s with the frozen KL
              teacher pass).
            </p>
          </details>
        </section>

        {/* Pivot 3 */}
        <section id="pivot-3" className="essay-section">
          <div className="section-kicker">Course Correction 03</div>
          <h2 className="essay-h2">The Temperature Trap</h2>
          <div className="pivot-summary-box">
            <div>
              <strong>First try:</strong> Use a low sampling temperature (<code>T = 0.35</code>) so
              the bot plays its top move confidently most of the time.
            </div>
            <div>
              <strong>Surprise:</strong> In a 1,000-game strength test against generic Maia at the
              same rating (1650), my clone got crushed — scoring just <strong>38.7%</strong>.
            </div>
            <div>
              <strong>Pivot:</strong> Stop guessing temperature. Fit a single calibration scalar on
              unseen validation games → <strong>T = 1.03</strong>. Match score jumped from 38.7% to{" "}
              <strong>48.1%</strong> (1k check; our upgraded KL+WDL release scores{" "}
              <strong>47.9%</strong> over 2k full games and <strong>48.5%</strong> from move 11,
              keeping natural <code>99.7%</code> <code>2.Nc3</code> and <code>96.6%</code>{" "}
              <code>1...g6</code> variety — testing <code>T = 0.98</code> dipped to 46.7%, so we
              kept 1.03).
            </div>
          </div>
          <p>
            Before shipping, we set a simple guardrail: play 1,000 real games against generic Maia
            at the same rating and make sure the clone lands between 46% and 54% (strong enough that
            fine-tuning didn&apos;t break its tactics). Drag the slider below to see why{" "}
            <code>T = 0.35</code> backfired so badly.
          </p>
          <TemperatureTrapExplorer />
        </section>

        {/* Post-opening style proof */}
        <section className="essay-section">
          <h2 className="essay-h2">Proof It&apos;s Not Just an Opening Trick</h2>
          <p>
            Anyone can memorize ten opening moves and look smart on paper. The tougher question is
            whether the clone still feels like me in an unfamiliar middlegame.
          </p>
          <p>
            To strip out openings completely, we dropped both generic Maia and a held-out clone cold
            into <strong>move 11 of unseen games</strong> and measured how they played from there.
            Toggle between <strong>Move 11+ Only</strong> and <strong>Full Game</strong> below — the
            clone even inherited my awkward habit of reaching a winning +3 position first and then
            throwing more of them than my opponents do.
          </p>
          <StyleFingerprintVisual />
        </section>

        {/* Pivot 4 */}
        <section id="pivot-4" className="essay-section">
          <div className="section-kicker">Course Correction 04</div>
          <h2 className="essay-h2">From Metronome to Blitz Heartbeat</h2>
          <div className="pivot-summary-box">
            <div>
              <strong>First try:</strong> Train a small model to predict a single average think time
              per move from board difficulty, remaining clock, and my last move&apos;s speed.
            </div>
            <div>
              <strong>Surprise:</strong> Failed two human sanity checks — sluggish on automatic
              recaptures (1.63s) and too slow under 10 seconds left (1.06s).
            </div>
            <div>
              <strong>Pivot:</strong> Inspired by{" "}
              <a
                href="https://healeycodes.com/fingerprinting-chess-players-by-their-move-timings"
                target="_blank"
                rel="noreferrer"
              >
                Andrew Healey&apos;s timing-fingerprint post
              </a>
              , feed in my last 4 moves&apos; pace + streaks and switch from 1 bell curve to a{" "}
              <strong>3-gear mixture</strong> (reflex snap / normal / deep think).
            </div>
          </div>
          <p>
            Humans don&apos;t average out to 1.6 seconds on a recapture. Either you snap the piece
            back in under half a second, or you suddenly spot an in-between tactic and freeze for
            four seconds. A single bell curve smears those two peaks into one clumsy hump in the
            middle.
          </p>
          <p>
            After switching to the 3-gear rhythm model (verified on leak-free held-out KL+WDL
            features), under-10s pacing dropped to <strong>0.84s</strong>, complex middlegames hit{" "}
            <strong>4.48s</strong> (actual: 4.40s), and sampled recaptures hit{" "}
            <strong>1.36s</strong> (1.61s deterministic vs. my real 1.50s median). Two follow-up
            reality checks made blitz games feel even closer to real life: giving generic Maia its
            own <strong>pooled opponent clock model</strong> (so it stopped flagging artificially on
            my rhythm) and <strong>refitting the resignation rule</strong> on real training losses
            (resigning when down ≥3 material and below 8% win probability for two moves, with zero
            false resignations on won validation or test games). Across 2,000 timed 3+0 games on the
            upgraded bundle, resignations landed at <strong>49.8%</strong> (real me:{" "}
            <strong>51.2%</strong>, up from 28.7% legacy), median game length tightened from 90 to{" "}
            <strong>75 plies</strong> (real: 71), self-flagging sat at <strong>10.4%</strong> (real:
            11.7–13.2%), and timed match strength climbed +1.8 pts to <strong>47.1%</strong>.
          </p>
          <ThinkTimeRhythmExplorer />
          <p>
            The scoreboard above shows how a diagnostic audit unlocked the biggest behavioral jump
            in the entire project. When we trained an adversarial detector directly on{" "}
            <em>Real Me vs. My Clone</em> using 0.1-second timing sequences alone, the stateless
            3-gear MLP was still easy to spot (<strong>0.95 ROC-AUC</strong>) — dropping to a coin
            flip (<strong>0.49 AUC</strong>) when move order was shuffled. Ablating the sequence
            move-by-move uncovered a subtle train/inference bug: a hardcoded <code>ply &ge; 2</code>{" "}
            guardrail blocked instant move-1 plays (where I actually move in 0.1s 85% of the time),
            which alone accounted for 0.30 of the AUC gap. Fixing move 1 and upgrading to a{" "}
            <strong>stateful 32-feature Causal GRU + 3-gear MDN</strong> (carrying a 64-unit
            hidden rhythm state across every move of the game, running in pure TypeScript) cut
            held-out timing NLL to <strong>0.0146</strong> (down from 0.0410), collapsed validation
            adversarial AUC from <strong>0.94 to 0.58</strong>, and slashed untouched test
            detectability to <strong>0.75 ROC-AUC</strong> (<strong>63% accuracy</strong> vs. 88%
            before, with the remaining gap driven by chronological opening-tempo drift in my newest
            test games).
          </p>
        </section>

        {/* Pivot 5 */}
        <section id="pivot-5" className="essay-section">
          <div className="section-kicker">Course Correction 05</div>
          <h2 className="essay-h2">Browser Tradeoffs &amp; Testing the Time Machine</h2>
          <div className="pivot-summary-box">
            <div>
              <strong>First try:</strong> Compress the 20.2 MB browser model down to 6.5 MB with
              INT8 quantization — or scale up to the larger 23M / 79M Maia-3 checkpoints — and
              assume Maia&apos;s built-in Elo input scales cleanly back to 2021.
            </div>
            <div>
              <strong>What the data showed:</strong> INT8 compression changed about 1 in 48 moves
              (97.9% agreement, missing our 99% bar), and larger checkpoints break Cloudflare
              Pages&apos; 25 MB static-file limit (23M is <strong>87.5 MB</strong> FP32 /{" "}
              <strong>~27 MB</strong> INT8; 79M is <strong>301 MB</strong> FP32 and runs{" "}
              <strong>4.9× slower</strong> on CPU). We fine-tuned the full{" "}
              <strong>79M server-scale model</strong> anyway to measure the exact browser vs.
              server tradeoff: it jumps from <strong>63.3% → 65.1%</strong> headline Top-1 (
              <strong>+7.3 pts</strong> vs. generic) and <strong>doubles</strong> unseen
              middlegame/endgame personalization (<strong>61.0%</strong> moves 11+,{" "}
              <strong>63.5%</strong> endgame), while the 20.2 MB browser 5M model already captures{" "}
              <strong>75% of the total accuracy gain</strong> and{" "}
              <strong>99% of my opening repertoire</strong> with zero backend server.
            </div>
            <div>
              <strong>Pivot:</strong> Ship full-precision 5M FP32 in-browser (cached once, made
              smarter via KL+WDL, and paired with our 79M server benchmark for transparency) and
              document where the historical Elo timeline is calibrated vs. approximate.
            </div>
          </div>

          <figure className="viz-card" style={{ marginTop: 16 }}>
            <div className="viz-header">
              <div>
                <div className="viz-kicker">Browser vs. Server Benchmark</div>
                <h3 className="viz-title">What Fits in a Browser Tab (5M) vs. a Server GPU (79M)</h3>
              </div>
            </div>
            <div style={{ overflowX: "auto" }}>
              <table
                style={{
                  width: "100%",
                  borderCollapse: "collapse",
                  fontSize: 13,
                  lineHeight: 1.5,
                }}
              >
                <thead>
                  <tr style={{ borderBottom: "1px solid rgba(176, 158, 136, 0.25)", textAlign: "left" }}>
                    <th style={{ padding: "8px 10px" }}>Model</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>FP32 Size</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Headline Top-1</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Moves 11+</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Middlegame</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Endgame</th>
                    <th style={{ padding: "8px 10px", textAlign: "right" }}>Novel (&lt;5 seen)</th>
                  </tr>
                </thead>
                <tbody>
                  <tr style={{ borderBottom: "1px solid rgba(176, 158, 136, 0.12)" }}>
                    <td style={{ padding: "8px 10px" }}>Generic Maia-3 5M</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>20.2 MB</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>57.8%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>57.0%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>54.8%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>59.5%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>57.1%</td>
                  </tr>
                  <tr style={{ borderBottom: "1px solid rgba(176, 158, 136, 0.12)" }}>
                    <td style={{ padding: "8px 10px" }}>Generic Maia-3 79M (zero-shot)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>301 MB</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>59.5%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>58.9%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>56.6%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>61.7%</td>
                    <td style={{ padding: "8px 10px", textAlign: "right" }}>58.9%</td>
                  </tr>
                  <tr style={{ borderBottom: "1px solid rgba(176, 158, 136, 0.12)", background: "rgba(212, 168, 83, 0.08)" }}>
                    <td style={{ padding: "8px 10px", fontWeight: 700 }}>Browser Clone · 5M KL+WDL (live above)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>20.2 MB</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>63.3% (+5.5)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>58.9% (+1.9)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>56.9% (+2.1)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>61.2% (+1.7)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>59.7% (+2.6)</td>
                  </tr>
                  <tr style={{ background: "rgba(142, 179, 128, 0.10)" }}>
                    <td style={{ padding: "8px 10px", fontWeight: 700 }}>Server Clone · 79M KL+WDL (offline ceiling)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>301 MB</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>65.1% (+7.3)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>61.0% (+4.0)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>58.9% (+4.1)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>63.5% (+3.9)</td>
                    <td style={{ padding: "8px 10px", textAlign: "right", fontWeight: 700 }}>61.6% (+4.6)</td>
                  </tr>
                </tbody>
              </table>
            </div>
            <p style={{ marginTop: 10, marginBottom: 0, fontSize: 12.5, opacity: 0.85 }}>
              Both fine-tuned models tie on familiar openings (94.4% vs. 94.7% on positions seen ≥5
              times in training). All of 79M&apos;s +1.8 pt headline / -0.058 NLL edge comes from
              stronger generalization on unseen middlegames and endgames — while 5M keeps 75% of the
              total gain at 15× smaller download size and $0 hosting cost.
            </p>
          </figure>
          <p>
            Because Maia-3 accepts a target rating on every move, I added the{" "}
            <strong>Play Me Over Time</strong> scrubber right below the board so you can dial back
            through my 2021–2026 climb. To make sure it wasn&apos;t a gimmick, we played 1,200 test
            games pitting the clone at six historical ratings against generic Maia at those exact
            same ratings — and also checked whether feeding 2021&apos;s rating predicted my real
            2021 moves better than locking it at 1650 (it beat 1650 by +3.15 pts!).
          </p>
          <EraCalibrationChart />
          <p>
            One honest caveat on the scrubber: the model knows <strong>rating, not calendar date</strong>.
            Mid-2021 through today (1150 → 1660) scales cleanly in strength, while openings and
            pacing still lean toward my modern habits.
          </p>

          <details className="nerd-drawer">
            <summary>Under the hood: proving Chrome and Safari match Python</summary>
            <p>
              Moving a PyTorch chess model into browser JavaScript is notorious for subtle bugs
              (flipped board coordinates, castling rights, off-by-one history frames). We exported
              25 tricky validation positions — covering castling, en passant, promotions, checks,
              recaptures, and all five clock buckets — and verified locally in Node, Chromium, and
              WebKit WebAssembly that browser inference matches Python: input tensor diff{" "}
              <code>0.00e+0</code> (bit-exact), 32 rhythm/regime features <code>5.45e-6</code>,
              stateful GRU hidden state + MDN <code>1.28e-5</code>, and top-5 legal move
              probabilities <code>3.16e-6</code>.
            </p>
          </details>
        </section>

        {/* Closing */}
        <section className="essay-section">
          <h2 className="essay-h2">What It Feels Like to Play Yourself</h2>
          <p>
            Playing against your own clone is weirdly humbling. You watch it flick out your exact
            knight retreat, burn four seconds on the same dubious queen lunge you would have
            considered, and then flag you in a scramble.
          </p>
          <p>
            And splitting the exam results by how long I spent on each move sums up the entire
            project in one chart:
          </p>
          <InstinctVsThoughtChart />
          <p>
            Most of 3+0 blitz really is instinct, opening muscle memory, and clock rhythm — and a
            20 MB neural net running in a browser tab can copy an eerie amount of it. The weird
            ten-second ideas (and occasional hallucinations) are still stubbornly human.
          </p>

          <div className="closing-cta-card">
            <div>
              <strong>Want to try another game or train your own?</strong>
              <p>
                Jump back up to the board, try scrubbing to 2021 vs. 2026, or grab the open-source
                pipeline (AGPL-3.0, parameterized for any Chess.com username).
              </p>
            </div>
            <div className="closing-cta-actions">
              <a href="#play-board" className="btn btn-brass">
                ↑ Back to the board
              </a>
              <button type="button" className="btn" onClick={onOpenBoardOnly}>
                Board only view
              </button>
              {SOURCE_REPO_URL && (
                <a href={SOURCE_REPO_URL} target="_blank" rel="noreferrer" className="btn">
                  View Source ↗
                </a>
              )}
            </div>
          </div>
        </section>
      </article>

      <footer className="essay-site-footer">
        <span>sserrot.me · Built on Maia-3 (AGPL-3.0) · Runs 100% locally in your browser</span>
        {SOURCE_REPO_URL && (
          <a href={SOURCE_REPO_URL} target="_blank" rel="noreferrer">
            GitHub Source ↗
          </a>
        )}
      </footer>
    </div>
  );
}
