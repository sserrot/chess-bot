# Blitz clone and player analysis

Written 2026-11-30. Covers the analysis done on 29–30 November 2026 of (a) how closely the Maia-3 clone plays like the player, and (b) the player's own style, strengths and time habits.

Every number here comes from a script in [`scripts/`](scripts/) whose raw output is saved in [`outputs/`](outputs/). Section headings name the output file that backs them.

## 1. Summary

**The clone**

- On the newest 750 games (never trained on), the clone's top guess matches the player's move **61.5%** of the time, against **57.5%** for generic Maia-3 at the same rating. The gain is +3.97 points (95% range 3.56 to 4.39).
- Almost all of that gain is in the first 10 moves. After move 10 the clone is about 1 point better than generic.
- The player switched their White second move from 2.Nc3 to 2.d4 in the newest ~750 games. The current model was trained before that and still plays 2.Nc3.
- A realistic ceiling is roughly 64–66%. This is an estimate, not a measurement.

**The player**

- A system player who simplifies and grinds: strongest in the opening and in queenless endings, weakest in sharp middlegames with queens on.
- Does better holding bishops against knights (51.5% vs 48.6%), yet trades bishop for knight more often than opponents do.
- Wins material first more often than opponents, but converts it less reliably (75.4% vs 79.0%), and the biggest single cause is the clock.

## 2. Data and method

| Item | Value |
|---|---|
| Games | 13,030 Chess.com blitz games, Dec 2020 to Aug 2026 |
| Time control | 3+0 in 13,019 of them (99.9%) |
| Median rating | 1425 over the whole period (10th–90th percentile 1152–1643) |
| Overall score | 50.7% (6,288 wins, 6,110 losses, 621 draws in the 3+0 games) |
| Model scored | `artifacts/maia3_5m_personal.pt` dated 29 Nov 00:42 (last-layer fine-tune of Maia3-5M) |
| Held-out set | `data/test.jsonl`: newest 750 games, 28,535 player moves |

Things to keep in mind when reading the numbers:

- **Correlation, not cause.** The style and time figures are patterns in results. No chess engine has checked individual move quality.
- **Opponents are the control group.** They are the other side of the same games, matched by Chess.com at about the same rating.
- **The test set is slightly generous to the model.** These 750 games were used to pick the training checkpoint (though not to train on).
- **Raw scores are used**, not Elo-expected scores, because the PGN rating headers may be post-game ratings, which would contaminate an expected-score calculation. This was not verified.
- **Snapshots.** The repo's data was re-split during the analysis. All figures below are from the split dated 29 Nov 23:11.

## 3. How closely the clone plays like the player

### 3.1 Headline (`outputs/score_models.txt`, `outputs/combine.txt`)

| Model | Top-1 match | Loss (NLL, lower is better) |
|---|---|---|
| Generic Maia3-5M | 57.5% | 1.296 |
| Personal clone | 61.5% | 1.195 |

Per game, the clone's match rate has a median of 62.1% (10th percentile 48.4%, 90th percentile 75.0%).

### 3.2 By move number

| Moves | Positions | Generic | Clone | Gain |
|---|---|---|---|---|
| 1–5 | 3,740 | 64.5% | 79.1% | +14.6 |
| 6–10 | 3,700 | 53.4% | 63.1% | +9.7 |
| 11–15 | 3,641 | 53.5% | 55.5% | +2.0 |
| 16–20 | 3,461 | 54.9% | 55.8% | +0.9 |
| 21–30 | 5,694 | 56.7% | 57.4% | +0.7 |
| 31–40 | 3,860 | 58.3% | 59.2% | +0.9 |
| 41+ | 4,439 | 60.7% | 61.7% | +1.0 |

In positions the player has reached at least 5 times before (11.8% of moves), the clone scores 85.8% against 64.7% for generic. In all other positions it scores 58.2% against 56.5%.

### 3.3 By how long the player thought

| Think time | Positions | Generic | Clone |
|---|---|---|---|
| 0.2s or less | 2,070 | 68.5% | 88.7% |
| 0.2–1s | 5,456 | 68.3% | 76.2% |
| 1–3s | 10,730 | 62.6% | 63.9% |
| 3–8s | 7,975 | 47.5% | 48.8% |
| Over 8s | 2,304 | 33.5% | 34.6% |

### 3.4 By clock, colour and position type

| Slice | Positions | Generic | Clone | Gain |
|---|---|---|---|---|
| Over 120s left | 15,280 | 56.8% | 63.5% | +6.7 |
| 60–120s | 7,328 | 57.1% | 57.9% | +0.8 |
| 30–60s | 3,064 | 60.3% | 61.0% | +0.6 |
| 15–30s | 1,343 | 60.1% | 61.7% | +1.6 |
| 5–15s | 1,045 | 59.7% | 59.7% | 0.0 |
| Under 5s | 475 | 55.2% | 58.3% | +3.2 |
| As White | 13,795 | 55.7% | 57.8% | +2.0 |
| As Black | 14,740 | 59.2% | 64.9% | +5.8 |
| Captures | 6,608 | 80.0% | 82.6% | +2.6 |
| Recaptures | 3,275 | 86.6% | 86.7% | +0.2 |
| In check | 1,806 | 77.1% | 77.2% | +0.2 |
| Quiet moves | 20,546 | 49.3% | 54.0% | +4.7 |

As White the clone's loss (1.345) is no better than generic (1.343). That is the repertoire switch described in 3.6.

### 3.5 Self-consistency ceiling (`outputs/book.txt`)

How often the player repeats their own most common move, in positions they have reached 20+ times (leave-one-out):

| Moves | Share of positions that are repeats | Self-consistency |
|---|---|---|
| 1–5 | 79.7% | 93.4% |
| 6–10 | 9.1% | 80.4% |

Past move 10 almost no position repeats, so the ceiling cannot be measured this way. Held-out games stay in previously seen positions (5+ times) until a median of move 4.

A frequency table built from the player's own games does not beat the model: in covered positions it scores 84.3% against the model's 85.8%, and using it as an opening book changes the overall match rate by less than 0.1 points.

### 3.6 Repertoire (`outputs/book.txt`, `outputs/drift.txt`, `outputs/timep.txt`)

| Situation | Player's choice |
|---|---|
| White, move 1 | 1.e4 in 99.7% of 6,124 games |
| Black against 1.e4 | 1...g6 in 96.1% of 3,685 games |
| Black against 1.d4 | 1...g6 in 97.0% of 1,574 games |

White's second move changed in the newest 750 games:

| After 1.e4 and... | History | Newest 750 |
|---|---|---|
| 1...e5 | 2.Nc3 90% (n=2,389) | 2.d4 83% (n=143) |
| 1...e6 | 2.Nc3 96% (n=584) | 2.d4 74% (n=46) |
| 1...c6 | 2.Nc3 95% (n=573) | 2.d4 66% (n=32) |
| 1...g6 | 2.Nc3 94% (n=240) | 2.d4 76% (n=17) |
| 1...c5 | 2.Nc3 94% (n=995) | 2.Nc3 43%, 2.d4 37%, 2.c3 14% (n=49) |
| 1...d5 | 2.Nc3 91% (n=721) | 2.Nc3 45%, 2.e5 31%, 2.d4 22% (n=51) |

Results so far: 2.d4 has scored 44.2% in 241 recent games; 2.Nc3 scored 51.0% in 104 games over the same period and 50.3% across 5,741 games overall.

### 3.7 Other checks (`outputs/score_models.txt`, `outputs/combine.txt`)

- **Rating offset barely matters.** Adding 0 or 200 to the Chess.com rating gives 61.3% and 61.5% for the clone, 57.5% and 57.5% for generic. Offsets of −200, +400 and +600 are worse.
- **The clone is well calibrated.** Its average confidence in its top move is 63.6% against a 61.5% hit rate. When it is 90%+ confident it is right 92.0% of the time.

### 3.8 Ceiling estimate

This is a judgement, not a measurement:

- Learning the new White repertoire should lift moves 1–5 from 79% toward the 93% self-consistency level, worth roughly 1.5 points overall.
- The rest has to come from moves 11+, where the current last-layer-only training gained about 1 point. Published work on personalising Maia found 4–5 points overall from deeper fine-tuning.
- Together that suggests 64–66%. The player's unpredictability on long thinks (34.6% match on thinks over 8 seconds) caps it well below 100%.

## 4. Player style (`outputs/style_agg.txt`)

### 4.1 Behaviour: player against opponents

| Trait | Player | Opponents |
|---|---|---|
| Bishop takes knight, per 100 games | 64.5 | 54.1 |
| Knight takes bishop, per 100 games | 29.9 | 26.4 |
| Castles kingside | 86.1% | 64.2% |
| Castles queenside | 7.0% | 16.7% |
| Never castles | 7.0% | 19.1% |
| Median castling move | 7 | 10 |
| Captures, share of moves | 24.2% | 23.0% |
| Checks, share of moves | 7.3% | 6.9% |
| Piece retreats, share of moves | 12.0% | 10.4% |
| h-pawn pushes before move 20, per game | 0.18 | 0.69 |
| Queen moved by move 6 | 12.7% of games | 14.7% of games |

Share of moves by piece:

| | Pawn | Knight | Bishop | Rook | Queen | King |
|---|---|---|---|---|---|---|
| Player, all moves | 24.2% | 18.3% | 15.0% | 16.0% | 12.9% | 13.7% |
| Opponents, all moves | 27.9% | 14.9% | 15.3% | 16.5% | 11.2% | 14.1% |
| Player, moves 11–40 | 21.3% | 15.1% | 14.7% | 21.2% | 17.1% | 10.7% |
| Opponents, moves 11–40 | 22.7% | 14.2% | 14.9% | 22.0% | 14.6% | 11.6% |

The h-pawn figure is probably opponents attacking the player's fianchetto, not a trait of the player.

### 4.2 Results by situation

Overall baseline is 50.7%. With 2,000–3,000 games a figure is accurate to about ±1.8 points; with 500 games, about ±4.

| Situation | Games | Score |
|---|---|---|
| Player's bishop(s) against their knight(s), material level | 2,654 | 51.5% |
| Player's knight(s) against their bishop(s), material level | 3,104 | 48.6% |
| Player has the bishop pair, opponent does not | 2,243 | 52.0% |
| Opponent has the bishop pair, player does not | 2,698 | 49.2% |
| Queens off by move 20 | 2,780 | 53.7% |
| Queens off between moves 21 and 40 | 3,272 | 51.3% |
| Queens stay on, game of 30+ moves | 2,605 | 47.3% |
| Same-side castling | 7,719 | 50.2% |
| Opposite-side castling | 2,341 | 47.9% |
| Rook endgame reached | 1,527 | 51.4% |
| Minor-piece endgame reached | 923 | 52.7% |
| Pawn endgame reached | 530 | 49.7% |
| Opposite-coloured bishop ending | 503 | 55.2% |

| Game length | Games | Score |
|---|---|---|
| 20 moves or fewer | 2,050 | 55.6% |
| 21–30 moves | 3,068 | 48.8% |
| 31–40 moves | 2,802 | 48.6% |
| 41–60 moves | 3,935 | 49.9% |
| 61+ moves | 1,175 | 54.6% |

### 4.3 Material

| Measure | Value |
|---|---|
| Ahead / behind in material at move 10 | 25% / 12% of games |
| Ahead / behind at move 20 | 42% / 31% |
| Ahead / behind at move 30 | 46% / 39% |
| First to win 3+ points | Player in 55.2% of games where someone does |
| Player's score after going +3 first | 75.4% (n=4,321) |
| Opponents' score after going +3 first against the player | 79.0% (n=3,511) |

### 4.4 Classification by phase

- **Opening: narrow, fast and safe.** One system per colour, about 14 seconds for the first 10 moves, kingside castling by move 7. It produces an early material edge and a 55.6% score in short games.
- **Middlegame: active and trade-happy, but the weak phase.** Busy queen, more captures, wins material first. Results dip in games ending between moves 21 and 40, with queens on, and with opposite-side castling. 28.1% of losses end in checkmate against 19.9% of wins.
- **Endgame: the best phase.** Queenless games, long games and opposite-coloured bishop endings are all above baseline. Pawn endings are the exception.

## 5. Time (`outputs/timep.txt`)

3+0 games only (13,019).

### 5.1 How games end

| | Resignation | Checkmate | On time | Abandoned |
|---|---|---|---|---|
| Player's wins | 50.0% | 19.9% | 26.3% | 3.8% |
| Player's losses | 48.5% | 28.1% | 23.1% | 0.3% |

- Lost on time: 1,412 games (10.8% of all). In 15.0% of those the player was 3+ points ahead (about 212 games), in 41.4% roughly level, in 43.6% 3+ behind.
- Won on time: 1,651 games (12.7% of all). In 13.4% of those the player was 3+ points behind.

### 5.2 Clock through the game

| At move | Player (median) | Opponent (median) | Player 15s+ behind | Player 15s+ ahead |
|---|---|---|---|---|
| 10 | 166s | 165s | 4% | 8% |
| 20 | 121s | 124s | 26% | 20% |
| 30 | 77s | 81s | 34% | 25% |
| 40 | 46s | 49s | 35% | 24% |

Median time used in games reaching move 30: moves 1–10, 14s (opponents 15s); moves 11–30, 88s (82s); after move 30, 40s (38s).

### 5.3 Clock lead and results

| Clock difference at move 20 (player minus opponent) | Games | Score | Lost on time |
|---|---|---|---|
| 30s+ behind | 863 | 33.2% | 26% |
| 15–30s behind | 2,009 | 38.6% | 19% |
| 5–15s behind | 2,112 | 45.1% | 14% |
| Within 5s | 2,243 | 50.5% | 11% |
| 5–15s ahead | 1,604 | 54.6% | 10% |
| 15–30s ahead | 1,403 | 62.5% | 6% |
| 30s+ ahead | 856 | 71.6% | 2% |

At move 30 the same pattern is steeper: 29.4% when 30s+ behind, 78.2% when 30s+ ahead.

### 5.4 Long thinks

The player averages 1.74 thinks of 10+ seconds per game. The longest think of a game typically comes at move 19.

| Thinks of 10s+ (games of 20+ moves) | Games | Score | Lost on time |
|---|---|---|---|
| 0 | 2,062 | 61.6% | 3% |
| 1 | 2,919 | 56.6% | 6% |
| 2–3 | 4,346 | 45.9% | 14% |
| 4 or more | 1,763 | 33.7% | 32% |

| Longest think in the game | Games | Score |
|---|---|---|
| Under 8s | 648 | 67.1% |
| 8–15s | 6,384 | 53.4% |
| 15–25s | 3,618 | 42.5% |
| 25–40s | 417 | 30.3% |

Hard positions cause both long thinks and losses, so this overstates the cost of thinking.

### 5.5 Converting a +3 material lead

Of the leads the player fails to convert, the ways they lose are: on time 9.7% of all such games, checkmated 7.4%, resigned 4.4%.

| Player's clock when the lead was won | Games | Score | Lost on time |
|---|---|---|---|
| Under 20s | 266 | 55.8% | 34% |
| 20–40s | 280 | 74.5% | 14% |
| 40–70s | 568 | 76.4% | 12% |
| 70–110s | 1,161 | 79.1% | 7% |
| 110s+ | 2,040 | 75.6% | 7% |

| Clock difference when the lead was won | Games | Score |
|---|---|---|
| 20s+ behind | 589 | 62.0% |
| 0–20s behind | 1,353 | 69.3% |
| 0–20s ahead | 1,474 | 77.6% |
| 20s+ ahead | 899 | 89.5% |

When the opponent goes +3 first, the player still scores 21.0%, and 55% of those saves that are wins come on time.

### 5.6 Trend by year

| Year | Games | Lost on time | Thinks of 10s+ per game | Median clock at move 20 |
|---|---|---|---|---|
| 2021 | 3,747 | 12.5% | 2.18 | 110s |
| 2022 | 756 | 10.4% | 1.64 | 122s |
| 2023 | 2,377 | 8.7% | 1.42 | 124s |
| 2024 | 2,121 | 9.3% | 1.58 | 125s |
| 2025 | 1,644 | 11.8% | 1.68 | 124s |
| 2026 | 2,360 | 11.2% | 1.59 | 127s |

The owner has since decided the clone should play 2.Nc3; see [FEEDBACK.md](FEEDBACK.md) Round 5 and [PLAN.md](PLAN.md) section 4C.

## 6. Where to improve

1. **Trade queens when ahead.** Queenless results are about 6 points better than queens-on results, and conversion trails what opponents manage.
2. **Limit long thinks to one per game.** Around move 19, pick a plan in under 10 seconds unless it is the critical moment.
3. **With under 40 seconds and a material lead, play safe and fast.** This is where most of the ~212 winning-position time losses come from.
4. **King safety with queens on.** The checkmate imbalance, opposite-castling results and queens-on results all point the same way.
5. **Keep the bishops.** Results are 3 points better with bishops against knights than the reverse, but the player gives up bishops for knights more than opponents do.
6. **Watch the 2.d4 experiment.** 44.2% in 241 games is below the 2.Nc3 results; it may be a learning curve.

## 7. Types of chess player

There is no official classification. These are the informal axes people use; a player has a position on each.

| Axis | One end | Other end |
|---|---|---|
| Opening approach | **System player**: plays the same setup against almost anything (London, King's Indian Attack, the Modern with ...g6). Learns plans and typical positions, not move-by-move theory. | **Theoretician**: picks the critical line against each defence and memorises concrete variations. A third kind, the improviser, deliberately leaves known positions early. |
| Position type | **Tactical / attacking**: seeks open positions, initiative and threats against the king; accepts structural or material cost. | **Positional / strategic**: seeks small lasting advantages (structure, better pieces, space) and improves slowly. |
| Risk | **Gambler / swindler**: sacrifices, complicates, plays for tricks when worse. | **Solid**: avoids weaknesses, trades when in doubt, waits for the opponent's mistake. |
| Favourite phase | **Attacker**: wants the game decided in the middlegame. | **Grinder**: happy to simplify and outplay the opponent in the endgame. |
| Clock (fast chess) | **Speedster / flagger**: moves quickly, wins on time. | **Thinker**: finds better moves but drifts into time trouble. |

One published scheme, from Lars Bo Hansen's *Foundations of Chess Strategy*, sorts players into four types: activists (initiative and attack), theorists (logic and systems), reflectors (intuition and piece harmony) and pragmatics (concrete calculation). It was written about strong players and is loose at club level.

**Where this player sits**

| Axis | Position | Evidence |
|---|---|---|
| Opening approach | Strongly a system player | 1...g6 against everything (96%); one White setup for 12,000 games |
| Position type | Leans positional | Early kingside castling, few flank pawn pushes, more retreats |
| Risk | Solid, material-oriented | Wins material first in 55% of games; trades more than opponents |
| Favourite phase | Grinder | 53.7% without queens, 54.6% past move 60, 47.3% with queens on |
| Clock | Neutral overall, with a time-trouble weak spot | Wins 12.7% on time and loses 10.8%; 4+ long thinks gives 33.7% |

## 8. Using the style numbers to test the clone

Have the clone play a few thousand games against generic Maia at the same rating, run `scripts/style.py` on the result, and compare with section 4.1. For each high-signal behaviour trait:

closeness = (clone − generic Maia) ÷ (player − generic Maia)

0 means the clone behaves like generic Maia; 1 means it behaves like the player. The baseline is generic Maia's own value from generic-versus-generic games, not the opponents' value; the full specification, including which traits are gated and the rollout design, is in [FEEDBACK.md](FEEDBACK.md) Round 4 Part B. Related files: [STATUS.md](STATUS.md) for what is done and what is left. Given section 3.2, the current model should score near 1 on castling (decided in the opening) and near 0 on middlegame traits such as the bishop-takes-knight rate, queen activity in moves 11–40, and capture and retreat rates.

## 9. Reproducing

| Script | What it does | Output |
|---|---|---|
| `scripts/score_models.py` | Scores generic and personal Maia-3 on every test move at five rating offsets | `outputs/score_models.txt` |
| `scripts/book.py` | Self-consistency on repeated positions; opening-book test; repertoire | `outputs/book.txt` |
| `scripts/combine.py` | Per-slice tables, hybrid book test, calibration, confidence interval | `outputs/combine.txt` |
| `scripts/drift.py` | Opening positions where the newest 750 games differ from history | `outputs/drift.txt` |
| `scripts/style.py`, `scripts/style_agg.py` | Style features for player and opponents; aggregation | `outputs/style_agg.txt` |
| `scripts/timep.py` | Clock, time-loss, long-think and conversion statistics | `outputs/timep.txt` |

Notes for rerunning:

- Set `CHESS_PLAYER` to the Chess.com username before running `style.py` or `timep.py`. The scripts read `data/` and `artifacts/` from the repo they sit in; set `CHESS_REPO` to point elsewhere.
- They need Python with `torch`, `numpy`, `python-chess` and `maia3`. `combine.py` needs the intermediate files that `score_models.py` and `book.py` write.
- `book.py` builds its history from `train.jsonl` plus `val.jsonl` and tests on `test.jsonl`.
- Definitions: material is P1 N3 B3 R5 Q9; an imbalance or endgame type counts only if held for 6+ consecutive plies, and a ±3 material state for 4+ plies; "material level" means within 1 point. The "sacrifice" counter in `style.py` is too crude and is not used in this report.

## 10. Not done

- No engine evaluation of move quality (blunder rates, accuracy by phase).
- No learning curve or comparison of deeper fine-tuning methods; these need a GPU and were handed to the training agent.
- No clone-versus-generic games yet, so section 8 is a plan, not a result.
- The clone's think-time model was not evaluated here.
