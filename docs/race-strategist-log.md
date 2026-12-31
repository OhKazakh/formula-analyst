# Race strategist: work log

Local branch `race-strategist`, from tag `before-race-strategist`. Never pushed. One stage a day,
and each waits for a yes.

## Day 1: one race. Passed (31 December 2026)

Race: Abu Dhabi 2023 (round 22), Gasly. Both were picked before anything was scored.

**Method.** The simplest one: a table of the expected time to the flag for every lap, tyre and tyre
age, plus seven weights tuned by racing in the simulator. No neural network. `src/strategist.py`.

**Final score**, 200,000 new races (seeds 2,000,000 to 2,000,199, never used before):

| | Average place | AI gains | 95% range | AI better / worse |
|---|---|---|---|---|
| AI | 10.63 | | | |
| Simulator's rules | 10.74 | +0.12 | 0.11 to 0.13 | 34% / 30% |
| Best fixed plan (hards on laps 12 and 35) | 11.36 | +0.74 | 0.73 to 0.75 | 35% / 14% |
| Team's real stops (hards on laps 17 and 32) | 11.81 | +1.18 | 1.17 to 1.19 | 49% / 10% |

**Laps it chose.** Medium, hard, hard in 86% of races; first stop usually lap 10 to 18; hards run 17
to 29 laps. It moves its stops to safety cars.

**Where the gain comes from** (40,000 other races, against the rules): +0.35 with a safety car (48%
of races), about 0 with only a virtual one, -0.15 in calm races, -0.13 with a red flag. The rules
are strong in calm races because they stop exactly when a tyre's hidden life ends, which the AI
never sees.

### Attempts

1. `first`: won by 4.3 places through a flaw. A worn tyre never cost anything and softs were too
   good, so it ran 46 laps on one set of softs.
2. Simulator fix 1 of at most 2: tyres past their life lose 0.3 s more each lap, and the gap
   between compounds is 0.1% of a lap. Fitted to what teams ran in 75 dry races before this one
   (`scripts/fit_cliff.py`), not to the AI's score. Only `STRATEGY` uses it; `TUNED` and the live
   app do not. Score `fix1`: +0.107 against the rules.
3. The AI itself had a bug: under red flags it swapped tyres until it had no sets left. It now keeps
   tyres under 5 laps old and counts its sets. Score `final`, above.

The seeds of `fix1` were lucky: three other sets gave +0.06 to +0.08. That is why the final score
uses more, new seeds.

**How much rests on the fitted tyre wear.** Same AI, not retuned, against the rules: 0.2 s gives
+0.23, 0.4 s gives +0.07 (0.05 to 0.10). Before the red-flag bug was fixed, 0.4 s was not clearly
above zero. Against the fixed plan it is always +0.6 or more.

### Checks

- Default `simulate()`: the same results as the tagged commit in all 148 saved races (740 outputs).
- Whole suite: 534 pass, 1 fails: `test_sync.py::test_predictions_are_retrained_when_only_the_
  results_change[2-True]`. It fails on the tagged commit too: the local data copy has no saved
  win chances.
- Leak tests fail as they should when the length of a safety car or the hidden life of the tyres is
  shown to the AI. They would not catch code that reads the random generator ahead by itself.

### Not checked

Any other race or driver. The AI plans with the simulator's own formulas, so all gains are inside
the simulator only.

## Day 2: training on many races. Done (1 January 2027)

One set of seven weights, tuned on the 86 fully dry races of 2019-2023 with two random drivers a
race, and chosen on the 20 of 2024. Day 1 expected 93 and 22, but some of those turned wet partway
through. Every driver starts on the tyre they really started on.

Training stopped by itself after 16 rounds (36 minutes): 2024 had not improved for 5 rounds. Round
10 was kept. The weights are `TRAINED` in `src/strategist.py`.

**On 2024**, every driver, 500 new races each (seeds from 6,000,000), against the simulator's rules:

| | Places gained | 95% range over races |
|---|---|---|
| Trained on many races | +0.54 | 0.43 to 0.65 |
| Day 1's weights (one race) | +0.46 | 0.33 to 0.59 |
| Untuned | +0.35 | 0.22 to 0.49 |

Better in 34% of races, worse in 19%. It gained in all 20 (Miami +0.09 to Las Vegas +1.03). Most
comes from races with a safety car (+0.77) and little from calm ones (+0.16). Drivers at the back
gain more (+0.96 for grid 16-20) than those in front (+0.12 for grid 1-5).
The seeds are new, but these are the races the weights were chosen on, so expect a little less on
2025-2026.

**Laps it chose.** One or two stops in 95% of races, mostly medium-hard and medium-hard-hard. Half
its stints are shorter than that tyre's usual life at the track and half are longer; 99% stay under
1.7 times it. No sign of a new simulator flaw, so no second fix was used.

**Mistake caught:** the first version took starting tyres from a saved lap-1 table that only covers
the leader, which left about one driver a race. They now come from the race data, and loading stops
if a race has fewer than 10 drivers. No training used the wrong list.

**Checks.** A training run killed halfway and started again ended exactly like one left alone.
Default simulator: still identical on 148 races. Suite: 536 pass, with the same 1 failure as before.

**Not checked:** the fixed plans and the teams' real stops on 2024; both are in day 3's score.
2025-2026 has not been opened.

## How to run

    PYTHONPATH=. .venv/bin/python scripts/prove_strategist.py <name>   # about 2 minutes, 18 processes
    PYTHONPATH=. .venv/bin/python scripts/fit_cliff.py
    PYTHONPATH=. .venv/bin/python scripts/train_strategist.py          # resumes from day2.json

Results go to `cache/strategist/day1-<name>.json`. `data/`, `cache/` and `.venv/` are not in git. The
races come from `prepare(2024)` in `scripts/backtest_sim.py`; 2025-2026 is left out on purpose.

## Next: day 3, after a yes

Lock `TRAINED` and `STRATEGY`, prepare 2025-2026, score it once against the rules, the best plan and
the team, then build the demo page and `docs/race-strategist.md`. Use seeds from 7,000,000.
