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

## How to run

    PYTHONPATH=. .venv/bin/python scripts/prove_strategist.py <name>   # about 2 minutes, 18 processes
    PYTHONPATH=. .venv/bin/python scripts/fit_cliff.py

Results go to `cache/strategist/day1-<name>.json`. `data/`, `cache/` and `.venv/` are not in git. The
races come from `prepare(2024)` in `scripts/backtest_sim.py`; 2025-2026 is left out on purpose.

## Next: day 2, after a yes

Tune one set of weights on the 93 dry races of 2019-2023, choose on the 22 of 2024. Day 1 ran about
24,000 races a second, so a round of 48 tries takes about 6 minutes and 12 to 20 rounds 1.5 to 2
hours. Still to write: many races and drivers, a save every 30 minutes, resume, and early stopping.
Use seeds from 4,000,000 for new scores.
