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

## Day 3: the final score. Rules written before 2025-2026 was opened

The commit that adds this section is the lock. Nothing in `TRAINED`, `STRATEGY` or the scorer
changes after it, whatever the score is. The scorer refuses to run with uncommitted code or twice.

- **Races:** every 2025-2026 race in the data that was dry throughout, by the same test as in
  training. **Drivers:** all with a known starting tyre, which they start on.
- **Score:** 2,000 simulated races a driver (seeds from 7,000,000), the same seeds for all four.
  Drivers are averaged within a race, then races; the 95% range is over races.
- **Rules:** the simulator's own. **Best plan:** the best one-stop or two-stop plan, searched for each
  driver as on day 1 on other seeds (from 8,000,000). It starts from the plans the app offers after
  the race, so it knows a little more than a team would.
- **Team:** its real stops, on their real laps, in every simulated race. Only for cars that got within
  6% of the finish on dry tyres, as the others never showed their whole plan. This comparison is
  generous to the AI: the team reacted to the real safety cars, but the simulated ones fall on other
  laps, where the AI may react and the team's copied stops may not.
- **Worse:** the share of simulated races where the AI finished behind the same driver's rival plan.
- **Disagreement:** the AI also makes its calls on the real race, from the timing after each lap. It is
  the share of laps on another compound than the team's, or on tyres more than 5 laps older or newer.
  Races are ranked by the average over drivers. The AI's car stays where the team's stops put it, and it
  hears of a flag up to a lap late, so this shows its choices and not a result.

`cache/sim/lock.json`, which `prepare` asks for before it opens 2025-2026, was copied from the main
checkout. The simulator was locked and scored on these seasons on 26 December, before this project.

**One change after the lock, before any score:** the first run stopped while loading, because the tyre
feed of Miami 2025 was down for the first half of the race: 4 starting tyres known out of 20. That race
is left out, by the limit of 10 that training already used. All other races have at least 17. Nothing
had been scored, and nothing else changed.

**Before the lock:** a trial on two 2024 races worked (its rows are not part of any result). Day 1's
script gives the same result file after its small refactor. Default simulator: identical on 148 races.
Suite: 540 pass, with the same 1 failure as before.

### Result (1 January 2027). Done

Scored once, at commit `67245d5`: 40 races, 819 drivers. Places gained: +0.55 (0.47 to 0.63) against the
rules, +0.34 (0.28 to 0.40) against the best plan, +2.29 (1.99 to 2.59) against the team's stops. Worse in
19%, 14% and 6% of races. Nothing was retuned. The table, the three races and the limits are in
[race-strategist.md](race-strategist.md).

**Looked at after the score, changing nothing:** 19 drivers have team stops on two laps in a row or
without a pit entry, mostly tyres changed while a race was stopped. Without them: +2.25.

**Demo page:** `scripts/demo_strategist.py`. All 819 race and driver choices draw correctly.

**Not checked:** other people have not reviewed the code or the numbers, and nothing was tested against
real race results, because a stop that never happened has none.

## How to run

    PYTHONPATH=. .venv/bin/python scripts/prove_strategist.py <name>   # about 2 minutes, 18 processes
    PYTHONPATH=. .venv/bin/python scripts/fit_cliff.py
    PYTHONPATH=. .venv/bin/python scripts/train_strategist.py          # resumes from day2.json
    PYTHONPATH=. .venv/bin/python scripts/score_strategist.py          # once; resumes from day3.jsonl
    PYTHONPATH=. .venv/bin/python scripts/demo_strategist.py           # the demo page

Results go to `cache/strategist/day1-<name>.json`. `data/`, `cache/` and `.venv/` are not in git. The
races come from `prepare` in `scripts/backtest_sim.py`; training only reads those up to 2024.
