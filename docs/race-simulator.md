# Race simulator backtest

A lap-by-lap Monte Carlo simulator, tuned on 2018-2024 and scored once on the 47 races of 2025-2026. Every race's overview in the app draws its win chances, with the settings from the second search below.

## Result

| 2025-2026 | Target | Simulator | Compared with | Current model |
|---|---|---|---|---|
| A. Confident calls before the start | 75% | **5/7, 71%** (36-92%). Missed | pole 5/7 | 5/7 |
| B. Live, from 75% of race distance | 75% | **37/47, 79%** (65-88%). Reached | leader 34/47, 72% (58-83%) | 27/47, 57% (before the start) |
| All races before the start | none | **26/47, 55%** (41-69%) | pole 31/47, 66% (52-78%) | 27/47, 57% (43-71%) |

Brackets are 95% Wilson ranges.

- **A missed.** It called 7 of 47 races (15%), all in 2025, and matched pole on them. In 2026 its highest chance was 60.5%, just under the 61% threshold, so it called none.
- **B reached 75%, but the evidence is thin.** The range goes down to 65%. It beat the leader in 6 races and lost to it in 3, which can easily be luck.
- **Pole was better before the start.** Where only one of the two was right, pole won 7-2. All of that gap came in 2025 (11/24 against 16/24); in 2026 both got 15/23.
- 55% on all races is far below the 75% that would have suggested a leak.

## Method

**Simulation** (`src/race_sim.py`). Every car is moved lap by lap through a few thousand versions of the race.

- **Pace** comes from qualifying, practice long runs and recent form, weighted by a regression on earlier races.
- **Tyre wear** is the app's tyre model, refitted on earlier races only.
- **Pit stops, safety cars, retirements and first-lap changes** happen at rates measured from earlier races, leaning on the same circuit where there is enough history.
- **Traffic and overtaking.** A car that catches another needs a pace advantage to pass, more at some circuits than others. Otherwise it follows.
- **Live**, the state after each lap replaces the grid, and pace moves towards what each car has shown so far.

**No later data.** `tests/test_race_sim.py` corrupts everything after lap 20 of a race, plus its result, and checks that the inputs and predictions up to then don't change. Letting later laps through on purpose makes the tests fail.

**Tuning** (`scripts/backtest_sim.py`). 485 random and refined settings were tried on 148 races, each predicted from the races before it. The score was the log loss of the winner's chance at the start and at six points in the race. The search ran from 02:08 to its time limit at 05:15. The final settings average the ten best tries.

**Locking.** For the 2018-2024 report, each season used settings picked on the seasons before it. The rule was the lowest threshold with at least 20 calls and 78% right, and the earliest point from which every later one was also 78% right. That gave **61%** and **75% of race distance**, saved before any 2025-2026 race was scored.

**One restart.** The first scoring run crashed before showing or saving a result: a missing finishing position (Stroll, 2025 Spanish Grand Prix) broke the refit of the current model. I dropped that row from the comparison model's training data and ran it again. The simulator and the locked choices were unchanged.

The current model is refitted on earlier races for each prediction, because the version in the app has seen later ones. It has no live mode.

## 2018-2024

| | Simulator | Compared with | Current model |
|---|---|---|---|
| A. 61% or more | 19/24, 79% (60-91%) | pole 19/24 | 20/24 |
| B. From 75% distance | 120/148, 81% (74-87%) | leader 120/148 | |
| All races before the start | 81/148, 55% (47-63%) | pole 74/148, 50% | 73/138, 53% |

On the 138 races the current model covers, the simulator got 76.

## Live accuracy by distance

| Distance | 2018-24 simulator | 2018-24 leader | 2025-26 simulator | 2025-26 leader |
|---|---|---|---|---|
| 10% | 58% | 60% | 51% | 57% |
| 25% | 66% | 62% | 60% | 60% |
| 35% | 69% | 64% | 68% | 62% |
| 45% | 72% | 66% | 77% | 60% |
| 50% | 72% | 72% | 79% | 64% |
| 60% | 77% | 77% | 81% | 70% |
| 75% | 81% | 81% | 79% | 72% |
| 85% | 84% | 89% | 85% | 92% |
| 95% | 92% | 93% | 94% | 96% |

In 2025-2026 it was at 75% or more from 45% distance on. That was seen after scoring, so it doesn't count as the live point: on 2018-2024 the same point got 72%.

## Do 30% chances happen 30% of the time?

Yes, close to it. Each driver in each race counts once before the start, and once at each of 19 points live.

| 2025-2026, chance given | Before: average | Before: happened | Live: average | Live: happened |
|---|---|---|---|---|
| 10-20% | 15% | 13% (of 52) | 15% | 12% |
| 20-40% | 27% | 30% (of 40) | 28% | 30% |
| 40-60% | 49% | 55% (of 33) | 52% | 55% |
| 60-80% | 65% | 67% (of 9) | 70% | 77% |
| 80-100% | none | | 90% | 94% |

## What each part adds

Each part was removed in turn on 2018-2024. The numbers are the rise in log loss without it, with 95% ranges; above zero means the part helps.

| Part | Before the start | Live |
|---|---|---|
| Practice and form | +0.319 ±0.212 | +0.137 ±0.090 |
| Traffic and overtaking | +0.163 ±0.096 | +0.051 ±0.059 |
| Pit stops | +0.130 ±0.107 | +0.356 ±0.115 |
| Tyre wear | -0.011 ±0.022 | +0.021 ±0.020 |
| Safety cars | +0.021 ±0.032 | +0.001 ±0.020 |
| Retirements | +0.024 ±0.050 | +0.002 ±0.023 |
| First-lap changes | +0.004 ±0.016 | 0.000 |
| Live pace | none | +0.031 ±0.063 |

The settings were tuned with every part in place, on these same races, so this favours the parts a little.

## Three findings

1. **Simulating the race didn't pick more winners before the start.** It got 55% in both periods, while pole went from 50% to 66%. What it adds is a usable chance for each driver, not a better single pick.
2. **Its best stretch is the middle of the race.** Between 30% and 50% distance it beat the leader by 5 points on average in 2018-2024 and by 11 in 2025-2026. Knowing who still has to stop is what helps: pit stops are the most valuable part live. In the last fifth of the race, the leader is as good or better.
3. **Williams lost more in qualifying than in the race in 2026.** Its cars were 1.08% slower than the median car in qualifying and 0.61% slower in clean race laps. Most slow cars close up in races. Allowing for that, Williams was still about 0.15% a lap better on Sunday than its qualifying suggested (±0.13%, over 23 races), or 0.13 s on a 90 s lap. It rarely became places: its average pace rank was 15.6 in qualifying and 15.5 in the race. Pit lane time wasn't the problem, with a median 0.04 s quicker than the field's. This was looked up after scoring, one team out of eleven, so treat it as a lead to check.

## Second search, 27 December 2026

A second night took the search from 485 to 754 tries, with wider limits for four settings that had been sitting near the edge. Old and new settings were compared on the 128 races of 2019-2024, each season with settings picked on earlier seasons.

| 2019-2024 | First search | Second search | Change |
|---|---|---|---|
| Log loss before the start | 1.293 | 1.282 | -0.011 ±0.011 |
| Log loss live | 0.804 | 0.801 | -0.003 ±0.006 |
| Winners picked before the start | 54.7% | 54.7% | none |
| Winners picked live | 72.5% | 72.7% | +0.2 points |

The gain is too small to matter, and slightly generous because the search chose its tries on these same seasons. 2025-2026 was not scored again: it has already been used once. Everything else on this page is from the first search.

With these settings, played 2,000 times a lap for the app, the simulator picks 27 of the 47 winners of 2025-2026 before the start, against 31 for pole, and 37 from 75% of race distance. Those races had already been used to score the first search, so this isn't an untouched test. The first one will be 2027.

Drawing the chances showed two flaws in what the simulator was told. As the leader finishes lap 1 no other car has been timed, so everyone else counted as retired; the app starts its live chances at lap 2. And a car on its out lap still counted as being on its old tyres with a stop to make, which is fixed. The fix changed the live log loss over all 195 races from 0.796 to 0.795, leaving lap 1 out. The tables on this page are from before it.

## Failures and limits

- Target A was missed, and seven calls are too few to say what the true rate is.
- The first version rated chasing cars too highly late in the race. A cost for running in dirty air reduced that, but the simulator still trails the leader from about 80% distance.
- The search stopped on time, not because it had run out of improvements: its best try was the 482nd of 485. Several settings sit close to the edge of their allowed range.
- Settings for each tuning season were picked on earlier seasons, but the search chose what to try next using all of 2018-2024. That makes the 2018-2024 results slightly generous. It doesn't affect 2025-2026.
- The tyre model's design was chosen earlier in the project with 2025-2026 races in the data. Its fits here use earlier races only.
- Time penalties aren't simulated. Races cut short are measured against their scheduled distance. The 2021 Belgian Grand Prix, which had no racing laps, is left out of the measured rates. The 2018 Italian Grand Prix has no race data.
- New rules in 2026 make form from 2025 a weaker guide.

## Running it

```bash
PYTHONPATH=. python scripts/backtest_sim.py prepare
PYTHONPATH=. python scripts/backtest_sim.py search --until 05:15 --runs 800
PYTHONPATH=. python scripts/backtest_sim.py ablate --runs 1500
PYTHONPATH=. python scripts/backtest_sim.py lock --runs 2000
PYTHONPATH=. python scripts/backtest_sim.py score --runs 2000
```

Results go to `cache/sim`, which git ignores. `score` refuses to run without a lock, or a second time.
