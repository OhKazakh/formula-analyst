# The AI race strategist

Each lap it decides for one driver: stay out, or pit for soft, medium or hard. It learned by racing in
the project's own simulator (`src/race_sim.py`), where every other car keeps the simulator's rules.

**What the result means.** The gains below are inside the simulator. They are not proof that it would
beat a team in a real race. The simulator itself had already been locked and scored on 2025-2026 (see
[the backtest](race-simulator.md)), so those seasons were new to the strategist but not to the
simulator it was scored in.

## Result

The dry races of 2025-2026, scored once on 1 January 2027 after everything was locked: 40 races, 819
drivers, 2,000 simulated races each, with the same seeds for every strategy.

| AI against | Places gained | 95% range | Finished better | Finished worse |
|---|---|---|---|---|
| The simulator's own pit rules | +0.55 | 0.47 to 0.63 | 34% | 19% |
| The best one-stop or two-stop plan | +0.34 | 0.28 to 0.40 | 24% | 14% |
| The team's real stops | +2.29 | 1.99 to 2.59 | 58% | 6% |

The rest finished level. Drivers are averaged within a race, then races; the range is over races. The
average gain was above zero in all 40 races against all three. For single drivers it was not: 12% lost
places on average against the simulator's rules, and 2% against the best plan.

| Places gained | 2025 | 2026 |
|---|---|---|
| Simulator's rules | +0.64 (0.52 to 0.77) | +0.46 (0.36 to 0.55) |
| Best plan | +0.45 (0.38 to 0.53) | +0.22 (0.17 to 0.28) |
| Team's stops | +2.36 (2.03 to 2.70) | +2.22 (1.72 to 2.72) |

**Don't read the +2.29 as beating the teams.** The teams stopped for the safety cars that really came.
Their stops are then copied, on the same laps, into simulated races where the safety cars fall
elsewhere, while the AI reacts to what happens. The best plan is the fairer rival, and there the gain is
a third of a place. The team is compared only for the 718 drivers who got close to the finish.

## Where it disagreed most with the teams

The AI also made its calls on the real races, from the timing after each lap. In these three it was most
often on another compound, or on tyres more than 5 laps older or newer. This shows different choices,
not who was right.

- **Mexico City 2026 (90% of laps).** The AI took hards on lap 8, under a virtual safety car, and hards
  again around lap 40. The teams used softs and mediums, most changing on laps 44-45 under a safety car.
- **Italy 2026 (82%).** The race was stopped on lap 3 and the teams changed tyres then. The AI kept its
  set, and mostly made one stop on laps 22-29.
- **United States 2025 (81%).** The AI stopped on lap 8, under a virtual safety car, and again on laps
  30-35. Most teams stopped once, around lap 30, for softs.

Over all 40 races softs were 6% of the sets it asked for, against 26% for the teams. Why was not
checked; it may come from how the simulator models tyres.

## How it works

For each lap, compound and tyre age it has a table of the quickest way to the finish, worked out from
the simulator's tyre wear and pit loss. Seven weights adjust it for things like the price of a stop
under a safety car, traffic and places lost. The weights were tuned on 86 dry races of 2019-2023 and
chosen on 20 of 2024. There is no neural network, as the simple method already passed.

It sees gaps, tyres, their age, stops made and flags up to the current lap. Tests fail if later laps,
the length of a safety car or hidden tyre life reach it. The simulator makes it use two dry compounds
and limits its sets of tyres.

## Limits

- It plans with the simulator's own formulas, so it knows the tyre wear and pit loss of the world it
  races in better than a team knows the real one.
- Rivals follow simple rules and don't answer its stops. Only dry races count.
- In the calls on real races, the car stays where the team's stops put it, and the AI hears of a flag up
  to a lap late. A stop there does not change the race.
- Miami 2025 is left out: its tyre data is missing for the first half of the race.
- 19 drivers have stops on two laps in a row or a stop without a pit entry in the data, mostly tyres
  changed while a race was stopped. The simulator charges full price for those. Without these drivers the
  gain over the team is +2.25.
- The Mexico 2026 stoppage after lap 45 is marked as a safety car in the timing data, so the AI never
  saw it as a red flag.

## Run it

    PYTHONPATH=. .venv/bin/python scripts/demo_strategist.py   # writes cache/strategist/demo.html

Open that file in a browser, then pick a race and driver to see the AI's stops next to the team's. It
holds data from the private repository, so it is not in git. The whole story, with the rules written
before the score, is in [the log](race-strategist-log.md).
