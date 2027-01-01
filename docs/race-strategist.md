# The AI race strategist

Each lap it decides for one driver: stay out, or pit for soft, medium or hard. It learned by racing in
the project's own simulator (`src/race_sim.py`), where every other car keeps the simulator's rules.

**What the result means.** The gains below are inside the simulator. They are not proof that it would
beat a team in a real race. The simulator itself had already been locked and scored on 2025-2026 (see
[the backtest](race-simulator.md)), so those seasons were new to the strategist but not to the
simulator it was scored in.

## Result

**There is a new AI since 1 January 2027.** The old one believed the tyre wear it was told, and lost places when
that was wrong. The new one starts from the same numbers and corrects them during the race. It was chosen on 2024
and scored once on the 16 dry races of 2018 (306 drivers, 2,000 simulated races each), which neither AI was trained on.

| New AI against the old one, 2018 | Places gained | 95% range | Finished better | Finished worse |
|---|---|---|---|---|
| All nine cases: true numbers and eight wrong ones | +0.16 | 0.13 to 0.18 | 12% | 7% |
| True numbers only | +0.07 | 0.05 to 0.10 | 10% | 7% |
| Told that tyres wear 30% less than they do | +0.49 | 0.37 to 0.61 | 21% | 6% |

The eight wrong cases: tyre wear 15% and 30% off, pit loss 2 s off, compound gaps 50% off, each both ways. The race
always keeps the true numbers.

| New AI against, 2018, true numbers | Places gained | 95% range | Finished worse |
|---|---|---|---|
| The simulator's own pit rules | +0.50 | 0.41 to 0.59 | 14% |
| The best one-stop or two-stop plan | +0.35 | 0.29 to 0.42 | 13% |
| The team's real stops (12 of the races) | +1.98 | 1.24 to 2.73 | 5% |

How often each AI finished behind, side by side, is only known for 2024, the season the new one was chosen on:

| Finished behind, 2024, over the nine cases | Old AI | New AI |
|---|---|---|
| The simulator's own pit rules | 21.6% | 17.3% |
| The best one-stop or two-stop plan | 19.2% | 16.4% |

With the true numbers the new AI is no better against the best plan there (15.4% behind, the old one 15.1%). Its gain
comes from the cases where the numbers are wrong.

**Don't read the +1.98 as beating the teams.** The teams stopped for the safety cars that really came. Their stops are
then copied, on the same laps, into simulated races where the safety cars fall elsewhere, while the AI reacts to what
happens. The best plan is the fairer rival.

### The old AI on 2025-2026

Scored once, before the new AI existed: 40 races, 819 drivers. The new AI was never scored on these seasons, and bugs
fixed since then (see [the v2 log](strategist-v2-log.md)) would move these numbers a little.

| Old AI against | Places gained | 95% range | Finished better | Finished worse |
|---|---|---|---|---|
| The simulator's own pit rules | +0.55 | 0.47 to 0.63 | 34% | 19% |
| The best one-stop or two-stop plan | +0.34 | 0.28 to 0.40 | 24% | 14% |
| The team's real stops | +2.25 | 1.93 to 2.56 | | |

The team's row was +2.29 when first published. It leaves out 26 of 718 team plans that the simulator can't run and had
quietly changed.

## Where the old AI disagreed most with the teams

The AI also made its calls on the real races, from the timing after each lap. In these three it was most
often on another compound, or on tyres more than 5 laps older or newer. This shows different choices,
not who was right.

- **Mexico City 2026 (90% of laps).** The AI took hards on lap 8, under a virtual safety car, and hards
  again around lap 40. The teams used softs and mediums, most changing on laps 44-45 under a safety car.
- **Italy 2026 (82%).** The race was stopped on lap 3 and the teams changed tyres then. The AI kept its
  set, and mostly made one stop on laps 22-29.
- **United States 2025 (81%).** The AI stopped on lap 8, under a virtual safety car, and again on laps
  30-35. Most teams stopped once, around lap 30, for softs.

Over all 40 races softs were 6% of the sets it asked for, against 26% for the teams. That is not a bug. In the
simulator softs are only 0.09 s a lap quicker than mediums and last less long, so they rarely pay off. It is a close
call: with the gap between compounds at 0.2% instead of 0.1%, softs go from 13% to 45% of its sets on 2024. The teams
also used far more softs in 2025-2026 than in 2024 (10%, when the AI was at 13%), and it only knows earlier seasons.

## How it works

For each lap, compound and tyre age it has a table of the quickest way to the finish, worked out from
the simulator's tyre wear and pit loss. Seven weights adjust it for things like the price of a stop
under a safety car, traffic and places lost. The weights were tuned on 86 dry races of 2019-2023 and
chosen on 20 of 2024. There is no neural network, as the simple method already passed.

The new AI (`src/doubter.py`) has seven such tables, one for each guess at how fast tyres really wear. Every
green lap it checks the guesses against the age at which rivals change their tyres, and uses the best one. It
learned nothing new: the seven weights are the old ones, as training them again with wrong numbers gained nothing.
Two other ideas, looking a few laps ahead and a small learned model, did about as well on 2024.

It sees gaps, tyres, their age, stops made and flags up to the current lap. Tests fail if later laps,
the length of a safety car or hidden tyre life reach it. The simulator makes it use two dry compounds
and limits its sets of tyres.

## Limits

- **The new AI's gain leans on tidy rivals.** In the simulator they stop exactly when their tyres are finished, so
  their stops tell it more than in real life. With rivals stopping 20% early, late or at random (2019-2023), the gain
  with true numbers fell to between 0.00 and +0.06; with wear 30% wrong it stayed at +0.17 or more.
- It plans with the simulator's own formulas, so even with wrong numbers it knows its world better than a team
  knows the real one.
- On real races its guess at tyre wear can drift to half the told value where nobody needs to stop, as in Monaco.
- Wear and tyre life were always wrong together. One without the other wasn't tried.
- The seven weights never saw 2018, but the simulator's own settings were fitted on 2018-2024, the same for both AIs.
- The first try at the 2018 test stopped before any race was simulated, because that season's data has no tyres for
  lap 1. The loader was fixed and the test then run once; the log has the details.
- Rivals follow simple rules and don't answer its stops. Only dry races count.
- In the calls on real races, the car stays where the team's stops put it, and the AI hears of a flag up
  to a lap late. A stop there does not change the race. In 201 of its 1,869 stops on the page it reacts to a flag
  that was already over, at a low price no team could have had; the page says so at each of them.
- Miami 2025 is left out: its tyre data is missing for the first half of the race.
- The Mexico 2026 stoppage after lap 45 is marked as a safety car in the timing data, so the AI never
  saw it as a red flag.

## Run it

    PYTHONPATH=. .venv/bin/python scripts/export_strategist.py   # once, prepares the races
    .venv/bin/python -m streamlit run app.py                     # then open "AI strategist"

The page plays a race of 2024-2026 lap by lap with the AI's stops next to the team's, and lets you try your own stops
against it. After a change to the AI, `--stops` redoes only its stops. The whole story, with the rules written before
each score, is in [the first log](race-strategist-log.md) and [the v2 log](strategist-v2-log.md).
