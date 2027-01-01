# Strategist v2: progress log

Work on the local branch `strategist-v2`, started 1 January 2027, 04:20. Newest part last. To resume, read
the last "Next" line.

## Setup. Done

- Worktree from `origin/main` (91b47ae). `data/` and `cache/` copied from the older folder, which was only
  read. Own `.venv` made with `python -m venv`, as `uv` is not installed.
- Suite before any change: 542 pass, 1 fails (`test_sync.py::test_predictions_are_retrained_when_only_the_
  results_change[2-True]`, known: the local data has no saved win chances).
- Workers only get a file with the dry races of 2019-2024, so 2018 and 2025-2026 aren't in their folders.

## Decisions made without asking

- **Wrong numbers.** Only what the AI is told changes; the race keeps the truth. Tyre wear off by 15% or 30%
  also makes the tyres' believed life shorter or longer by as much. Pit loss is 2 s off, also under a safety
  car. Compound gaps are 50% off. Each is tried in both directions, so there are eight wrong cases.
- **Same rivals for every idea.** The simulator's rules, the best fixed plan (one search per driver, true
  numbers) and the current AI with the same wrong numbers, on the same seeds. `scripts/robust.py` does it.
- **Two sets of 2024 seeds.** One to try things on (from 10,000,000), one kept for the choice between ideas
  (from 11,000,000).
- **One heavy job at a time**, 12 processes, held by a lock file that also notes the minutes used.

## Review: bugs proved and fixed (part 1)

Two reviewers work separately. Everything below was first shown by a test that failed on the old code. The
simulator's default results are the same, byte for byte, on 25 real races with both sets of numbers, old code
against new. Each fix only acts when one car's stops are decided from outside.

1. The simulator's rules, as a rival, could run more sets than exist (one car ran six sets of hards; two
   exist). Now it has the same sets as the AI.
2. Our car's first tyres were counted one lap too young for the whole first stint.
3. A tyre change under a red flag still cost about 0.6 s. Now it is free.
4. The AI's table thought it could still stop at the end of the last lap, so it could wait until the rules
   forced a stop on it.
5. A decision could change the car's own tyre count. The AI never did this.
6. A history with no safety cars at all crashed the table. This would happen in early 2018.
7. In the calls on real races, a car in the pits under a safety car was charged the full pit loss.
8. Team plans the simulator can't run (a stop on lap 1, or more sets than exist) were quietly changed and
   still scored as "the team". Now they are left out. This touched 26 of 718 team plans of 2025-2026.

The reviewers found numbers 2, 4 and 8 each on their own. Neither found a leak: changing later laps, hidden
draws or the team's stops does not change what the AI chose earlier. Without the 26 changed team plans, the
published 2025-2026 result against the teams is +2.25 places (1.93 to 2.56) instead of +2.29 (1.99 to 2.59).
That only leaves rows out of the saved result; nothing was scored again.

Made ready for 2018, with tests on made-up data: its seven compound names, its season in the summary, and a
race with no measured pit loss.

Real, but left alone and written down as limits, as a fix would change the simulator's default results or
numbers already chosen with it:

- A car that has just passed a retiring or pitting car isn't checked against the next one ahead.
- Stops under a virtual safety car count in the measured normal pit loss. In 17 of 106 races the measured
  safety-car stop is no cheaper than a normal one.
- Other cars start on a random soft or medium, not on their real tyres. Same for every rival.
- "Best plan" means the best one the search found, not proof that none is better.
- A race that turns wet on its very last lap counts as dry.
- A driver needs a second lap to be scored. Same for every rival.
- Special rules (three sets in Monaco 2025, 25 laps a set in Qatar 2025) aren't in the simulator.

## Why the AI chose so few softs

It isn't a bug. In the simulator a set of softs is only 0.09 s a lap quicker than mediums, wears about the same,
and lasts a quarter of the race against a third (mediums) and 43% (hards). So softs only pay off in a short last
stint, and the choice sits on a knife's edge:

| What the AI is told, 2024 races | Softs among its sets |
|---|---|
| As it is | 13% (the teams: 10%) |
| Compound gap 0.2% instead of 0.1% | 45% |
| Compound gap 0.3% | 62% |
| Softs last 30% longer | 51% |
| Smaller cliff for worn tyres (0.1) | 36% |

So on 2024 the AI chose slightly more softs than the teams. The teams' own share rose to 20% in 2025 and 32% in
2026, and there they kept softs on for longer than earlier seasons said they last. The AI only believes the
seasons before. Teams also fit softs in the last 15% of the race (19 of their 54 softs in 2024, one of the AI's),
where the simulator sees no gain in finishing place. A wrong compound gap is therefore one of the errors the new
AI must cope with. (The 2025-2026 shares are counts from the saved result; nothing was tuned on them.)

## Part 2: the page's design (1 January, 04:50)

Two workers each proposed a design. Chosen: B, because the AI's tyres, the team's tyres, the flags and the slider share
one lap scale, and the controls are the app's own. From A: the "Why stop?" card and retired cars at the end of the order.
Left out: A's line chart of places, which repeats the running order. One worker builds it.

Safe choices made: a driver who retired can still play "Beat the AI", without the team's result; the page covers 2024-2026 only,
because the AI trained on 2019-2023; 2025-2026 races are shown but no total is ever computed for them.

## The current AI when its numbers are wrong (2024, 20 races, 387 drivers, 500 races each)

The race keeps the true numbers. Places gained per driver, with the 95% range over races, and how often it finished behind.

| What it is told | Places against the rules | Behind them | Places against the best fixed plan | Behind it |
|---|---|---|---|---|
| true | +0.703 (+0.555 to +0.850) | 18.9% | +0.451 (+0.378 to +0.524) | 15.2% |
| wear +15% | +0.630 (+0.463 to +0.798) | 20.0% | +0.379 (+0.289 to +0.468) | 17.5% |
| wear -15% | +0.498 (+0.332 to +0.663) | 22.7% | +0.246 (+0.160 to +0.332) | 20.8% |
| wear +30% | +0.400 (+0.227 to +0.573) | 23.4% | +0.148 (+0.021 to +0.275) | 23.7% |
| wear -30% | -0.137 (-0.421 to +0.148) | 32.4% | -0.388 (-0.665 to -0.112) | 33.4% |
| pit loss +2 s | +0.686 (+0.538 to +0.834) | 19.2% | +0.434 (+0.363 to +0.505) | 15.5% |
| pit loss -2 s | +0.698 (+0.548 to +0.847) | 19.0% | +0.446 (+0.371 to +0.521) | 15.6% |
| compounds +50% | +0.650 (+0.503 to +0.797) | 20.0% | +0.398 (+0.315 to +0.481) | 17.1% |
| compounds -50% | +0.713 (+0.567 to +0.860) | 18.5% | +0.462 (+0.385 to +0.539) | 14.5% |
| all the wrong ones | +0.517 (+0.370 to +0.665) | 21.9% | +0.266 (+0.185 to +0.346) | 19.8% |

So only tyre wear matters much. Told that tyres wear 30% less than they do, it stays out too long and loses to a fixed plan.
A pit loss that is 2 s off, or a wrong compound gap, hardly costs anything.

## Three ideas for a more reliable AI (1 January, 05:45)

Each worker had its own worktree, the same rig, seeds and rules, and was told that 2018 and 2025-2026 are off limits.
All tuning was on 2019-2023. Nine cases: the true numbers and the eight wrong ones above. Settled before looking: the
winner is the idea that finishes behind the rules and the best fixed plan least often over all nine, without losing
average places to the current AI. These are 2024 races on seeds no worker used, 500 races a driver:

| AI | Places against the rules, behind | Against the best fixed plan, behind | Against the current AI | Behind, mean of the two |
|---|---|---|---|---|
| Current AI | +0.545, 21.6% | +0.297, 19.2% | | 20.4% |
| A: looks a few laps ahead before each stop | +0.772, 17.6% | +0.525, 16.9% | +0.228 (+0.192 to +0.263) | 17.2% |
| B: small learned model that corrects the stop | +0.815, 18.1% | +0.568, 16.0% | +0.271 (+0.231 to +0.310) | 17.1% |
| C: doubts its tyre numbers, lap times and rivals' stops | +0.790, 17.3% | +0.542, 16.2% | +0.245 (+0.208 to +0.282) | 16.8% |
| **C, rivals' stops only (chosen)** | +0.789, 17.3% | +0.541, 16.4% | +0.244 (+0.207 to +0.281) | 16.9% |

The three are nearly level: differences between them are within chance. B gains the most places; C is behind least often.

**Chosen: C with rivals' stops only** (`src/doubter.py`). It is the current AI with its seven trained weights, plus one
thing: it works out during the race how fast tyres really wear, from the age at which rivals stop. I left out the
lap-time half because on real 2024 timing its wear estimate jumped between 0.5 and 2.1 within a few laps, as fuel,
traffic and track changes look like tyre wear. With stops only it was steadier, though it still drifts to about 0.5
where nobody needs to stop (Saudi Arabia, Monaco). This was an extra look at those 2024 seeds, and it costs 0.1 point.

Tried and dropped, all on 2019-2023:

- Retraining the seven weights with random errors, the simplest idea: nothing gained (0.183 places before and after
  with wear 30% wrong). Retraining them on top of C: nothing either.
- C averaging all its guesses instead of using the best one: worse with the right numbers (18.5% behind against 17.1%).
- C correcting the pit loss too: finds the error, gains nothing, as a wrong pit loss hardly hurts.
- C with lap times only: +0.36 places with wear 30% wrong against +0.61 with stops only.
- C with wear and tyre life as two unknowns: level, more code.
- B correcting tyre life from the told numbers alone: costs places when they are right. B's first round of learning,
  and other thresholds: slightly behind its second round.

**The main doubt.** In the simulator rivals stop exactly when their tyres are finished, so their stops say more than in
real life. With rivals stopping 20% early, 20% late or at random (2019-2023, C with lap times), the gain on the current
AI stays at +0.17 or more when wear is 30% wrong, but falls to between 0.00 and +0.06 when the numbers are right.
Wear and tyre life are also always wrong together here; one without the other wasn't tried.

## Rules of the final test, written before 2018 was opened (06:20)

- **Races:** every dry race of 2018 in the data. Italy 2018 has no data. A race whose measured numbers are missing is left
  out, by the code and before scoring. Fewer than 10 races: no verdict, the old AI stays.
- **Was 2018 used?** The seven weights were trained on 2019-2023 and both AIs chosen on 2024. No worker or I opened it.
  But the simulator's own settings were fitted on 2018-2024 in an earlier project, so the simulated races aren't fully
  new to 2018. That is the same for both AIs.
- **Who:** the current AI against `src/doubter.py`, nobody else. Every driver who started and did a second lap.
- **How:** the nine cases above. 2,000 races a driver, seeds from 12,000,000, never used before. Both AIs get the same
  simulated races and the same wrong numbers; the race keeps the true ones. Drivers are averaged in a race, then races.
  The 95% range is Student's t over races. Also reported: both against the rules and the best fixed plan (searched on
  seeds from 13,000,000), and the new AI against the team for drivers who finished, all with the true numbers.
- **Verdict:** the new AI is kept only if its gain on the old one has a 95% range above zero twice: averaged over all
  nine cases, and with the true numbers alone. Otherwise the old AI stays.
- **Once:** `scripts/score_2018.py` stops if the code isn't committed, if there is a result, or if a half-finished run
  came from other code. Nothing is changed and scored again afterwards. A fresh checker read the script first; the
  faults it found (mixing code versions or half-written lines on resuming, two runs at once) were fixed before.

### Changed after the first try, before any result (06:30)

The first run stopped before a single race was simulated: "6 races... Too few races for a verdict". The loader had
dropped 10 of the 16 dry races, because 2018's timing lacks the tyre on lap 1 (and for the leader a few laps more).
By the letter of the rules above that meant "the old AI stays". I judged it a loader fault instead: the rules ask for
every dry race in the data, and no number for either AI had been computed or seen. The fix, for 2018 only and with a
test: the first tyre is the next one seen, unless the car stopped before. Now all 16 dry races load, with 306 drivers.
Nothing else in the rules changed.

Four of them (Monaco, Canada, Mexico, Abu Dhabi) have no team comparison: teams ran two kinds that are both "soft" in the
simulator's three names, a plan it can't run. This doesn't touch the verdict, which is new AI against old.

## Final test on 2018: the new AI is kept (06:37)

Scored once, 16 dry races, 306 drivers, 2,000 races each, 9 cases. Both conditions of the verdict hold.

| New AI against the old one | Places gained | 95% range | Better | Worse |
|---|---|---|---|---|
| All nine cases | +0.159 | 0.134 to 0.185 | 12.2% | 6.7% |
| True numbers | +0.075 | 0.045 to 0.105 | 9.6% | 6.9% |
| Wear believed 30% too low | +0.489 | 0.366 to 0.613 | 21.1% | 5.9% |

| New AI, true numbers, against | Places gained | 95% range | Finished worse |
|---|---|---|---|
| The simulator's rules | +0.501 | 0.408 to 0.595 | 14.0% |
| The best fixed plan | +0.353 | 0.290 to 0.416 | 12.7% |
| The team's stops (12 races) | +1.98 | 1.24 to 2.73 | 5.5% |

The gain on the old AI was above zero in all 16 races. Over the nine cases the new AI finished behind the rules 14.8% of
the time and behind the plan 13.8%. The old AI's own rates against those two were not saved for 2018, and 2018 isn't
opened again to get them; the comparison of rates is on 2024. By subtraction, with wear believed 30% too low the old AI
lost 0.18 places to the rules, where the new one gains 0.31.

Smaller than on 2024 (+0.244), as expected for a choice made there. All output: `cache/v2/score-2018.log`.

## The page after the first round of checks (06:45)

Two fresh checkers (one to break it, one for phone, keyboard and accessibility). Fixed and tested again in the browser:
a swipe over the slider changed the lap; results weren't read out, and half-counted numbers were; the driver was lost on
changing race; runs at the same time took 15 s for three instead of 4 s; the player left empty space when it got
shorter; a lap out of range was ignored in silence; damaged files showed a raw error; lap 1 wasn't explained.
Left as they are, because the whole app does it: the browser's Back button, and links that quietly fall back.
The page now uses the new AI.

## The page after the second round of checks (07:10)

One fresh checker looked at the fixes, and another compared every number on the page with the raw timing of all 60 races.
The AI's saved decisions, the numbers in its sentences and eight replayed games were right. Proved and fixed, with tests:

- The chosen driver was forgotten after a race without them; forced colours hid the choices and the bars.
- Two lapped cars in Azerbaijan 2024 (Ocon, Bottas) were shown as retired, as their last lap has no time in the feed.
  Retired or not now agrees with the official results in all 60 races. The shared helper behind this is also used by the
  simulator and the Race page; it's left alone there, so the simulator's results stay identical.
- The team's tyre kept ageing after a lapped car had finished.
- A set the feed never named (Perez, Hungary 2026) was shown as mediums. It now says it wasn't recorded.
- Two cars far behind were said to have a plan the simulator can't run. They were too many laps down to count.
- In many stops the AI reacts to a flag that was over by then. The reason now says so (count below).
- The reasons left out traffic when a stop paid off anyway, and some didn't add up when rounded.
- The help gave the 2018 gain as 0.16 without saying it covers wrong numbers too. With true numbers it is 0.07.

Not fixed, because the timing data has it so: the red flag in Mexico 2026 shows as a safety car, and a car that never
started shows as "Out after 0 laps".

## Third and last round (07:30)

A checker tried to prove the number fixes wrong. It found no wrong sentence numbers. Fixed: "already over" was missing when
the flag ended during the lap of the stop. Counted properly, 201 of the AI's 1,869 stops react to a flag that was over by
then, and 5 to one that had become another flag. Also fixed: "new" for team tyres that had been used before, and a rule
missing from the note about plans the simulator can't run. Now explained in the help instead of changed: the AI plans a
lapped car's race to the full distance, it makes no choice while a car is long overdue, and for a few drivers in 2026
the recorded tyre changes don't match their pit visits. These last edits were tested by me, not by another checker.

## Before the merge

The page's prepared races moved from `cache/` to `views/strategist_races/`, which is in the repo: otherwise the live app would
have none. They hold plans, results and the simulator's numbers, no lap times. After a new race, run
`scripts/export_strategist.py` and commit its file; until then the page says the race isn't ready yet.
