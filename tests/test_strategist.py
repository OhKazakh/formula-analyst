import sys
from dataclasses import fields, replace

import numpy as np
import pytest

from src import race_sim, strategist
from src.race_sim import GREEN, HARD, MEDIUM, RED, SC, SOFT, STAY, STRATEGY, TUNED, Entry, View
from src.strategist import FixedPlan, Strategist, Weights

LAPS, CARS, US, RUNS = 40, 10, 5, 300
BEFORE = {
    "drivers": [f"D{i}" for i in range(CARS)],
    "teams": [f"T{i // 2}" for i in range(CARS)],
    "slot": np.arange(1, CARS + 1),
    "laps": LAPS,
    "wet": False,
}
CTX = {
    "pace": np.linspace(-0.6, 0.6, CARS),
    "pace_error": 0.3,
    "wear": race_sim.flat_wear(),
    "base": 90.0,
    "loss": 22.0,
    "loss_sc": 12.0,
    "sc": 0.012,
    "vsc": 0.006,
    "red": 0.1,
    "sc_laps": np.array([3, 4, 5]),
    "out_first": 0.03,
    "out_later": 0.002,
    "passing": 0.0,
    "life": np.array([0.27, 0.36, 0.45, 0.4]) * LAPS,
}

# Wins from the simulator as it was at the tag `before-race-strategist`.
GOLDEN = [199, 55, 34, 4, 4, 1, 2, 0, 1, 0]


def race(decide, ctx=CTX, start=MEDIUM, seed=3, params=STRATEGY):
    entry = Entry(US, start, decide)
    return race_sim.play(BEFORE, ctx, params, runs=RUNS, seed=seed, entry=entry)


def ai():
    return Strategist(CTX, STRATEGY, LAPS, US, Weights(traffic=0.5, place=0.2))


def recorded(ctx=CTX, on_lap=lambda lap: None, params=STRATEGY):
    """Every view our car was shown, with the choice it made, and how the race ended."""
    seen, pilot = [], ai()

    def decide(view):
        choice = pilot(view)
        seen.append((view, choice))
        on_lap(view.lap)
        return choice

    return seen, race(decide, ctx, params=params)


def same(one, two):
    values = [(getattr(one[0], f.name), getattr(two[0], f.name)) for f in fields(View)]
    return all(np.array_equal(a, b) for a, b in [*values, (one[1], two[1])])


def test_the_default_rules_still_give_the_results_from_before_outside_decisions():
    wins = race_sim.simulate(BEFORE, CTX, TUNED, runs=RUNS, seed=3) * RUNS
    assert wins.round().astype(int).tolist() == GOLDEN


def test_later_laps_do_not_reach_the_strategist(monkeypatch):
    """Change everything the simulator draws after lap 15: nothing seen up to then may move."""
    make, made = np.random.default_rng, []
    monkeypatch.setattr(np.random, "default_rng", lambda seed: made.append(make(seed)) or made[-1])
    seen, ended = recorded()
    changed, ended_changed = recorded(
        on_lap=lambda lap: lap == 15 and made[-1].bit_generator.advance(12345)
    )
    until = [view.lap for view, _ in seen].index(15) + 1
    assert all(same(a, b) for a, b in zip(seen[:until], changed[:until], strict=True))
    assert not same(seen[until], changed[until])
    assert not np.array_equal(ended, ended_changed)


def test_how_long_a_safety_car_will_stay_is_not_shown():
    short, long = (recorded(CTX | {"sc": 0.2, "sc_laps": np.array([n])})[0] for n in (3, 9))
    started = short[0][0].neutral == SC
    assert started.any()
    # Out since lap 1, so both safety cars are still there on laps 2 to 4.
    assert all(same(a, b) for a, b in zip(short[:3], long[:3], strict=True))
    assert not same(short[3], long[3])


def test_how_long_each_set_of_tyres_will_last_is_not_shown():
    even, spread = (recorded(params=replace(STRATEGY, stint_sd=sd))[0] for sd in (0.0, 0.2))
    # Drawn before the start, but no tyre is worn out on laps 2 to 4.
    assert all(same(a, b) for a, b in zip(even[:3], spread[:3], strict=True))
    assert not same(even[-1], spread[-1])


def test_a_view_holds_only_what_the_pit_wall_can_see():
    shown = {field.name for field in fields(View)}
    assert shown == {"lap", "total", "clock", "kind", "age", "stopped", "neutral", "used"}


def test_a_car_that_never_wants_to_stop_still_runs_two_compounds():
    views = []

    def never(view):
        views.append(view)
        return np.full(RUNS, STAY)

    race(never)
    last = views[-1]
    going = np.isfinite(last.clock[US])
    assert last.lap == LAPS
    assert ((last.used > 0).sum(axis=0)[going] == 2).all()
    assert (last.age[US][going] == 1).all()


@pytest.mark.parametrize("compound", [SOFT, MEDIUM, HARD])
def test_tyre_sets_run_out(compound):
    views = []

    def always(view):
        views.append(view)
        return np.full(RUNS, compound)

    race(always)
    assert views[-1].used[compound].max() == race_sim.SETS[compound]


def test_nobody_fits_new_tyres_as_the_race_ends():
    view = View(LAPS, LAPS, *[np.zeros((CARS, 1), dtype=int)] * 5, np.array([[1], [1], [0]]))
    assert race_sim.legal(np.array([HARD]), view, US).tolist() == [STAY]


def test_a_fixed_plan_stops_when_it_says():
    views, plan = [], FixedPlan({12: HARD, 30: SOFT})
    race(lambda view: views.append(view) or plan(view))
    by_lap = {view.lap: view for view in views}
    going = np.isfinite(by_lap[31].clock[US])
    assert (by_lap[12].kind[US] == MEDIUM).all()
    assert (by_lap[13].kind[US][going] == HARD).all() and (by_lap[13].age[US][going] == 1).all()
    assert (by_lap[31].kind[US][going] == SOFT).all()


def test_outside_decisions_are_refused_in_the_wet():
    with pytest.raises(ValueError, match="dry"):
        race_sim.play(BEFORE | {"wet": True}, CTX, STRATEGY, entry=Entry(US, MEDIUM))


def test_with_no_safety_cars_the_table_finds_the_same_best_time_as_the_plans():
    ctx = CTX | {"loss": 30.0}  # dear enough that a third stop never pays
    table = strategist.time_to_go(ctx, STRATEGY, LAPS, Weights(chance=0.0))
    cost = strategist.tyre_costs(ctx, STRATEGY)

    def seconds(stops):
        kind, age, spent = MEDIUM, 1, 0.0
        for lap in range(1, LAPS + 1):
            spent += cost[kind, age]
            age += 1
            if lap in stops:
                kind, age, spent = stops[lap], 1, spent + ctx["loss"]
        return spent

    plans = strategist.fixed_plans(ctx, STRATEGY, LAPS, MEDIUM)
    assert min(map(seconds, plans)) == pytest.approx(table[1, 0, MEDIUM, 1], abs=0.05)


def test_a_safety_car_brings_a_due_stop_forward():
    pilot = ai()

    def first_stop(flag):
        for lap in range(2, LAPS):
            still = np.zeros((CARS, 1), dtype=int)
            clock = np.arange(CARS, dtype=float)[:, None] * 5
            used = np.array([[0], [1], [0]])
            view = View(
                lap, LAPS, clock, still + MEDIUM, still + lap, still > 0, still[0] + flag, used
            )
            if pilot(view)[0] != STAY:
                return lap

    assert first_stop(SC) < first_stop(GREEN)


def test_nearly_new_tyres_and_empty_racks_are_left_alone():
    still = np.zeros((CARS, 2), dtype=int)
    clock = np.arange(CARS, dtype=float)[:, None] * 5 + still
    # A free stop under a red flag: worn tyres go, unless they are three laps old.
    age = still + np.array([15, 3])
    used = np.array([[0, 0], [1, 1], [2, 0]])
    choice = ai()(View(15, LAPS, clock, still + MEDIUM, age, still > 0, still[0] + RED, used))
    assert choice[0] in (SOFT, MEDIUM) and choice[1] == STAY


def test_the_strategist_beats_a_poor_plan():
    good, poor = (race_sim.places(race(d), US).mean() for d in (ai(), FixedPlan({3: HARD})))
    assert good < poor


def test_the_rules_rival_has_the_same_sets_as_everyone(monkeypatch):
    """Left to the simulator's rules, our car once ran six sets of hards. Only two exist."""
    fitted, resolve = np.zeros((3, 1000), dtype=int), race_sim._resolve

    def watch(clock, moved, natural, free, *rest):
        frame = sys._getframe(1).f_locals
        fitted[frame["kind"][US], np.arange(1000)] += frame["stop"][US]
        return resolve(clock, moved, natural, free, *rest)

    monkeypatch.setattr(race_sim, "_resolve", watch)
    entry = Entry(US, HARD)
    worn = CTX | {"life": CTX["life"] * 0.4}  # short-lived tyres, so many stops
    race_sim.play(BEFORE, worn, STRATEGY, runs=1000, seed=3, entry=entry)
    fitted[HARD] += 1
    assert fitted.sum(axis=0).max() > 3
    assert (fitted.max(axis=1) <= race_sim.SETS).all()


def test_the_first_tyres_have_done_the_first_lap():
    """They count the lap already driven, as tyres fitted later do."""
    views, plan = [], FixedPlan({10: HARD})
    race(lambda view: views.append(view) or plan(view))
    going = np.isfinite(views[-1].clock[US])
    ages = {view.lap: view.age[US][going] for view in views}
    assert (ages[2] == 2).all() and (ages[10] == 10).all() and (ages[11] == 1).all()


def test_a_stop_under_a_red_flag_costs_nothing():
    ctx = CTX | {"sc": 1.0, "vsc": 0.0, "red": 2.0, "out_first": 0, "sc_laps": np.array([50])}
    params = replace(STRATEGY, sc_rate=1.0, out_rate=0.0)
    ends = []
    for plan in ({5: HARD}, {}):
        views, stops = [], FixedPlan(plan)
        entry = Entry(US, MEDIUM, lambda view, v=views, s=stops: v.append(view) or s(view))
        off = {"_traffic": False}
        race_sim.play(BEFORE, ctx, params, runs=RUNS, seed=3, without=off, entry=entry)
        red = views[3].neutral == RED
        ends.append((views[4].clock[US] - views[4].clock[US - 1])[red])
    assert red.any()
    np.testing.assert_allclose(ends[0], ends[1])


def test_the_table_knows_the_last_lap_is_too_late_to_stop():
    table = strategist.time_to_go(CTX, STRATEGY, LAPS, Weights())
    assert table[LAPS, 0].min() > 1e5  # one compound, one lap left: nothing legal remains
    assert table[LAPS - 1, 0].max() < 1e5


def test_a_strategist_cannot_change_its_own_tyre_count():
    views = []

    def cheat(view):
        views.append(view.used.copy())
        view.used[:] = 0
        return np.full(RUNS, HARD)

    race(cheat)
    assert views[-1][HARD].max() == race_sim.SETS[HARD]


def test_a_season_with_no_safety_cars_yet_still_gives_a_table():
    table = strategist.time_to_go(CTX | {"sc": 0.0, "vsc": 0.0}, STRATEGY, LAPS, Weights())
    assert np.isfinite(table).all()
