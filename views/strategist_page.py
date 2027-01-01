"""The AI strategist: its pit stops beside the team's in a real race, then yours against its own."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import streamlit as st

from src import races
from src import strategist_page as page
from src.charts import FALLBACK_COLOR, contrast
from src.race_sim import SETS
from src.strategist import NAMES, FixedPlan
from views import data, tyres
from views.links import requested, requested_int
from views.loading import loading
from views.race import EVENT_CHOICE, bundled_season
from views.ruler import pick_round, pick_season, round_stops
from views.state import (
    favourite,
    initial,
    keep_widget_state,
    race_key,
    remember,
    remembered_round,
    remembered_season,
)
from views.text import lap_ranges, plural
from views.theme import STRATEGIST_STYLE

log = logging.getLogger(__name__)
TEMPLATE = Path(__file__).with_name("strategist.html")
COMMAND = "PYTHONPATH=. .venv/bin/python scripts/export_strategist.py"
BLOCKED = {
    page.WET: "**No AI for this race: it was wet.** The AI only knows dry-weather tyres.",
    page.NO_TYRES: (
        "**No AI for this race: tyre data is missing.** Without it the AI can't plan stops."
    ),
    page.WAITING: ("**This race isn't ready yet.** The AI's stops haven't been worked out for it."),
}
PLAYERS = {  # name, what it is, and what it's called when it finishes ahead of you
    "you": ("You", "Your stops", ""),
    "ai": ("The AI", "Decides lap by lap", "AI ahead"),
    "best": ("Best fixed plan", "Chosen before the start, never changed", "Fixed plan ahead"),
    "team": ("The team", "Its real stops", "Team ahead"),
}
LAST_DRIVER = "strategist:driver"  # the one you picked, not a stand-in for one who didn't race
LUCK = "You and every rival get the same luck in each race."
PROOF = "These are simulated races, not proof of what would happen in a real one."
SAID = '<p class="sr" role="status" id="beat-said"></p>'
SAY = """<script>
document.getElementById("beat-said").textContent =
  [...document.querySelectorAll(".st-key-beat [data-say]")].map(node => node.textContent).join(" ");
</script>"""
COUNT_UP = """<script>
if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
  const numbers = [...document.querySelectorAll(".st-key-beat [data-to]")];
  const began = performance.now();
  const count = now => {
    const part = Math.max(0, Math.min(1, (now - began) / 700));
    for (const node of numbers)
      node.textContent = (node.dataset.to * (1 - (1 - part) ** 3)).toFixed(1);
    if (part < 1) requestAnimationFrame(count);
  };
  count(began);
}
</script>"""


@st.cache_data(show_spinner=False, max_entries=16)
def prepared(year: int, round_number: int, saved_at: float) -> dict:
    return page.load(year, round_number)


@st.cache_data(show_spinner=False, max_entries=64)
def rivals(year: int, round_number: int, driver: int, saved_at: float) -> dict[str, np.ndarray]:
    return page.rivals(prepared(year, round_number, saved_at), driver)


@st.cache_data(show_spinner=False, max_entries=16)
def real_race(year: int, event: str, bundle_version: str, _race: races.Race) -> dict:
    return page.real_race(_race.laps, _race.drivers)


def pick_race(row, index: dict[str, str], bundle_version: str) -> tuple[int, int, str]:
    """The year, round and name of the race chosen here, or elsewhere in the app before."""
    sessions = data.bundled_sessions(bundle_version)
    known = sessions[sessions["Session"] == races.RACE]
    keys = known["Year"].astype(str) + "-" + known["Round"].astype(str)
    known = known.assign(Status=keys.map(index)).dropna(subset="Status")
    years = sorted(set(known["Year"]), reverse=True)

    def choose_year() -> int:
        wanted = remembered_season() or requested_int("season")
        if wanted in years:
            return years.index(wanted)
        ready = set(known.loc[known["Status"] == page.READY, "Year"])
        return next((at for at, year in enumerate(years) if year in ready), 0)

    with row:
        year = pick_season("strategist_season", years, choose_year)
    season = known[known["Year"] == year].sort_values("Round")
    events = season["EventName"].tolist()

    def choose_event() -> str:
        chosen = season.loc[season["Round"] == remembered_round(year), "EventName"]
        linked = {races.slugify(name): name for name in events}.get(requested("race"))
        wanted = [next(iter(chosen), None), st.session_state.get(EVENT_CHOICE), linked]
        ready = season.loc[season["Status"] == page.READY, "EventName"].tolist()
        return next((event for event in wanted if event in events), (ready or events)[-1])

    stops = round_stops(season, bundled_season(year, bundle_version))
    event = pick_round(f"strategist_ruler:{year}", "Grand Prix", stops, events, choose_event)
    st.session_state[EVENT_CHOICE] = event
    return year, int(season.loc[season["EventName"] == event, "Round"].iloc[0]), event


def pick_driver(row, race: races.Race, saved: dict, real: dict) -> str:
    """Every driver whose starting tyre is known, in the order they finished."""
    known = {saved["before"]["drivers"][driver] for driver in saved["starts"]}
    left = sorted(real["out"], key=real["out"].get, reverse=True)
    codes = [c for c in [row[0] for row in real["order"][-1]] + left if c in known]
    teams = dict(zip(saved["before"]["drivers"], saved["before"]["teams"], strict=True))

    def choose() -> str:
        wanted = st.session_state.get(LAST_DRIVER), requested("who"), favourite()
        return next((code for code in wanted if code in codes), codes[0])

    key = race_key(race, "strategist_who")
    return row.selectbox(
        "Driver",
        codes,
        index=codes.index(initial(key, choose)),
        format_func=lambda code: (
            f"{code} · {teams[code]}{' (retired)' if code in real['out'] else ''}"
        ),
        key=key,
        width=280,
        on_change=lambda: st.session_state.update({LAST_DRIVER: st.session_state[key]}),
    )


def facts(saved: dict, real: dict) -> str:
    parts = [f"{saved['year']} {saved['event']}", plural(saved["before"]["laps"], "lap")]
    for kind, name in page.FLAG_NAMES.items():
        laps = [n for flag, a, b in real["flags"] if flag == kind for n in range(a, b + 1)]
        if laps:
            parts.append(f"{name}, {lap_ranges(laps)}")
    return " · ".join(parts)


def player(race: races.Race, saved: dict, real: dict, code: str) -> str:
    """The page inside the frame, with this driver's race in it."""
    driver, total = saved["before"]["drivers"].index(code), saved["before"]["laps"]
    last = real["out"].get(code, total)
    stops = [stop for stop in saved["ai"][driver] if stop["lap"] <= last]
    firsts = [1, *(stop["lap"] + 1 for stop in stops)]
    kinds = [saved["starts"][driver], *(stop["to"] for stop in stops)]
    ends = [first - 1 for first in firsts[1:]] + [min(total, saved["driven"][driver])]
    lanes = {
        "ai": [[NAMES[k], a, b] for k, a, b in zip(kinds, firsts, ends, strict=True)],
        "team": real["stints"][code],
    }
    colors = {c: race.driver_styles.get(c, {}).get("color", FALLBACK_COLOR) for c in race.drivers}
    used = {kind for sets in [*real["stints"].values(), lanes["ai"]] for kind, *_ in sets}
    show = {
        "who": code,
        "total": total,
        "cars": colors,
        "ink": max(("#15151E", "#FFFFFF"), key=lambda ink: contrast(ink, colors[code])),
        "order": real["order"],
        "out": real["out"],
        "flags": real["flags"],
        "lanes": lanes,
        "why": [
            {"flag": stop["flag"], "text": page.why(stop, real["ends"][stop["lap"] - 1])}
            for stop in stops
        ],
        "badges": {kind: tyres.badge(kind, race.compound_colors) for kind in used},
    }
    # The data sits inside a script tag, so a "</" in it must not close the tag.
    return TEMPLATE.read_text().replace("/*DATA*/", json.dumps(show).replace("</", "<\\/"))


def plan_strip(start: int, plan: dict[int, int], total: int, colors: dict[str, str]) -> str:
    """Your plan to scale, drawn like the lanes of the player."""
    marks = [0, *plan, total]
    parts = []
    for kind, first, last in zip([start, *plan.values()], marks, marks[1:], strict=False):
        laps = plural(last - first, "lap")
        badge = tyres.badge(NAMES[kind], colors)
        parts.append(
            f'<span style="flex:{last - first}" title="{NAMES[kind].capitalize()}, {laps}">'
            f'<img src="{badge}" alt="{NAMES[kind].capitalize()}, {laps}">'
            f'<i aria-hidden="true">{last - first}</i></span>'
        )
    return f'<div class="plan" role="group" aria-label="Your plan">{"".join(parts)}</div>'


def edit_plan(race: races.Race, saved: dict, code: str) -> tuple[dict[int, int], str | None]:
    """The stops you chose, and what is wrong with them if the simulator can't run them."""
    driver, total = saved["before"]["drivers"].index(code), saved["before"]["laps"]
    start, first = saved["starts"][driver], list(page.first_plan(saved, driver).items())
    state = st.session_state

    def key(name: str) -> str:
        return race_key(race, f"beat:{code}:{name}")

    state.setdefault(key("count"), max(len(first), 1))
    count = st.segmented_control(
        "Number of stops", range(1, max(4, len(first)) + 1), required=True, key=key("count")
    )
    stops = []
    for at in range(count):
        # An extra stop starts halfway between the one before it and the finish.
        spare = ((stops[-1][0] or 2) + total) // 2 if stops else total // 2
        lap, kind = first[at] if at < len(first) else (min(spare, total - 1), 0)
        state.setdefault(key(f"lap{at}"), lap)
        state.setdefault(key(f"tyre{at}"), kind)
        with st.container(horizontal=True):
            lap = st.number_input(f"Stop {at + 1}, lap", 1, step=1, key=key(f"lap{at}"), width=128)
            kind = st.segmented_control(
                f"Stop {at + 1}, change to",
                range(len(NAMES)),
                format_func=lambda kind: NAMES[kind].capitalize(),
                required=True,
                key=key(f"tyre{at}"),
            )
        stops.append((lap, kind))
    problem = page.plan_problem([(lap or 0, kind) for lap, kind in stops], start, total)
    if problem:
        st.info(problem, icon=":material/error:")
        return {}, problem
    plan = dict(sorted(stops))
    st.html(plan_strip(start, plan, total, race.compound_colors))
    used = [start, *plan.values()]
    left = (f"{SETS[k] - used.count(k)} {name.lower()}" for k, name in enumerate(NAMES))
    st.caption("Sets left: " + ", ".join(left))
    return plan, None


def no_team(saved: dict, real: dict, code: str) -> str | None:
    """Why the team's result is missing, if it is."""
    driver, total = saved["before"]["drivers"].index(code), saved["before"]["laps"]
    if driver in saved["finished"]:
        return None
    if code in real["out"]:
        laps = plural(real["out"][code], "lap")
        return f"{code} retired after {laps}, so the team's plan was never finished."
    stops = list(saved["team"].get(driver, {}).items())
    if stops and not page.plan_problem(stops, saved["starts"][driver], total):
        laps = plural(total - saved["driven"][driver], "lap")
        return f"{code} finished {laps} down, too far back to count as a plan for the whole race."
    return (
        f"The simulator can't run {code}'s real stops as they were: it allows one stop a lap, from "
        f"lap 2 to {total - 1}, on 3 sets of softs, 3 of mediums and 2 of "
        "hards, with at least two different tyres."
    )


def results(yours: np.ndarray, others: dict[str, np.ndarray]) -> str:
    """Everyone's average place, then you against each rival in the same races."""
    average = {"you": round(float(yours.mean()), 1)}
    average |= {who: round(float(places.mean()), 1) for who, places in others.items()}
    duels = {who: page.against(yours, places) for who, places in others.items()}
    apart = abs(average["you"] - average["ai"])
    gap = f"{apart:.1f} places higher" if apart else "less than 0.1 places higher"
    title, line = {
        "you": ("You beat the AI.", f"You finish {gap} on average."),
        "them": ("The AI beat you.", f"It finishes {gap} on average."),
        None: ("Level with the AI.", "No clear winner in these races."),
    }[duels["ai"]["winner"]]
    low, high = int(min(average.values())), int(max(average.values())) + 1
    rows = "".join(
        f'<li class="{who}"><span class="value"><span class="sr">{value:.1f}</span>'
        f'<span aria-hidden="true" data-to="{value}">{value:.1f}</span></span>'
        f"<span><b>{name}</b><small>{what}</small></span>"
        f'<span class="scale" aria-hidden="true">'
        f'<i style="left:{(value - low) / (high - low) * 100:.1f}%"></i></span></li>'
        for who, value in sorted(average.items(), key=lambda item: item[1])
        for name, what, _ in [PLAYERS[who]]
    )
    bars = ""
    for who, duel in duels.items():
        name, _, behind = PLAYERS[who]
        name = "the " + name.removeprefix("The ").replace("Best", "best")
        shares = [
            ("ahead", "You ahead", duel["ahead"]),
            ("level", "Same place", duel["level"]),
            ("behind", behind, duel["behind"]),
        ]
        split = "".join(f'<i class="{key}" style="flex:{n}"></i>' for key, _, n in shares if n)
        counts = "".join(
            f'<span><i class="{key}" aria-hidden="true"></i>{words} <b>{n:,}</b></span>'
            for key, words, n in shares
        )
        bars += (
            f'<h3 class="who">You against {name}</h3>'
            f'<div class="split" aria-hidden="true">{split}</div>'
            f'<div class="counts">{counts}</div>'
        )
    return (
        f'<p class="verdict" data-say>{title}</p><p data-say>{line}</p>'
        f'<div class="ends"><span>Average finishing place, lower is better</span>'
        f'<span aria-hidden="true"><i>P{low}</i><i>P{high}</i></span></div>'
        f'<ol class="places">{rows}</ol>'
        f'<p class="ends">Who finished ahead, in {len(yours):,} races</p>{bars}'
    )


@st.fragment
def beat(race: races.Race, saved: dict, real: dict, code: str, saved_at: float) -> None:
    driver, state = saved["before"]["drivers"].index(code), st.session_state
    start, missing = NAMES[saved["starts"][driver]].lower(), no_team(saved, real, code)
    st.html(STRATEGIST_STYLE + SAID)
    st.header("Can you beat the AI?")
    begins = "one stop at half distance" if missing else "the team's real plan"
    if not missing and code in real["out"]:
        begins = f"the team's stops up to lap {real['out'][code]}, where {code} retired"
    st.markdown(
        f"Choose {code}'s stops. The start on {start}s is fixed, as in the real race. "
        f"It begins as {begins}."
    )
    if missing:
        st.info(f"{missing} You can still play against the AI and the best fixed plan.")
    result_key, failed_key, again_key = (
        f"beat-{name}:{saved['year']}:{saved['round']}:{code}"
        for name in ("result", "failed", "again")
    )
    left, right = st.columns([5, 7], gap="large")
    with left:
        plan, problem = edit_plan(race, saved, code)
        run = st.button("Run 1,000 races", type="primary", disabled=bool(problem))
    run = state.pop(again_key, False) or run
    with right:
        st.markdown(f"**{PROOF}**")
        spot = st.empty()
        if run:
            state.pop(result_key, None)
            state.pop(failed_key, None)
            try:
                with spot.container(), loading("Running 1,000 races", lambda: [LUCK]):
                    others = rivals(saved["year"], saved["round"], driver, saved_at)
                    yours = page.finishes(saved, driver, FixedPlan(plan))
                state[result_key] = (plan, yours, others)
            except Exception:
                log.exception("The simulated races failed")
                state[failed_key] = True
        if state.get(failed_key):
            with spot.container():
                st.error("The races didn't finish. Your stops are kept.")
                st.button(
                    "Try again",
                    key=f"{again_key}:button",
                    disabled=bool(problem),
                    on_click=state.update,
                    args=({again_key: True},),
                )
            return
        if result_key not in state:
            spot.caption(
                "Your average finishing place will show here, next to "
                + ("the AI and" if missing else "the AI, the team and")
                + " the best fixed plan."
            )
            return
        ran, yours, others = state[result_key]
        with spot.container():
            if ran != plan:
                st.info(
                    "You changed your plan. These results are for the one before; "
                    "run the races again."
                )
            st.html(
                results(yours, others) + (SAY + COUNT_UP if run else ""),
                unsafe_allow_javascript=True,
            )


def render() -> None:
    keep_widget_state()
    bundle_version, index = data.bundle_version(), page.index()
    if not index:
        st.title("AI strategist")
        st.info("No races are prepared yet. This makes them, in about an hour:")
        st.code(COMMAND, language="bash")
        return
    row = st.container(horizontal=True)
    year, round_number, event = pick_race(row, index, bundle_version)
    remember(year, round_number)
    address = {"season": str(year), "race": races.slugify(event)}
    st.title("AI strategist")
    status = index[f"{year}-{round_number}"]
    if status != page.READY:
        st.query_params.from_dict(address)
        st.info(f"{BLOCKED[status]} Pick another Grand Prix.")
        return
    with loading(
        f"Loading the {year} {event}", lambda: data.venue_facts(year, event, bundle_version)
    ):
        try:
            saved_at = page.race_file(year, round_number).stat().st_mtime
            saved = prepared(year, round_number, saved_at)
            race = data.race(year, event, races.RACE, bundle_version)
            real = real_race(year, event, bundle_version, race)
        except Exception:
            log.exception("Couldn't load %s %s", year, event)
            st.error("Couldn't load this race. Try again, or prepare it again with this:")
            st.code(f"{COMMAND} --only {year}-{round_number}", language="bash")
            st.button("Try again")
            st.stop()
    code = pick_driver(row, race, saved, real)
    st.query_params.from_dict(address | {"who": code})
    st.caption(facts(saved, real))
    st.header("When would the AI have stopped?")
    st.markdown(
        "The order is the real race. The AI only says what it would have done; "
        "it doesn't change the race."
    )
    if code in real["out"]:
        st.info(
            f"**{code} retired after {plural(real['out'][code], 'lap')}.** The stops end there, "
            "and the rest of the race plays on without the car."
        )
    st.iframe(player(race, saved, real, code))
    with st.container(key="beat"):
        beat(race, saved, real, code, saved_at)
    with st.expander("How this works"):
        st.markdown(HOW)


HOW = """\
**The AI's stops.** At the end of every lap but the first the AI compares two times to the flag: \
stopping now, or staying out for at least one more lap. "Win back" is the difference between \
them. It then weighs that against the price of a stop: the time lost in the pits, plus what it \
expects to lose in traffic. Under a flag it counts a stop as a fifth cheaper than measured. Two \
small habits from its training can tip a close call: a few tenths of a second towards stopping, \
and a little more when it is stuck behind a car. Stops are on the lap that ends in the pits.

**Lap 1.** The AI makes its first choice at the end of lap 2, so it can't change tyres under a red \
flag on lap 1, as some teams did.

**What it knows.** Only what the real race had shown one lap before. So it hears of a flag up to \
a lap later than the team did, and can stop at a flag's low price when the flag has just ended; a \
real team would have paid the full price there. It guesses the traffic from that lap too. Its car \
stays where the team's stops put it, on the AI's own tyres. It counts on the full distance, even \
for a lapped car that will drive fewer laps, and makes no choice on a lap \
where the car is long overdue.

**It doubts its numbers.** It starts from the tyre wear that earlier races suggest. Then it \
watches how long rivals keep their tyres: if they stop sooner than it expects, it takes the tyres \
to wear faster, and if later, slower. Every "win back" uses its guess at that moment. In the 1,000 \
simulated races tyres do wear as it first expects, which no team can count on.

**What it learned from.** It was trained on simulated races based on 2019–2023 and chosen on 2024, \
so 2024 is not a fresh test of it. In the final test, simulated races based on 2018, it finished \
0.07 places higher on average than the AI before it, which never doubted its numbers. Over nine \
tests, eight of them with wrong numbers on purpose, it was 0.16 places.

**The 1,000 races.** You, the AI, the team and the best fixed plan each drive the same 1,000 \
simulated races, with the same safety cars and the same luck. A win means finishing higher on \
average by more than luck explains, two standard errors of the difference, and being ahead more \
often than behind. The best fixed plan was \
searched in this same simulator, so it is hard to beat there. All plans may use 3 sets of softs, \
3 of mediums and 2 of hards, counting the start, and need at least two of the three tyres.

**The running order** comes from the race's own lap times, before any penalties. Laps on a tyre \
are counted since it was fitted, so a used set shows fewer laps than it has done. Where the timing \
missed a lap, the gap is an estimate. Flags come from the leader's timing, which can miss one that \
was out only briefly. The team's stops are the tyre changes in the timing, and for a few drivers \
in 2026 those don't match the laps they were in the pits.\
"""
