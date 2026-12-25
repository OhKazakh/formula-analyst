const DATA = "../v1/";
const SITE = "https://formula-analyst.streamlit.app/";
const SHOWN = 10;

/** The next race to start, the newest race with a prediction and the newest season with a title table. */
function choose(index, now) {
  const races = index.seasons
    .flatMap((season) => season.rounds.map((race) => ({ ...race, year: season.year })))
    .sort((a, b) => a.date.localeCompare(b.date));
  return {
    next: races.find((race) => new Date(race.date) > now),
    predicted: races.findLast((race) => race.prediction),
    title: index.seasons.find((season) => season.title)?.year,
    latest: index.seasons[0]?.year,
  };
}

function timeLeft(date, now) {
  const minutes = Math.max(0, Math.ceil((new Date(date) - now) / 60000));
  return { days: Math.floor(minutes / 1440), hours: Math.floor(minutes / 60) % 24, minutes: minutes % 60 };
}

/** The same race name the full site uses in its links. */
function slug(event) {
  return event.normalize("NFKD").replace(/[^\x00-\x7f]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
}

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function table(headings, rows) {
  const last = headings.length - 1;
  const cells = (tag, values) => values.map((value, i) => el(tag, { className: i === last ? "number" : "" }, value));
  const head = el("tr", {}, ...cells("th", headings));
  for (const th of head.children) th.scope = "col";
  const body = rows.map((row) => el("tr", {}, ...cells("td", row)));
  return el("table", {}, el("thead", {}, head), el("tbody", {}, ...body));
}

function driver(row) {
  const cell = document.createDocumentFragment();
  cell.append(row.name, el("small", {}, row.team));
  return cell;
}

function showNext({ next, latest }) {
  const box = document.getElementById("next");
  clearInterval(showNext.timer);
  if (!next) {
    box.replaceChildren(
      el("h1", {}, `The ${latest} season is over`),
      el("p", {}, "The countdown starts again once next season's calendar is in."),
    );
    return;
  }
  const clock = el("div", { className: "countdown" });
  const tick = () => {
    const now = new Date();
    if (new Date(next.date) <= now) return load();
    const left = timeLeft(next.date, now);
    clock.replaceChildren(
      ...Object.entries(left).map(([unit, value]) =>
        el("div", {}, el("b", {}, String(value)), el("span", {}, value === 1 ? unit.slice(0, -1) : unit)),
      ),
    );
  };
  const when = new Date(next.date).toLocaleString("en-GB", {
    weekday: "long", day: "numeric", month: "long", hour: "2-digit", minute: "2-digit",
  });
  box.replaceChildren(
    el("h1", {}, next.event),
    clock,
    el("p", {}, `Starts ${when}, your time.`),
  );
  showNext.timer = setInterval(tick, 15000);
  tick();
}

function showPrediction(race, data) {
  const box = document.getElementById("prediction");
  if (!race) return box.replaceChildren();
  const finished = data.order.some((row) => row.finished !== null);
  const rows = data.order.map((row) => [
    String(row.predicted),
    driver(row),
    String((finished ? row.finished : row.qualified) ?? "–"),
  ]);
  const order = table(["Predicted", "Driver", finished ? "Finished" : "Qualified"], rows);
  const extra = [...order.tBodies[0].rows].slice(SHOWN);
  for (const row of extra) row.hidden = true;
  const more = el("button", { className: "more", hidden: !extra.length }, `Show all ${rows.length} drivers`);
  more.onclick = () => {
    for (const row of extra) row.hidden = false;
    more.hidden = true;
  };
  const record = data.season_record;
  const where = `?season=${race.year}&race=${slug(race.event)}`;
  box.replaceChildren(
    el("h2", {}, finished ? `How the ${race.event} prediction did` : `Predicted order: ${race.event}`),
    order,
    more,
    ...(record
      ? [
          el(
            "p",
            { className: "note" },
            `In ${race.year} the model has called ${record.winners_called} of ${record.races} winners. ` +
              `Picking whoever started first would have called ${record.winners_from_pole}.`,
          ),
        ]
      : []),
    el(
      "p",
      { className: "links" },
      ...(race.raced ? [el("a", { href: `${SITE}${where}&tab=replay` }, "Watch the replay")] : []),
      el("a", { href: `${SITE}predictions` }, "All predictions"),
    ),
  );
}

function showTitle(data) {
  const box = document.getElementById("title");
  if (!data) return box.replaceChildren();
  const link = el("p", { className: "links" }, el("a", { href: `${SITE}championship` }, "Full standings"));
  const [leader] = data.contenders;
  if (data.decided) {
    box.replaceChildren(
      el("h2", {}, `${data.year} champion`),
      el("p", {}, `${leader.name} won the title for ${leader.team} with ${leader.points} points.`),
      link,
    );
    return;
  }
  const error = data.model_error;
  const percent = (share) => `${Math.round(share * 100)}%`;
  const chance = (value) => (value === null ? "–" : value < 1 ? "Under 1%" : value > 99 ? "Over 99%" : `${Math.round(value)}%`);
  box.replaceChildren(
    el("h2", {}, `${data.year} title chances`),
    el("p", {}, `After the ${data.event}, with ${data.races_left} ${data.races_left === 1 ? "race" : "races"} left.`),
    table(
      ["Driver", "Points", "Chance"],
      data.contenders.map((row) => [driver(row), String(row.points), chance(row.chance_percent)]),
    ),
    el(
      "p",
      { className: "note" },
      `Treat these as rough. Since 2018 the favourite was given ${percent(error.favorite_average_chance)} on average ` +
        `and won ${percent(error.favorite_won_title)} of the time.`,
    ),
    link,
  );
}

async function get(path) {
  const response = await fetch(DATA + path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}

let loadedAt = 0;

async function load() {
  const status = document.getElementById("status");
  const retry = document.getElementById("retry");
  const content = document.getElementById("content");
  loadedAt = Date.now();
  retry.hidden = true;
  try {
    const index = await get("index.json");
    const found = choose(index, new Date());
    const [prediction, title] = await Promise.all([
      found.predicted && get(`${found.predicted.year}/${found.predicted.round}/prediction.json`),
      found.title && get(`${found.title}/title.json`),
    ]);
    showNext(found);
    showPrediction(found.predicted, prediction);
    showTitle(title);
    const updated = new Date(index.generated_at).toLocaleString("en-GB", { dateStyle: "long", timeStyle: "short" });
    document.getElementById("updated").textContent = `Data from ${updated}.`;
    status.textContent = navigator.onLine ? "" : "You're offline, so this is the last saved copy.";
    content.hidden = false;
  } catch (error) {
    console.error(error);
    status.textContent = content.hidden
      ? "The race data didn't load. Check your connection and try again."
      : "Couldn't update, so this may be out of date.";
    retry.hidden = false;
  }
}

if (typeof document !== "undefined") {
  // Without this first, the first visit's data isn't saved for offline use.
  const ready = navigator.serviceWorker
    ? navigator.serviceWorker.register("sw.js").then(() => navigator.serviceWorker.ready).catch(console.error)
    : Promise.resolve();
  load();
  ready.then(() => {
    // The page was open before the worker took over, so ask for the data once more through it.
    if (!performance.getEntriesByType("navigation")[0]?.workerStart) load();
  });
  document.getElementById("retry").onclick = load;
  // An installed app can stay open for days.
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && Date.now() - loadedAt > 10 * 60000) load();
  });
  addEventListener("online", load);
  addEventListener("beforeinstallprompt", (event) => {
    event.preventDefault();
    const button = document.getElementById("install");
    button.hidden = false;
    button.onclick = () => {
      button.hidden = true;
      event.prompt();
    };
  });
}
