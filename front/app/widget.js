// Formula Analyst: the next Grand Prix and the predicted podium on an iPhone Home Screen.
// Runs in Scriptable (https://scriptable.app). Unofficial fan project.

const HOME = "https://ohkazakh.github.io/formula-analyst/";

/** The next race to start and the newest race with a prediction. */
function choose(index, now) {
  const races = index.seasons
    .flatMap((season) => season.rounds.map((race) => ({ ...race, year: season.year })))
    .sort((a, b) => a.date.localeCompare(b.date));
  return {
    next: races.find((race) => new Date(race.date) > now),
    predicted: races.filter((race) => race.prediction).pop(),
    latest: index.seasons[0].year,
  };
}

/** Fetch a file, or fall back to the copy saved last time. */
async function get(path) {
  const files = FileManager.local();
  const saved = files.joinPath(files.cacheDirectory(), `formula-analyst-${path.replace(/\//g, "-")}`);
  try {
    const request = new Request(`${HOME}v1/${path}`);
    request.timeoutInterval = 10;
    const data = await request.loadJSON();
    if (data.schema_version !== 1) throw new Error("This widget is out of date.");
    files.writeString(saved, JSON.stringify(data));
    return data;
  } catch (error) {
    if (files.fileExists(saved)) return JSON.parse(files.readString(saved));
    throw error;
  }
}

function write(stack, text, font, color = "#f7f4f1") {
  const line = stack.addText(text);
  line.font = font;
  line.textColor = new Color(color);
  line.lineLimit = 1;
  line.minimumScaleFactor = 0.7;
  return line;
}

async function build(now) {
  const widget = new ListWidget();
  widget.backgroundColor = new Color("#15151e");
  widget.url = `${HOME}app/`;
  widget.setPadding(14, 14, 14, 14);
  const muted = "#c2c0c6";
  try {
    const index = await get("index.json");
    const { next, predicted, latest } = choose(index, now);
    const order = predicted && (await get(`${predicted.year}/${predicted.round}/prediction.json`)).order;

    if (next) {
      const start = new Date(next.date);
      write(widget, next.event.replace("Grand Prix", "GP"), Font.boldSystemFont(16));
      const when = start.toLocaleString("en-GB", { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
      write(widget, when, Font.systemFont(12), muted);
      // iOS keeps this one counting down by itself.
      const left = widget.addDate(start);
      left.applyRelativeStyle();
      left.font = Font.boldSystemFont(14);
      left.textColor = new Color("#ffffff");
      left.lineLimit = 1;
      left.minimumScaleFactor = 0.7;
      // Redraw at the start, so the widget moves on to the following race.
      widget.refreshAfterDate = new Date(Math.min(start.getTime() + 60000, now.getTime() + 3600000));
    } else {
      write(widget, `${latest} season over`, Font.boldSystemFont(16));
      write(widget, "Waiting for the new calendar", Font.systemFont(12), muted);
      widget.refreshAfterDate = new Date(now.getTime() + 6 * 3600000);
    }

    if (order) {
      widget.addSpacer();
      // The newest prediction can still be for the last race, so say which one it is.
      const upcoming = next && next.year === predicted.year && next.round === predicted.round;
      const label = upcoming ? "Predicted podium" : `${predicted.event.replace("Grand Prix", "GP")} prediction`;
      write(widget, label, Font.systemFont(11), muted);
      for (const row of order.slice(0, 3)) {
        const result = row.finished === null ? "" : `, finished ${row.finished}`;
        write(widget, `${row.predicted}  ${row.driver}${result}`, Font.semiboldSystemFont(13));
      }
    }
  } catch (error) {
    console.error(error);
    write(widget, "Formula Analyst", Font.boldSystemFont(16));
    const line = write(widget, "The race data didn't load. It will try again soon.", Font.systemFont(12), muted);
    line.lineLimit = 3;
    widget.refreshAfterDate = new Date(now.getTime() + 15 * 60000);
  }
  return widget;
}

const widget = await build(new Date());
if (config.runsInWidget) Script.setWidget(widget);
else await widget.presentSmall();
Script.complete();
