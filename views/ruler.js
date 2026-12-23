const SETTLE = 300; // Wait for the ruler to rest, so passing a race doesn't load it.

// Streamlit calls this again on every rerun, on the same elements.
export default function ({ data, parentElement, setStateValue }) {
  const strip = parentElement.querySelector(".strip");
  strip.send = (value) => setStateValue("value", value);
  const season = JSON.stringify(data.stops);
  if (strip.season === season) return;
  strip.season = season;
  strip.watcher?.disconnect();

  const { stops } = data;
  const step = data.compact ? 64 : 44;
  const ruler = parentElement.querySelector(".ruler");
  ruler.classList.toggle("compact", data.compact);
  ruler.style.setProperty("--tick", `${step}px`);
  ruler.querySelector(".caption").textContent = data.name;
  strip.setAttribute("aria-label", data.name);
  const round = parentElement.querySelector(".round");
  const name = parentElement.querySelector(".name");
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const clamp = (index) => Math.max(0, Math.min(stops.length - 1, index));
  let shown = clamp(stops.findIndex((stop) => stop.value === data.value));
  let sent = shown;
  let target = shown;
  let held = false;
  let drag = null;
  let moved = false;
  let timer = 0;

  strip.replaceChildren(
    ...stops.map((stop) => {
      const tick = document.createElement("div");
      tick.className = "tick";
      tick.textContent = stop.tick;
      return tick;
    }),
  );
  strip.setAttribute("aria-valuemin", 1);
  strip.setAttribute("aria-valuemax", stops.length);

  function show(index) {
    strip.children[shown].classList.remove("on");
    strip.children[index].classList.add("on");
    shown = index;
    const stop = stops[index];
    round.textContent = stop.tick;
    name.textContent = stop.label;
    strip.parentElement.style.setProperty("--marker", stop.color);
    strip.setAttribute("aria-valuenow", index + 1);
    strip.setAttribute("aria-valuetext", stop.spoken);
  }

  function settle() {
    clearTimeout(timer);
    timer = setTimeout(() => {
      if (held || !strip.isConnected) return;
      target = shown;
      if (shown === sent) return;
      sent = shown;
      strip.send(stops[shown].value);
    }, SETTLE);
  }

  function go(index) {
    target = clamp(index);
    strip.scrollTo({ left: target * step, behavior: calm.matches ? "auto" : "smooth" });
  }

  strip.onscroll = () => {
    const index = clamp(Math.round(strip.scrollLeft / step));
    if (index !== shown) show(index);
    settle();
  };
  strip.onkeydown = (event) => {
    const to = {
      ArrowLeft: target - 1,
      ArrowDown: target - 1,
      ArrowRight: target + 1,
      ArrowUp: target + 1,
      Home: 0,
      End: stops.length - 1,
    }[event.key];
    if (to === undefined || event.metaKey || event.ctrlKey || event.altKey) return;
    event.preventDefault();
    go(to);
  };

  // Touch already scrolls the strip; a mouse has to be given the same drag.
  strip.onpointerdown = (event) => {
    moved = false;
    if (event.pointerType !== "mouse" || event.button !== 0) return;
    held = true;
    drag = { x: event.clientX, left: strip.scrollLeft };
    strip.setPointerCapture(event.pointerId);
  };
  strip.onpointermove = (event) => {
    if (!drag) return;
    const distance = event.clientX - drag.x;
    if (!moved && Math.abs(distance) < 5) return;
    moved = true;
    strip.classList.add("dragging");
    strip.scrollLeft = drag.left - distance;
  };
  strip.onlostpointercapture = () => {
    if (!drag) return;
    held = false;
    drag = null;
    if (moved) go(shown);
    strip.classList.remove("dragging");
    settle();
  };
  strip.ontouchstart = () => (held = true);
  strip.ontouchend = strip.ontouchcancel = () => {
    held = false;
    settle();
  };
  strip.onclick = (event) => {
    if (moved) return;
    const box = strip.getBoundingClientRect();
    const fromCentre = event.clientX - box.left - box.width / 2;
    go(Math.round((strip.scrollLeft + fromCentre) / step));
  };

  show(shown);
  // The strip has no width until it is laid out, and turning a phone changes it.
  strip.watcher = new ResizeObserver(() => (strip.scrollLeft = target * step));
  strip.watcher.observe(strip);
}
