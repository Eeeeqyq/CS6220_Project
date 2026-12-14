import { Forest, buildFeatures } from "./model.js";
import { lineChart, scatterChart, tableView } from "./charts.js";

const $ = (id) => document.getElementById(id);
const S = { meta: null, forest: null, fl: null, cal: null, byOrigin: {}, routeIdx: new Map(),
  replayCache: new Map(), tab: "check", chip: "all" };

const AIRPORT_ORDER = ["BOS", "EWR", "JFK", "PHL"];
const DEFAULT_CARRIER = { BOS: "B6", EWR: "UA", JFK: "B6", PHL: "AA" };
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const PERIODS = { Morning: "5:00–10:59 AM", Afternoon: "11:00 AM–4:59 PM", Evening: "5:00–8:59 PM",
  Night: "9:00 PM–4:59 AM" };
// Example days for Replay (picked from the 2026 test data; the numbers shown are computed live)
const PRESETS = [
  { emoji: "📅", label: "Typical day", origin: "BOS", date: "2026-08-14",
    note: "A day close to the model's average results on the 2026 test set." },
  { emoji: "🎯", label: "The model did well", origin: "BOS", date: "2026-06-22",
    note: "Delays piled up in the afternoon and evening, the pattern the model knows best." },
  { emoji: "🚨", label: "Mass delays", origin: "BOS", date: "2026-01-19",
    note: "Most flights were late, including in the morning. The model cannot see same-day conditions such as weather, so it missed many of them." },
  { emoji: "😴", label: "Quiet day", origin: "EWR", date: "2026-01-13",
    note: "Hardly any flights were late, but the model still flagged most afternoon and evening flights: it judges the time of day, not the day's conditions." },
];
// Example flights for "Check a flight": each picks a real flight from the lookup table when the page loads
const CHECK_PRESETS = [
  { emoji: "☀️", label: "Early-morning flight", origin: "BOS", carrier: "B6", target: 600,
    desc: "The first departures of the day are the least likely to be late." },
  { emoji: "🌆", label: "Evening rush", origin: "EWR", carrier: "UA", target: 1800,
    desc: "Delays build up through the day, so evening flights carry more risk." },
  { emoji: "🎄", label: "Holiday getaway", origin: "JFK", carrier: "B6", target: 1500, date: "2026-12-23",
    dests: ["MCO", "FLL", "TPA", "PBI", "DJT"], desc: "A Florida flight in the Christmas travel window." },
];

// ---------- formatting ----------
function pct(v, d = 0) {
  const s = (v * 100).toFixed(d);
  if (v < 1 && Number(s) >= 100) return `>${(100 - 10 ** -d).toFixed(d)}%`; // never round 99.96% up to 100%
  if (v > 0 && Number(s) <= 0) return `<${(10 ** -d).toFixed(d)}%`;
  return `${s}%`;
}
const int = (v) => Math.round(v).toLocaleString("en-US");
const toMin = (hhmm) => Math.floor(hhmm / 100) * 60 + (hhmm % 100);
const fromMin = (m) => { const t = ((m % 1440) + 1440) % 1440; return Math.floor(t / 60) * 100 + (t % 60); };
function fmtTime(hhmm) {
  const h = Math.floor(hhmm / 100) % 24, m = hhmm % 100;
  return `${h % 12 === 0 ? 12 : h % 12}:${String(m).padStart(2, "0")} ${h < 12 ? "AM" : "PM"}`;
}
function fmtHour(h) {
  const v = ((Math.round(h) % 24) + 24) % 24;
  return v === 0 ? "12 AM" : v === 12 ? "12 PM" : v < 12 ? `${v} AM` : `${v - 12} PM`;
}
const fmtDuration = (min) => `${Math.floor(min / 60)}h ${String(Math.round(min % 60)).padStart(2, "0")}m`;
function fmtDate(iso) { const [y, m, d] = iso.split("-").map(Number); return `${MONTHS[m - 1]} ${d}, ${y}`; }
const fmtScore = (v) => (Math.floor(v * 1000) / 1000).toFixed(3); // round down: 0.4497 shows 0.449
const carrierName = (c) => S.meta.carriers[c] || c;
const city = (code) => S.meta.cities[code] || code;
const shortCity = (code) => city(code).split(",")[0].split("/")[0];
function periodOf(hour) {
  if (hour <= 4) return "Night";
  if (hour <= 10) return "Morning";
  if (hour <= 16) return "Afternoon";
  if (hour <= 20) return "Evening";
  return "Night";
}
function todayInRange() {
  const input = document.getElementById("f-date"), today = localISO();
  return today < input.min ? input.min : today > input.max ? input.max : today;
}
function localISO(d = new Date()) {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}
function option(select, value, text) {
  const o = document.createElement("option");
  o.value = value; o.textContent = text;
  select.appendChild(o);
  return o;
}

// ---------- score -> estimated chance ----------
// Share of 2026 test flights with a similar score that were actually late (linear between bins).
function makeCalibration(meta) {
  const pts = meta.calibration.map((c) => [(c.lo + c.hi) / 2, c.late_rate]);
  return (score) => {
    if (score <= pts[0][0]) return pts[0][1];
    for (let i = 1; i < pts.length; i++) {
      if (score <= pts[i][0]) {
        const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
        return y0 + ((y1 - y0) * (score - x0)) / (x1 - x0);
      }
    }
    return pts[pts.length - 1][1];
  };
}
function percentileOf(score) {
  const q = S.meta.test_score_percentiles; // 101 values: 0th..100th percentile
  if (score <= q[0]) return 0;
  if (score >= q[100]) return 1;
  for (let i = 1; i <= 100; i++) {
    if (score <= q[i]) return (i - 1 + (q[i] > q[i - 1] ? (score - q[i - 1]) / (q[i] - q[i - 1]) : 0)) / 100;
  }
  return 1;
}

// ---------- loading ----------
async function getJSON(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}
async function loadModelBuffer(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  const buf = await r.arrayBuffer();
  const b = new Uint8Array(buf, 0, 2);
  if (b[0] !== 0x1f || b[1] !== 0x8b) return buf; // already decompressed by the server
  const stream = new Blob([buf]).stream().pipeThrough(new DecompressionStream("gzip"));
  return new Response(stream).arrayBuffer();
}

// ---------- tabs ----------
const TABS = ["check", "replay", "about"];
function selectTab(name, updateHash = true) {
  S.tab = name;
  for (const t of TABS) {
    const tab = $(`tab-${t}`);
    tab.setAttribute("aria-selected", String(t === name));
    tab.tabIndex = t === name ? 0 : -1;
    $(`panel-${t}`).hidden = t !== name;
  }
  if (updateHash) history.replaceState(null, "", `#${name}`);
  renderVisible();
}
function setupTabs() {
  TABS.forEach((t, i) => {
    const tab = $(`tab-${t}`);
    tab.addEventListener("click", () => selectTab(t));
    tab.addEventListener("keydown", (e) => {
      let next;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") next = TABS[(i + (e.key === "ArrowRight" ? 1 : TABS.length - 1)) % TABS.length];
      else if (e.key === "Home") next = TABS[0];
      else if (e.key === "End") next = TABS[TABS.length - 1];
      else return;
      e.preventDefault();
      selectTab(next);
      $(`tab-${next}`).focus();
    });
  });
}
function renderVisible() {
  if (!S.meta) return;
  if (S.tab === "check" && S.forest) updateCheck();
  if (S.tab === "replay") renderReplay();
}

// =====================================================================
// Check a flight
// =====================================================================
function setupCheck() {
  const F = S.fl.flights, R = S.fl.routes;
  for (let i = 0; i < F.carrier.length; i++) {
    if (!F.active[i]) continue;
    ((S.byOrigin[F.origin[i]] ??= {})[F.carrier[i]] ??= []).push(i);
  }
  for (let i = 0; i < R.carrier.length; i++) S.routeIdx.set(`${R.carrier[i]}|${R.origin[i]}|${R.dest[i]}`, i);

  const originSel = $("f-origin");
  for (const a of AIRPORT_ORDER) option(originSel, a, `${S.meta.airports[a]} (${a})`);
  $("f-date").value = todayInRange();

  originSel.addEventListener("change", () => { fillCarriers(); });
  $("f-carrier").addEventListener("change", () => { $("f-search").value = ""; fillFlights(); });
  $("f-search").addEventListener("input", () => fillFlights(true));
  $("f-flight").addEventListener("change", () => { setScheduleFromFlight(); updateCheck(); });
  $("f-date").addEventListener("change", () => { markCheckPreset(null); updateCheck(); });
  $("f-dep").addEventListener("input", () => { markCheckPreset(null); updateCheck(); });
  $("check-form").addEventListener("submit", (e) => e.preventDefault());
  for (const id of ["f-origin", "f-carrier", "f-search", "f-flight"]) {
    $(id).addEventListener(id === "f-search" ? "input" : "change", () => markCheckPreset(null));
  }
  setupCheckPresets();
  fillCarriers();
  if (CHECK_PRESETS[0].flight != null) applyCheckPreset(CHECK_PRESETS[0], false);
}

function presetCard(p, meta) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "preset";
  b.setAttribute("aria-pressed", "false");
  for (const [cls, text] of [["emoji", p.emoji], ["name", p.label], ["meta", meta], ["desc", p.desc ?? p.note]]) {
    if (!text) continue;
    const span = document.createElement("span");
    span.className = cls;
    span.textContent = text;
    if (cls === "emoji") span.setAttribute("aria-hidden", "true");
    b.appendChild(span);
  }
  return b;
}

function setupCheckPresets() {
  const F = S.fl.flights, box = $("c-presets");
  for (const p of CHECK_PRESETS) {
    // The active flight with plenty of history whose usual departure is closest to the target time
    const list = (S.byOrigin[p.origin]?.[p.carrier] || [])
      .filter((i) => F.count[i] >= 100 && (!p.dests || p.dests.includes(F.dest[i])));
    if (!list.length) continue;
    p.flight = list.reduce((best, i) => (Math.abs(toMin(F.dep[i]) - toMin(p.target)) <
      Math.abs(toMin(F.dep[best]) - toMin(p.target)) ? i : best), list[0]);
    const i = p.flight;
    p.button = presetCard(p, `${p.carrier} ${F.number[i]} · ${p.origin} → ${F.dest[i]} · ${fmtTime(F.dep[i])}`);
    p.button.addEventListener("click", () => applyCheckPreset(p, true));
    box.appendChild(p.button);
  }
}

function applyCheckPreset(p, fromClick) {
  $("f-origin").value = p.origin;
  fillCarriers();
  $("f-carrier").value = p.carrier;
  $("f-search").value = "";
  fillFlights();
  $("f-flight").value = String(p.flight);
  setScheduleFromFlight();
  if (p.date) $("f-date").value = p.date;
  else if (fromClick) $("f-date").value = todayInRange(); // examples without a date use today
  markCheckPreset(p);
  updateCheck();
}

function markCheckPreset(active) {
  for (const p of CHECK_PRESETS) p.button?.setAttribute("aria-pressed", String(p === active));
}

function fillCarriers() {
  const origin = $("f-origin").value;
  const sel = $("f-carrier");
  sel.replaceChildren();
  const carriers = Object.keys(S.byOrigin[origin] || {})
    .sort((a, b) => carrierName(a).localeCompare(carrierName(b)));
  for (const c of carriers) {
    const n = S.byOrigin[origin][c].length;
    option(sel, c, `${carrierName(c)} (${c}) · ${n} flight${n === 1 ? "" : "s"}`);
  }
  sel.value = carriers.includes(DEFAULT_CARRIER[origin]) ? DEFAULT_CARRIER[origin] : carriers[0];
  $("f-search").value = "";
  fillFlights();
}

function fillFlights(keepSelection = false) {
  const F = S.fl.flights;
  const origin = $("f-origin").value, carrier = $("f-carrier").value;
  const sel = $("f-flight");
  const previous = sel.value;
  let q = $("f-search").value.trim().toLowerCase();
  if (q.startsWith(carrier.toLowerCase())) q = q.slice(carrier.length).trim(); // "B6 1234" -> "1234"
  const list = (S.byOrigin[origin]?.[carrier] || []).slice().sort((a, b) => F.number[a] - F.number[b] || F.dep[a] - F.dep[b]);
  sel.replaceChildren();
  for (const i of list) {
    const text = `${carrier} ${F.number[i]} → ${shortCity(F.dest[i])} (${F.dest[i]}) · ${fmtTime(F.dep[i])}`;
    const numeric = /^\d+$/.test(q); // a number matches flight numbers that start with it
    if (q && (numeric ? !String(F.number[i]).startsWith(q) : !text.toLowerCase().includes(q))) continue;
    option(sel, i, text);
  }
  if (!sel.options.length) {
    const o = option(sel, "", "No matching flights");
    o.disabled = true;
    clearCheck("No flight matches your search. Clear the filter to see every flight.");
    return;
  }
  const stillThere = keepSelection && [...sel.options].some((o) => o.value === previous);
  sel.value = stillThere ? previous : sel.options[0].value;
  if (!stillThere) setScheduleFromFlight();
  updateCheck();
}

function clearCheck(message) {
  $("r-chance").textContent = "–";
  $("r-chance").className = "big-number";
  $("r-unit").textContent = "";
  $("r-compare").textContent = message;
  $("r-compare").className = "level";
  $("r-bar").style.width = "0";
  $("r-pct-label").textContent = "";
  $("r-flag").textContent = "";
  $("r-date-note").hidden = true;
  $("r-history").replaceChildren();
  $("whatif-chart").replaceChildren();
  $("whatif-table").replaceChildren();
  $("f-schedule").textContent = "";
  announce(message);
}

let lastAnnounced = "";
function announce(text) { // screen readers hear a new result once, not on every resize
  if (text === lastAnnounced) return;
  lastAnnounced = text;
  $("r-live").textContent = text;
}

function setScheduleFromFlight() {
  const i = Number($("f-flight").value);
  if (Number.isNaN(i) || $("f-flight").value === "") return;
  $("f-dep").value = String(toMin(S.fl.flights.dep[i]));
}

function flightInput(i, date, dep) {
  const F = S.fl.flights, R = S.fl.routes;
  const r = S.routeIdx.get(`${F.carrier[i]}|${F.origin[i]}|${F.dest[i]}`);
  const arr = fromMin(toMin(F.arr[i]) + toMin(dep) - toMin(F.dep[i])); // arrival moves with departure
  return { origin: F.origin[i], dest: F.dest[i], carrier: F.carrier[i], date, dep, arr,
    elapsed: F.elapsed[i], distance: F.distance[i], flDelays: F.delays[i], flCount: F.count[i],
    routeDelays: r == null ? 0 : R.delays[r], routeCount: r == null ? 0 : R.count[r] };
}

function scoreOf(input) {
  return S.forest.predict(buildFeatures(input, S.meta));
}

function updateCheck() {
  if (!S.forest) return;
  const i = Number($("f-flight").value);
  const date = $("f-date").value;
  const depValue = $("f-dep").value;
  if (Number.isNaN(i) || $("f-flight").value === "" || depValue === "") return;
  const dateInput = $("f-date");
  if (!date || date < dateInput.min || date > dateInput.max) {
    clearCheck(`Pick a date between ${fmtDate(dateInput.min)} and ${fmtDate(dateInput.max)}.`);
    return;
  }
  const F = S.fl.flights, m = S.meta.test_metrics;
  const dep = fromMin(Number(depValue));
  $("f-dep-value").textContent = fmtTime(dep);
  const input = flightInput(i, date, dep);
  const score = scoreOf(input);
  const chance = S.cal(score);
  const ratio = chance / m.late_rate;

  // Level: lower / about / higher than the average flight (color always comes with these words)
  const level = ratio < 0.75 ? "low" : ratio <= 1.25 ? "mid" : "high";
  const words = { low: "Lower risk than the average flight", mid: "About the same risk as the average flight",
    high: "Higher risk than the average flight" }[level];
  $("r-chance").textContent = pct(chance);
  $("r-chance").className = `big-number ${level}`;
  const [yy, mm, dd] = date.split("-").map(Number);
  const weekday = WEEKDAYS[new Date(Date.UTC(yy, mm - 1, dd)).getUTCDay()].slice(0, 3);
  $("r-unit").textContent = `${carrierName(input.carrier)} ${F.number[i]} to ${shortCity(input.dest)} · ${weekday}, ${MONTHS[mm - 1]} ${dd} · ${fmtTime(dep)}`;
  $("r-compare").textContent = `${words}: ${pct(m.late_rate)} of all 2026 test flights arrived 15+ minutes late.`;
  $("r-compare").className = `level ${level}`;
  const BAR_MAX = 0.6;
  $("r-bar").style.width = `${Math.min(100, (chance / BAR_MAX) * 100)}%`;
  $("r-bar").className = `bar-fill ${level}`;
  $("r-bar-avg").style.left = `calc(${(m.late_rate / BAR_MAX) * 100}% - 1px)`;
  $("r-bar-avg-label").style.left = `${(m.late_rate / BAR_MAX) * 100}%`;
  $("r-bar-avg-label").textContent = `average ${pct(m.late_rate)}`;
  const p = percentileOf(score);
  $("r-pct-label").textContent = `Riskier than ${Math.round(p * 100)}% of 2026 test flights.`;
  const flagged = score >= S.meta.threshold;
  $("r-flag").textContent = flagged
    ? `Model's yes/no call: flagged (score ${fmtScore(score)} ≥ ${S.meta.threshold}). It flags ${pct(m.flagged_rate)} of flights to catch most delays, so a flag alone is common.`
    : `Model's yes/no call: not flagged (score ${fmtScore(score)} < ${S.meta.threshold}). Only ${pct(1 - m.flagged_rate)} of flights stay unflagged.`;

  announce(`Estimated chance of arriving 15 or more minutes late: ${pct(chance)}. ${words}`);
  $("f-schedule").textContent = `Arrives ${fmtTime(input.arr)} local · ${fmtDuration(input.elapsed)} scheduled · ${int(input.distance)} miles`;

  // Date context
  const note = $("r-date-note");
  note.replaceChildren();
  note.hidden = true;
  if (date >= "2026-01-01" && date <= "2026-08-31") {
    note.append("This date is in our 2026 test period. The score here uses this flight's full history through August 2026, so it can differ from the model's real prediction for that day. ");
    const b = document.createElement("button");
    b.type = "button"; b.className = "linklike";
    b.textContent = "See what actually happened in Replay";
    b.addEventListener("click", () => { $("p-origin").value = input.origin; $("p-date").value = date; selectTab("replay"); $("p-origin").focus(); });
    note.append(b);
    note.hidden = false;
  } else if (date < "2026-01-01") {
    note.textContent = "This date falls inside the period the model was trained on (2024–2025), so this is not a fair test of the model.";
    note.hidden = false;
  }

  // History and inputs
  const dl = $("r-history");
  dl.replaceChildren();
  const add = (k, v) => {
    const dt = document.createElement("dt"); dt.textContent = k;
    const dd = document.createElement("dd"); dd.textContent = v;
    dl.append(dt, dd);
  };
  const flRate = input.flCount ? input.flDelays / input.flCount : 0;
  const rRate = input.routeCount ? input.routeDelays / input.routeCount : 0;
  add("This flight", `${int(input.flDelays)} of ${int(input.flCount)} flights in our data arrived late (${pct(flRate)})` +
    (input.flCount < 10 ? ". Very few flights, so this says little." : ""));
  add(`${carrierName(input.carrier)} on this route`, `${int(input.routeDelays)} of ${int(input.routeCount)} flights in our data arrived late (${pct(rRate)})`);
  const depHour = Math.floor(dep / 100);
  add("Departure", `${fmtTime(dep)}, ${periodOf(depHour).toLowerCase()} (${PERIODS[periodOf(depHour)]})`);
  const [y, mo, d] = date.split("-").map(Number);
  const holiday = S.meta.holidays.some(([s, e]) => date >= s && date <= e);
  add("Day", `${WEEKDAYS[new Date(Date.UTC(y, mo - 1, d)).getUTCDay()]}, ${fmtDate(date)}${holiday ? " (holiday travel period)" : ""}`);
  add("History period", S.fl.range);

  renderWhatIf(i, date, dep, chance);
}

function renderWhatIf(i, date, dep, chance) {
  const depHour = Math.floor(dep / 100), depMin = dep % 100;
  const start = Math.min(5, depHour);
  const rows = [];
  for (let h = start; h <= 23; h++) {
    const d = h * 100 + depMin;
    const score = scoreOf(flightInput(i, date, d));
    rows.push({ x: h + depMin / 60, y: S.cal(score), dep: d, flagged: score >= S.meta.threshold });
  }
  const ymax = Math.max(0.7, Math.ceil(Math.max(...rows.map((r) => r.y)) * 10) / 10);
  const avg = S.meta.test_metrics.late_rate;
  lineChart($("whatif-chart"), {
    height: 250,
    ariaLabel: `Estimated chance of a 15+ minute delay for this flight at each departure hour, from ${pct(Math.min(...rows.map((r) => r.y)))} to ${pct(Math.max(...rows.map((r) => r.y)))}.`,
    series: [{ name: "estimated chance", color: "--model", points: rows }],
    xDomain: [start, 23 + depMin / 60 + 0.3], yDomain: [0, ymax],
    xTicks: [6, 9, 12, 15, 18, 21].filter((t) => t >= start), yTicks: [0, 0.2, 0.4, 0.6].filter((t) => t <= ymax),
    xFormat: fmtHour, yFormat: (v) => pct(v),
    refLines: [{ y: avg, label: `Average 2026 flight · ${pct(avg)}` }],
    highlight: { x: depHour + depMin / 60, y: chance, color: "--model", label: "This flight" },
    tipTitle: (x, k) => `Departs ${fmtTime(rows[k].dep)}`,
  });
  tableView($("whatif-table"), [
    { label: "Scheduled departure", value: (r) => fmtTime(r.dep) },
    { label: "Estimated chance", value: (r) => pct(r.y), num: true },
    { label: "Model's call", value: (r) => (r.flagged ? "Flagged" : "Not flagged") },
  ], rows);
}

// =====================================================================
// Replay 2026
// =====================================================================
function setupReplay() {
  const sel = $("p-origin");
  for (const a of AIRPORT_ORDER) option(sel, a, `${S.meta.airports[a]} (${a})`);
  sel.value = PRESETS[0].origin;
  $("p-date").value = PRESETS[0].date;
  sel.addEventListener("change", renderReplay);
  $("p-date").addEventListener("change", renderReplay);
  const box = $("p-presets");
  for (const p of PRESETS) {
    const b = presetCard(p, `${p.origin} · ${fmtDate(p.date).replace(", 2026", "")}`);
    b.addEventListener("click", () => { sel.value = p.origin; $("p-date").value = p.date; renderReplay(); });
    p.button = b;
    box.appendChild(b);
  }
  const legend = (host, items) => {
    for (const it of items) {
      const s = document.createElement("span");
      const sw = document.createElement("i");
      sw.className = it.cls;
      if (it.color) sw.style.background = `var(${it.color})`;
      s.append(sw, it.text);
      host.appendChild(s);
    }
  };
  legend($("p-scatter-legend"), [
    { cls: "swatch-dot", color: "--late", text: "Arrived 15+ min late" },
    { cls: "swatch-ring", text: "On time (or under 15 min late)" },
    { cls: "swatch-ref", text: "Flag line (score 0.45)" },
  ]);
  legend($("p-month-legend"), [
    { cls: "swatch-line", color: "--late", text: "Share of flights actually late" },
    { cls: "swatch-line", color: "--model", text: "Model's average estimate" },
  ]);
}

async function loadReplay(month, origin) {
  const key = `2026-${String(month).padStart(2, "0")}_${origin}`;
  if (!S.replayCache.has(key)) {
    const request = getJSON(`data/replay/${key}.json`).then((d) => {
      d.est = d.prob.map((p) => S.cal(p / 10000));
      return d;
    });
    request.catch(() => S.replayCache.delete(key)); // let the next attempt try again
    S.replayCache.set(key, request);
  }
  return S.replayCache.get(key);
}

function dayStats(d, idx) {
  let late = 0, flagged = 0, tp = 0, est = 0;
  for (const i of idx) {
    const f = d.flag[i] === 1;
    late += d.late[i]; flagged += f; tp += f && d.late[i]; est += d.est[i];
  }
  return { n: idx.length, late, flagged, tp, est: idx.length ? est / idx.length : null };
}

function showNote(text) {
  const n = $("p-note");
  n.textContent = text || "";
  n.hidden = !text;
}

let replayToken = 0;
async function renderReplay() {
  const origin = $("p-origin").value;
  const date = $("p-date").value;
  const token = ++replayToken;
  if (!date) return; // still typing
  if (date < "2026-01-01" || date > "2026-08-31") {
    showNote("Pick a date from January 1 to August 31, 2026.");
    return;
  }
  const [, month, day] = date.split("-").map(Number);
  const panel = $("panel-replay");
  panel.classList.add("loading");
  let d;
  try {
    d = await loadReplay(month, origin);
  } catch (err) {
    if (token !== replayToken) return; // a newer request has taken over
    panel.classList.remove("loading");
    for (const id of ["p-tiles", "p-scatter", "p-month", "p-month-table", "p-chips", "p-table"]) $(id).replaceChildren();
    for (const p of PRESETS) p.button.setAttribute("aria-pressed", "false");
    showNote(`Could not load the flights for this month (${err.message}). Please try again.`);
    return;
  }
  if (token !== replayToken) return;
  panel.classList.remove("loading");

  const preset = PRESETS.find((p) => p.origin === origin && p.date === date);
  for (const p of PRESETS) p.button.setAttribute("aria-pressed", String(p === preset));
  showNote(null);

  const idx = [];
  d.day.forEach((v, i) => { if (v === day) idx.push(i); });
  const st = dayStats(d, idx);
  const label = `${S.meta.airports[origin]} (${origin}) · ${fmtDate(date)}`;
  $("p-scatter-title").textContent = `Every Departure from ${label}`;
  renderTiles($("p-tiles"), [
    ["Flights", int(st.n), "completed departures"],
    ["Arrived 15+ min late", st.n ? pct(st.late / st.n) : "–", `${int(st.late)} flights`],
    ["Model's estimate", st.est == null ? "–" : pct(st.est), "average for these flights"],
    ["Flagged by the model", st.n ? pct(st.flagged / st.n) : "–", `${int(st.flagged)} flights`],
    ["Late flights caught", st.late ? pct(st.tp / st.late) : "–", `${int(st.tp)} of ${int(st.late)}`],
    ["Flags that were right", st.flagged ? pct(st.tp / st.flagged) : "–", `${int(st.tp)} of ${int(st.flagged)}`],
  ]);

  // Scatter
  const pts = idx.map((i) => ({ i, x: Math.floor(d.dep[i] / 100) + (d.dep[i] % 100) / 60, y: d.est[i],
    group: d.late[i] ? "late" : "ontime" }));
  const xmin = Math.min(5, ...pts.map((p) => Math.floor(p.x)));
  const thrChance = S.cal(S.meta.threshold);
  scatterChart($("p-scatter"), {
    height: 300,
    ariaLabel: `Scatter of ${st.n} departures by scheduled time and estimated chance of delay; ${st.late} arrived late.`,
    points: pts, drawOrder: ["ontime", "late"],
    groups: { late: { name: "Arrived 15+ min late", color: "--late" }, ontime: { name: "On time", color: "--ontime", hollow: true } },
    xDomain: [xmin, 24], yDomain: [0, 0.7],
    xTicks: [6, 9, 12, 15, 18, 21].filter((t) => t > xmin), yTicks: [0, 0.2, 0.4, 0.6],
    xFormat: fmtHour, yFormat: (v) => pct(v),
    refLines: [{ y: thrChance, label: "Flagged above this line" }],
    tooltip: (p) => tipFor(d, p.i),
  });

  // Month chart
  const daysInMonth = new Date(Date.UTC(2026, month, 0)).getUTCDate();
  const byDay = Array.from({ length: daysInMonth }, () => []);
  d.day.forEach((v, i) => byDay[v - 1].push(i));
  const daily = byDay.map((ix, k) => ({ day: k + 1, ...dayStats(d, ix) }));
  $("p-month-title").textContent = `Day by Day: ${S.meta.airports[origin]} (${origin}), ${MONTHS[month - 1]} 2026`;
  lineChart($("p-month"), {
    height: 230,
    ariaLabel: `Daily share of flights late versus the model's average estimate, ${MONTHS[month - 1]} 2026.`,
    series: [
      { name: "actually late", color: "--late", points: daily.map((r) => ({ x: r.day, y: r.n ? r.late / r.n : null })) },
      { name: "model's average estimate", color: "--model", points: daily.map((r) => ({ x: r.day, y: r.est })) },
    ],
    xDomain: [1, daysInMonth], yDomain: [0, 1],
    xTicks: [1, 8, 15, 22, 29].filter((t) => t <= daysInMonth), yTicks: [0, 0.25, 0.5, 0.75, 1],
    xFormat: (t) => `${MONTHS[month - 1]} ${t}`, yFormat: (v) => pct(v),
    selectedX: day,
    tipTitle: (x, k) => `${MONTHS[month - 1]} ${x} · ${int(daily[k].n)} flights`,
    onSelect: (x) => { $("p-date").value = `2026-${String(month).padStart(2, "0")}-${String(x).padStart(2, "0")}`; renderReplay(); },
  });
  tableView($("p-month-table"), [
    { label: "Date", value: (r) => `${MONTHS[month - 1]} ${r.day}` },
    { label: "Flights", value: (r) => int(r.n), num: true },
    { label: "Actually late", value: (r) => (r.n ? pct(r.late / r.n) : "–"), num: true },
    { label: "Model's average estimate", value: (r) => (r.est == null ? "–" : pct(r.est)), num: true },
    { label: "Flagged", value: (r) => (r.n ? pct(r.flagged / r.n) : "–"), num: true },
    { label: "Late flights caught", value: (r) => (r.late ? pct(r.tp / r.late) : "–"), num: true },
  ], daily);

  renderFlightTable(d, idx, st);
}

function outcomeText(d, i) {
  const delay = d.delay[i];
  if (d.late[i]) return `${delay} min late`;
  if (delay == null || delay === 0) return "On time";
  if (delay < 0) return `On time (${-delay} min early)`;
  return `${delay} min late (under 15)`;
}

function tipFor(d, i) {
  const flagged = d.flag[i] === 1;
  const rows = [
    { value: pct(d.est[i]), label: `estimated chance (score ${fmtScore(d.prob[i] / 10000)})`, key: "--model" },
    { value: flagged ? "Flagged" : "Not flagged", label: "model's call" },
    { value: outcomeText(d, i), label: d.late[i] && d.cause[i] >= 0 ? `main cause: ${S.meta.causes[d.cause[i]].toLowerCase()}` : "",
      key: d.late[i] ? "--late" : "--ontime", keyShape: "dot" },
  ];
  return { title: `${d.carrier[i]} ${d.number[i]} → ${city(d.dest[i])} · ${fmtTime(d.dep[i])}`, rows };
}

function renderTiles(host, tiles) {
  host.replaceChildren();
  for (const [label, value, sub] of tiles) {
    const t = document.createElement("div");
    t.className = "tile";
    const l = document.createElement("div"); l.className = "t-label"; l.textContent = label;
    const v = document.createElement("div"); v.className = "t-value"; v.textContent = value;
    const s = document.createElement("div"); s.className = "t-sub"; s.textContent = sub;
    t.append(l, v, s);
    host.appendChild(t);
  }
}

function renderFlightTable(d, idx, st) {
  const filters = {
    all: ["All", () => true],
    flagged: ["Flagged", (i) => d.flag[i] === 1],
    late: ["Late", (i) => d.late[i] === 1],
    missed: ["Missed delays", (i) => d.late[i] === 1 && d.flag[i] === 0],
    false: ["False alarms", (i) => d.late[i] === 0 && d.flag[i] === 1],
  };
  const chips = $("p-chips");
  chips.replaceChildren();
  for (const [key, [name, fn]] of Object.entries(filters)) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = `${name} (${idx.filter(fn).length})`;
    b.setAttribute("aria-pressed", String(S.chip === key));
    b.addEventListener("click", () => { S.chip = key; renderFlightTable(d, idx, st); });
    chips.appendChild(b);
  }
  const rows = idx.filter(filters[S.chip][1]);
  const host = $("p-table");
  host.replaceChildren();
  if (!rows.length) {
    const p = document.createElement("p"); p.className = "sub"; p.textContent = "No flights in this group.";
    host.appendChild(p);
    return;
  }
  const table = document.createElement("table");
  const head = table.createTHead().insertRow();
  const cols = [["Departs"], ["Flight"], ["To"], ["Estimated chance"], ["Model's call"], ["What happened"], ["Main cause"]];
  for (const [c] of cols) { const th = document.createElement("th"); th.textContent = c; head.appendChild(th); }
  const body = table.createTBody();
  for (const i of rows) {
    const tr = body.insertRow();
    tr.insertCell().textContent = fmtTime(d.dep[i]);
    tr.insertCell().textContent = `${carrierName(d.carrier[i])} ${d.number[i]}`;
    const to = tr.insertCell();
    to.className = "wrap";
    to.textContent = `${city(d.dest[i])} (${d.dest[i]})`;
    const c = tr.insertCell();
    const bar = document.createElement("span"); bar.className = "bar";
    bar.style.width = `${Math.round((d.est[i] / 0.7) * 60)}px`;
    c.append(bar, pct(d.est[i]));
    tr.insertCell().textContent = d.flag[i] === 1 ? "Flagged" : "Not flagged";
    const o = tr.insertCell();
    const mk = document.createElement("span");
    mk.className = d.late[i] ? "mark" : "mark hollow";
    if (d.late[i]) mk.style.background = "var(--late)";
    o.append(mk, outcomeText(d, i));
    tr.insertCell().textContent = d.late[i] && d.cause[i] >= 0 ? S.meta.causes[d.cause[i]] : "";
  }
  host.appendChild(table);
}

// =====================================================================
// About
// =====================================================================
function renderAbout() {
  const m = S.meta.test_metrics;
  renderTiles($("a-tiles"), [
    ["Late flights caught (recall)", pct(m.recall, 1), "share of late arrivals the model flagged"],
    ["Flags that were right (precision)", pct(m.precision, 1), "share of flagged flights that were late"],
    ["F1-score", m.f1.toFixed(3), "at threshold 0.45"],
    ["ROC AUC", m.roc_auc.toFixed(3), "0.5 = guessing, 1 = perfect ranking"],
    ["Flights tested", int(m.flights), `Jan–Aug 2026 · ${pct(m.late_rate, 1)} arrived late`],
  ]);
  const c = S.meta.calibration.find((b) => Math.abs(b.lo - 0.6) < 1e-9) || S.meta.calibration[0];
  $("a-calib-example").textContent = `For example, among 2026 test flights scored ${c.lo.toFixed(2)}–${c.hi.toFixed(2)}, ${pct(c.late_rate, 1)} arrived 15+ minutes late.`;
  $("a-flag-stats").textContent = `it flags ${pct(m.flagged_rate)} of flights, catches ${pct(m.recall)} of late arrivals, and is right ${pct(m.precision)} of the time when it flags one.`;
  const groups = S.meta.test_groups.departure_period;
  tableView($("a-period"), [
    { label: "Departure period", value: (r) => `${r.group} (${PERIODS[r.group]})`, wrap: true },
    { label: "Flights", value: (r) => int(r.flights), num: true },
    { label: "Arrived late", value: (r) => pct(r.late_rate, 1), num: true },
    { label: "Flagged", value: (r) => pct((r.tp + r.fp) / r.flights, 1), num: true },
    { label: "Late flights caught", value: (r) => pct(r.recall, 1), num: true },
    { label: "Flags that were right", value: (r) => pct(r.precision, 1), num: true },
    { label: "ROC AUC", value: (r) => r.roc_auc.toFixed(3), num: true },
  ], groups);
}

// =====================================================================
async function init() {
  setupTabs();
  const status = $("load-status");
  try {
    const modelPromise = loadModelBuffer("data/model.bin.gz");
    const [meta, fl] = await Promise.all([getJSON("data/model.json"), getJSON("data/flights.json")]);
    S.meta = meta; S.fl = fl; S.cal = makeCalibration(meta);
    renderAbout();
    setupReplay();
    S.forest = new Forest(meta, await modelPromise);
    setupCheck();
    status.hidden = true;
  } catch (err) {
    console.error(err);
    status.textContent = `Sorry, the demo could not load its data (${err.message}). Please refresh the page.`;
    status.classList.add("error");
    return;
  }
  const fromHash = location.hash.replace("#", "");
  selectTab(TABS.includes(fromHash) ? fromHash : "check", false);
  window.addEventListener("hashchange", () => {
    const h = location.hash.replace("#", "");
    if (TABS.includes(h) && h !== S.tab) selectTab(h, false);
  });
  requestAnimationFrame(() => requestAnimationFrame(() => document.documentElement.classList.remove("preload")));
  let t;
  window.addEventListener("resize", () => { clearTimeout(t); t = setTimeout(renderVisible, 150); });
}

init();
