// Small SVG chart helpers (no libraries). Colors come from CSS custom properties, so the
// charts follow the page's light/dark theme. Text is always set with textContent.

const NS = "http://www.w3.org/2000/svg";

function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function scale(d0, d1, r0, r1) {
  return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
}

function frame(host, opts) {
  host.replaceChildren();
  host.classList.add("chart");
  const width = Math.max(280, host.clientWidth || 600);
  const height = opts.height || 260;
  const m = { top: 14, right: 18, bottom: 30, left: 44, ...(opts.margin || {}) };
  const svg = el("svg", { width, height, viewBox: `0 0 ${width} ${height}`, role: opts.interactive ? "group" : "img",
    "aria-label": opts.ariaLabel || "" }, host);
  const x = scale(opts.xDomain[0], opts.xDomain[1], m.left, width - m.right);
  const y = scale(opts.yDomain[0], opts.yDomain[1], height - m.bottom, m.top);

  // Recessive grid + axis labels
  const grid = el("g", { class: "grid" }, svg);
  for (const t of opts.yTicks) {
    el("line", { x1: m.left, x2: width - m.right, y1: y(t), y2: y(t) }, grid);
    const label = el("text", { x: m.left - 8, y: y(t), class: "tick", "text-anchor": "end",
      "dominant-baseline": "middle" }, grid);
    label.textContent = opts.yFormat(t);
  }
  el("line", { x1: m.left, x2: width - m.right, y1: height - m.bottom, y2: height - m.bottom,
    class: "baseline" }, grid);
  for (const t of opts.xTicks) {
    const label = el("text", { x: x(t), y: height - m.bottom + 18, class: "tick",
      "text-anchor": "middle" }, grid);
    label.textContent = opts.xFormat(t);
  }

  // Reference lines (dashed = a threshold or average, never a gridline)
  const refLabels = [];
  for (const ref of opts.refLines || []) {
    el("line", { x1: m.left, x2: width - m.right, y1: y(ref.y), y2: y(ref.y), class: "ref" }, svg);
    const t = el("text", { x: width - m.right, y: y(ref.y) - 6, class: "ref-label", "text-anchor": "end",
      "data-line": y(ref.y) }, svg);
    t.textContent = ref.label;
    refLabels.push(t);
  }

  const tip = document.createElement("div");
  tip.className = "tooltip";
  tip.hidden = true;
  host.appendChild(tip);
  return { svg, x, y, width, height, m, tip, refLabels };
}

function showTip(f, px, py, title, rows) {
  const { tip } = f;
  tip.replaceChildren();
  const h = document.createElement("div");
  h.className = "tip-title";
  h.textContent = title;
  tip.appendChild(h);
  for (const r of rows) {
    const row = document.createElement("div");
    row.className = "tip-row";
    if (r.key) {
      const key = document.createElement("span");
      key.className = `key key-${r.keyShape || "line"}`;
      key.style.background = `var(${r.key})`;
      row.appendChild(key);
    }
    const v = document.createElement("strong");
    v.textContent = r.value;
    row.appendChild(v);
    if (r.label) {
      const l = document.createElement("span");
      l.className = "tip-label";
      l.textContent = r.label;
      row.appendChild(l);
    }
    tip.appendChild(row);
  }
  tip.hidden = false;
  const tw = tip.offsetWidth;
  const left = px + 14 + tw > f.width ? px - 14 - tw : px + 14;
  tip.style.left = `${Math.max(0, left)}px`;
  tip.style.top = `${Math.max(0, py - 10)}px`;
}

// Try each end of a reference line, above then below it, and keep the first spot that does not
// cover a series line or the given elements (falls back to the least crowded spot).
function placeRefLabels(f, series, avoid) {
  const { x, y, m, width } = f;
  const hit = (a, b) => a.x < b.x + b.width + 4 && b.x < a.x + a.width + 4 && a.y < b.y + b.height + 2 && b.y < a.y + a.height + 2;
  const paths = series.map((s) => s.points.filter((p) => p.y != null).map((p) => [x(p.x), y(p.y)]));
  for (const label of f.refLabels) {
    const line = Number(label.getAttribute("data-line"));
    const spots = [[width - m.right, "end", line - 6], [width - m.right, "end", line + 15],
      [m.left + 4, "start", line - 6], [m.left + 4, "start", line + 15]];
    let best = null;
    for (const [sx, anchor, sy] of spots) {
      label.setAttribute("x", sx); label.setAttribute("y", sy); label.setAttribute("text-anchor", anchor);
      const b = label.getBBox();
      let crowd = 0;
      for (const ps of paths) {
        for (let k = 1; k < ps.length; k++) {
          for (let t = 0; t <= 1; t += 0.1) {
            const px = ps[k - 1][0] + (ps[k][0] - ps[k - 1][0]) * t, py = ps[k - 1][1] + (ps[k][1] - ps[k - 1][1]) * t;
            if (px >= b.x - 3 && px <= b.x + b.width + 3 && py >= b.y - 3 && py <= b.y + b.height + 3) crowd++;
          }
        }
      }
      for (const a of avoid) if (hit(a.getBBox(), b)) crowd += 100;
      if (!best || crowd < best.crowd) best = { sx, anchor, sy, crowd };
      if (crowd === 0) break;
    }
    label.setAttribute("x", best.sx); label.setAttribute("y", best.sy); label.setAttribute("text-anchor", best.anchor);
  }
}

// Line chart with a crosshair that snaps to the nearest x and lists every series.
// series: [{name, color: "--css-var", points: [{x, y}]}] (all series share the same x values)
export function lineChart(host, opts) {
  const f = frame(host, { ...opts, interactive: true });
  const { svg, x, y, m, width, height } = f;
  const xs = opts.series[0].points.map((p) => p.x);

  for (const s of opts.series) {
    const d = s.points.filter((p) => p.y != null)
      .map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join("");
    const path = el("path", { d, class: "line" }, svg);
    path.style.stroke = `var(${s.color})`;
  }

  // Highlighted point (e.g. the flight's own departure time)
  if (opts.highlight) {
    const c = el("circle", { cx: x(opts.highlight.x), cy: y(opts.highlight.y), r: 5, class: "dot ring" }, svg);
    c.style.fill = `var(${opts.highlight.color})`;
    if (opts.highlight.label) {
      const t = el("text", { x: x(opts.highlight.x), y: y(opts.highlight.y) - 12, class: "point-label",
        "text-anchor": "middle" }, svg);
      t.textContent = opts.highlight.label;
      placeRefLabels(f, opts.series, [t, c]);
    }
  } else {
    placeRefLabels(f, opts.series, []);
  }
  if (opts.selectedX != null) {
    el("line", { x1: x(opts.selectedX), x2: x(opts.selectedX), y1: m.top, y2: height - m.bottom,
      class: "selected" }, svg);
  }

  const cross = el("line", { y1: m.top, y2: height - m.bottom, class: "crosshair", visibility: "hidden" }, svg);
  const dots = opts.series.map((s) => {
    const c = el("circle", { r: 4, class: "dot ring", visibility: "hidden" }, svg);
    c.style.fill = `var(${s.color})`;
    return c;
  });
  const overlay = el("rect", { x: m.left, y: m.top, width: width - m.left - m.right,
    height: height - m.top - m.bottom, class: "overlay", tabindex: 0, role: "application",
    "aria-label": `${opts.ariaLabel} Use the left and right arrow keys to read each value${opts.onSelect ? ", and Enter to open it" : ""}.` }, svg);
  if (opts.onSelect) overlay.style.cursor = "pointer";

  let current = -1;
  const show = (i) => {
    current = i;
    const px = x(xs[i]);
    cross.setAttribute("x1", px); cross.setAttribute("x2", px); cross.setAttribute("visibility", "visible");
    const rows = [];
    opts.series.forEach((s, k) => {
      const p = s.points[i];
      if (p.y == null) { dots[k].setAttribute("visibility", "hidden"); return; }
      dots[k].setAttribute("cx", px); dots[k].setAttribute("cy", y(p.y)); dots[k].setAttribute("visibility", "visible");
      rows.push({ value: opts.yFormatTip ? opts.yFormatTip(p.y) : opts.yFormat(p.y), label: s.name, key: s.color });
    });
    const top = Math.min(...opts.series.map((s) => (s.points[i].y == null ? height : y(s.points[i].y))));
    showTip(f, px, top, opts.tipTitle(xs[i], i), rows);
  };
  const hide = () => {
    cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
    f.tip.hidden = true;
  };
  const nearest = (evt) => {
    const r = svg.getBoundingClientRect();
    const px = evt.clientX - r.left;
    let best = 0;
    xs.forEach((v, i) => { if (Math.abs(x(v) - px) < Math.abs(x(xs[best]) - px)) best = i; });
    return best;
  };
  overlay.addEventListener("pointermove", (e) => show(nearest(e)));
  overlay.addEventListener("pointerleave", hide);
  overlay.addEventListener("blur", () => { f.tip.removeAttribute("aria-live"); hide(); });
  overlay.addEventListener("focus", () => { f.tip.setAttribute("aria-live", "polite"); show(current >= 0 ? current : 0); });
  overlay.addEventListener("keydown", (e) => {
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      show(Math.min(xs.length - 1, Math.max(0, (current < 0 ? 0 : current) + (e.key === "ArrowRight" ? 1 : -1))));
    } else if ((e.key === "Enter" || e.key === " ") && opts.onSelect && current >= 0) {
      e.preventDefault();
      opts.onSelect(xs[current]);
    }
  });
  if (opts.onSelect) overlay.addEventListener("click", (e) => opts.onSelect(xs[nearest(e)]));
}

// Scatter with a nearest-point hover layer (the pointer only has to be closest, within 24px).
// points: [{x, y, group}]; groups: {key: {name, color}}; drawOrder: keys, later ones on top
export function scatterChart(host, opts) {
  const f = frame(host, opts);
  const { svg, x, y } = f;
  const layer = el("g", {}, svg);
  const marks = [];
  for (const g of opts.drawOrder) {
    for (const p of opts.points) {
      if (p.group !== g) continue;
      const hollow = opts.groups[g].hollow;
      const c = el("circle", { cx: x(p.x), cy: y(p.y), r: hollow ? 3.5 : 4, class: hollow ? "dot hollow" : "dot ring" }, layer);
      if (hollow) c.style.stroke = `var(${opts.groups[g].color})`;
      else c.style.fill = `var(${opts.groups[g].color})`;
      marks.push({ p, c, px: x(p.x), py: y(p.y) });
    }
  }
  const hover = el("circle", { r: 7, class: "dot ring hover", visibility: "hidden" }, svg);
  let active = null;
  const show = (mk) => {
    active = mk;
    hover.setAttribute("cx", mk.px); hover.setAttribute("cy", mk.py);
    const g = opts.groups[mk.p.group];
    hover.setAttribute("class", g.hollow ? "dot hollow hover" : "dot ring hover");
    hover.style.fill = g.hollow ? "" : `var(${g.color})`;
    hover.style.stroke = g.hollow ? `var(${g.color})` : "";
    hover.setAttribute("visibility", "visible");
    const t = opts.tooltip(mk.p);
    showTip(f, mk.px, mk.py, t.title, t.rows);
  };
  const hide = () => { hover.setAttribute("visibility", "hidden"); f.tip.hidden = true; active = null; };
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect();
    const px = e.clientX - r.left, py = e.clientY - r.top;
    let best = null, bestD = 24 * 24;
    for (const mk of marks) {
      const d = (mk.px - px) ** 2 + (mk.py - py) ** 2;
      if (d < bestD) { bestD = d; best = mk; }
    }
    if (best) { if (best !== active) show(best); } else hide();
  });
  svg.addEventListener("pointerleave", hide);
}

// Plain table view: the accessible twin of a chart. columns: [{label, value: (row) => text, num}]
export function tableView(host, columns, rows) {
  host.replaceChildren();
  const table = document.createElement("table");
  const thead = table.createTHead().insertRow();
  for (const c of columns) {
    const th = document.createElement("th");
    th.textContent = c.label;
    if (c.num) th.className = "num";
    thead.appendChild(th);
  }
  const body = table.createTBody();
  for (const r of rows) {
    const tr = body.insertRow();
    for (const c of columns) {
      const td = tr.insertCell();
      td.textContent = c.value(r);
      if (c.num) td.className = "num";
      else if (c.wrap) td.className = "wrap";
    }
  }
  host.appendChild(table);
}
