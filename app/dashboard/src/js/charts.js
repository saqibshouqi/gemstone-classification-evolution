/* Small SVG charts. Text keeps its real size because each chart is drawn at its container's width. */
GD.svg = function (tag, attrs, parent) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined) continue;
    if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  if (parent) parent.appendChild(node);
  return node;
};
GD.chartRoot = function (container, height, label) {
  const width = Math.max(300, Math.floor(container.clientWidth || 760));
  const svg = GD.svg("svg", { viewBox: `0 0 ${width} ${height}`, width, height, role: "img", "aria-label": label || "chart" });
  container.replaceChildren(svg);
  return { svg, width };
};
GD.scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
GD.ticks = (lo, hi, step) => {
  const out = [];
  for (let v = lo; v <= hi + 1e-9; v += step) out.push(Math.round(v * 1000) / 1000);
  return out;
};
const textWidth = (text) => String(text).length * 6.4;
const clip = (text, width) => (textWidth(text) <= width ? text : `${String(text).slice(0, Math.max(3, Math.floor(width / 6.4) - 1))}…`);

/* horizontal dot-and-interval chart, optionally in titled groups */
GD.dotChart = function (container, spec) {
  const groups = spec.groups.filter((g) => g.rows.length);
  const rowH = spec.rowHeight || 23;
  const headH = 22;
  const domain = spec.domain || [0, 1];
  const format = spec.format || GD.pct;
  const height = 6 + groups.reduce((sum, g) => sum + (g.title ? headH : 0) + g.rows.length * rowH + 4, 0) + 26;
  const { svg, width } = GD.chartRoot(container, height, spec.label);
  const labelW = Math.min(spec.labelWidth || 215, width * 0.34);
  const x = GD.scale(domain[0], domain[1], labelW + 10, width - 52);
  const bottom = height - 22;
  const step = (domain[1] - domain[0]) > 0.6 ? 0.2 : 0.1;
  GD.ticks(domain[0], domain[1], step).forEach((tick) => {
    GD.svg("line", { x1: x(tick), x2: x(tick), y1: 2, y2: bottom, class: "gridline" }, svg);
    GD.svg("text", { x: x(tick), y: bottom + 16, "text-anchor": "middle", class: "sub", text: `${Math.round(tick * 100)}%` }, svg);
  });
  let y = 6;
  groups.forEach((group) => {
    if (group.title) {
      GD.svg("use", { href: "#gem", x: 0, y: y + 3, width: 14, height: 14, style: `color:${group.rows[0].colour}` }, svg);
      GD.svg("text", { x: 20, y: y + 14, class: "group", text: group.title }, svg);
      y += headH;
    }
    group.rows.forEach((row) => {
      const cy = y + rowH / 2;
      const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
      GD.svg("rect", { x: 0, y, width, height: rowH, class: "hit" }, g);
      const two = row.sub && rowH >= 34;
      GD.svg("text", { x: labelW, y: cy + (two ? -3 : 4), "text-anchor": "end", class: "lbl", "font-weight": row.bold ? 700 : 400, text: clip(row.label, labelW) }, g);
      if (two) GD.svg("text", { x: labelW, y: cy + 12, "text-anchor": "end", class: "sub", text: clip(row.sub, labelW) }, g);
      if (row.lo !== undefined && row.hi !== undefined) {
        const a = x(Math.max(domain[0], row.lo));
        const b = x(Math.min(domain[1], row.hi));
        GD.svg("line", { x1: a, x2: b, y1: cy, y2: cy, "stroke-width": 7, "stroke-linecap": "round", class: "pop", style: `stroke:${row.colour};opacity:.2` }, g);
        [[a, b, cy, cy], [a, a, cy - 4, cy + 4], [b, b, cy - 4, cy + 4]].forEach(([x1, x2, y1, y2]) => {
          GD.svg("line", { x1, x2, y1, y2, "stroke-width": 1.6, class: "pop", style: `stroke:${row.colour};opacity:.7` }, g);
        });
      }
      if (row.ref !== undefined && row.ref !== null) {
        GD.svg("line", { x1: x(row.ref), x2: x(row.ref), y1: cy - 8, y2: cy + 8, "stroke-width": 2.5, style: "stroke:var(--text-3)" }, g);
      }
      if (row.ring !== undefined && row.ring !== null) {
        GD.svg("circle", { cx: x(row.ring), cy, r: 4.5, "stroke-width": 2, style: `fill:none;stroke:${row.colour}` }, g);
      }
      if (row.value !== undefined && row.value !== null) {
        if (row.bold) GD.svg("circle", { cx: x(row.value), cy, r: 10, class: "pop", style: `fill:${row.colour};opacity:.18` }, g);
        GD.svg("circle", { cx: x(row.value), cy, r: 5.8, "stroke-width": 2.2, class: "pop", style: `fill:${row.colour};stroke:var(--surface)` }, g);
        GD.svg("text", { x: width - 2, y: cy + 4, "text-anchor": "end", class: "val", text: format(row.value) }, g);
      } else if (row.ring !== undefined && row.ring !== null) {
        GD.svg("text", { x: width - 2, y: cy + 4, "text-anchor": "end", class: "val", text: format(row.ring) }, g);
      }
      if (row.tip) GD.tip(g, row.tip);
      y += rowH;
    });
    y += 4;
  });
};

/* horizontal bars from zero */
GD.barChart = function (container, spec) {
  const rowH = spec.rowHeight || 30;
  const height = spec.rows.length * rowH + 4;
  const format = spec.format || GD.pct;
  const { svg, width } = GD.chartRoot(container, height, spec.label);
  const labelW = Math.min(spec.labelWidth || 190, width * 0.42);
  const x = GD.scale(0, spec.max || 1, labelW + 10, width - 52);
  GD.svg("line", { x1: x(0), x2: x(0), y1: 0, y2: height, class: "axisline" }, svg);
  const defs = GD.svg("defs", {}, svg);
  spec.rows.forEach((row, index) => {
    const y = index * rowH + 2;
    const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
    GD.svg("rect", { x: 0, y, width, height: rowH, class: "hit" }, g);
    GD.svg("text", { x: labelW, y: y + rowH / 2 + 4, "text-anchor": "end", class: "lbl", text: clip(row.label, labelW) }, g);
    const end = Math.max(x(row.value), x(0) + 4);
    const top = y + 6;
    const h = rowH - 12;
    GD.gradientCount = (GD.gradientCount || 0) + 1;
    const fade = GD.svg("linearGradient", { id: `bar${GD.gradientCount}`, gradientUnits: "userSpaceOnUse", x1: x(0), x2: end, y1: 0, y2: 0 }, defs);
    GD.svg("stop", { offset: 0, style: `stop-color:${row.colour};stop-opacity:.6` }, fade);
    GD.svg("stop", { offset: 1, style: `stop-color:${row.colour}` }, fade);
    GD.svg("path", { d: `M${x(0)} ${top}H${end - 5}q5 0 5 5V${top + h - 5}q0 5 -5 5H${x(0)}Z`, class: "grow", fill: `url(#bar${GD.gradientCount})` }, g);
    const value = GD.svg("text", { x: end + 8, y: y + rowH / 2 + 4, class: "val", text: format(row.value) }, g);
    if (spec.deltas && index > 0) {
      const change = row.value - spec.rows[index - 1].value;
      GD.svg("tspan", { dx: 10, class: change > 0.0005 ? "delta up" : "delta", text: GD.pts(change) }, value);
    }
    if (row.tip) GD.tip(g, row.tip);
  });
};

/* lines over a numeric or evenly spaced x axis, with a crosshair */
GD.lineChart = function (container, spec) {
  const height = spec.height || 260;
  const { svg, width } = GD.chartRoot(container, height, spec.label);
  const left = 42; const right = 14; const top = 10; const bottom = 34;
  const x = GD.scale(spec.x[0], spec.x[1], left, width - right);
  const y = GD.scale(spec.y[0], spec.y[1], height - bottom, top);
  spec.yTicks.forEach((tick) => {
    GD.svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "gridline" }, svg);
    GD.svg("text", { x: left - 6, y: y(tick) + 4, "text-anchor": "end", class: "sub", text: `${Math.round(tick * 100)}%` }, svg);
  });
  spec.xTicks.forEach(([value, text]) => {
    GD.svg("text", { x: x(value), y: height - bottom + 15, "text-anchor": "middle", class: "sub", text }, svg);
  });
  GD.svg("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: "axisline" }, svg);
  if (spec.xLabel) GD.svg("text", { x: (left + width - right) / 2, y: height - 4, "text-anchor": "middle", class: "sub", text: spec.xLabel }, svg);
  if (spec.marker !== undefined) {
    GD.svg("line", { x1: x(spec.marker), x2: x(spec.marker), y1: top, y2: height - bottom, "stroke-width": 1.5, "stroke-dasharray": "4 3", style: "stroke:var(--text-3)" }, svg);
  }
  spec.series.forEach((series) => {
    const d = series.points.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)} ${y(Math.max(spec.y[0], b)).toFixed(1)}`).join("");
    if (series.area && series.points.length) {
      const base = y(spec.y[0]);
      const closed = `${d}L${x(series.points[series.points.length - 1][0]).toFixed(1)} ${base}L${x(series.points[0][0]).toFixed(1)} ${base}Z`;
      GD.svg("path", { d: closed, class: "pop", style: `fill:${series.colour};opacity:.09` }, svg);
    }
    GD.svg("path", { d, fill: "none", "stroke-width": 2.4, "stroke-linejoin": "round", "stroke-dasharray": series.dash || null, style: `stroke:${series.colour}` }, svg);
    if (series.dots) {
      series.points.forEach(([a, b]) => GD.svg("circle", { cx: x(a), cy: y(b), r: 3.6, style: `fill:${series.colour};stroke:var(--surface)`, "stroke-width": 1.5 }, svg));
    }
    if (spec.marker !== undefined) {
      const hit = series.points.find(([a]) => Math.abs(a - spec.marker) < 1e-6);
      if (hit) GD.svg("circle", { cx: x(hit[0]), cy: y(hit[1]), r: 5, style: `fill:${series.colour};stroke:var(--surface)`, "stroke-width": 2 }, svg);
    }
  });
  if (!spec.tip) return;
  const cross = GD.svg("line", { y1: top, y2: height - bottom, style: "stroke:var(--text-3);opacity:0" }, svg);
  const overlay = GD.svg("rect", { x: left, y: top, width: width - left - right, height: height - top - bottom, class: "hit" }, svg);
  const xs = spec.series[0].points.map(([a]) => a);
  let lines = [];
  const box = () => GD.$("#tooltip");
  overlay.addEventListener("pointermove", GD.guard((event) => {
    const frame = svg.getBoundingClientRect();
    const at = spec.x[0] + (((event.clientX - frame.left) * (width / frame.width) - left) / (width - right - left)) * (spec.x[1] - spec.x[0]);
    const nearest = xs.reduce((best, v) => (Math.abs(v - at) < Math.abs(best - at) ? v : best), xs[0]);
    cross.setAttribute("x1", x(nearest)); cross.setAttribute("x2", x(nearest)); cross.style.opacity = "1";
    lines = spec.tip(nearest);
    const tip = box();
    tip.replaceChildren(...lines.map((line) => GD.el("div", { text: line })));
    tip.hidden = false;
    tip.style.left = `${Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(event.clientY + 14, innerHeight - tip.offsetHeight - 8)}px`;
  }));
  overlay.addEventListener("pointerleave", () => { cross.style.opacity = "0"; GD.hideTip(); });
};

/* reliability: how often a model is right at each level of stated confidence */
GD.reliability = function (container, bins, colour, label) {
  const height = 210;
  const { svg, width } = GD.chartRoot(container, height, label);
  const left = 40; const bottom = 34; const top = 8;
  const x = GD.scale(0, 1, left, width - 8);
  const y = GD.scale(0, 1, height - bottom, top);
  [0, 0.5, 1].forEach((tick) => {
    GD.svg("line", { x1: left, x2: width - 8, y1: y(tick), y2: y(tick), class: "gridline" }, svg);
    GD.svg("text", { x: left - 6, y: y(tick) + 4, "text-anchor": "end", class: "sub", text: `${tick * 100}%` }, svg);
    GD.svg("text", { x: x(tick), y: height - bottom + 15, "text-anchor": "middle", class: "sub", text: `${tick * 100}%` }, svg);
  });
  GD.svg("text", { x: (left + width) / 2, y: height - 4, "text-anchor": "middle", class: "sub", text: "stated confidence" }, svg);
  const w = (x(1) - x(0)) / bins.length;
  const total = bins.reduce((sum, bin) => sum + bin[0], 0);
  bins.forEach(([count, accuracy, confidence], index) => {
    if (!count) return;
    const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
    GD.svg("rect", { x: x(0) + index * w, y: top, width: w, height: height - bottom - top, class: "hit" }, g);
    GD.svg("rect", { x: x(0) + index * w + 1, y: y(accuracy), width: Math.max(1, w - 2), height: Math.max(1, y(0) - y(accuracy)), rx: 3, class: "grow-up", style: `fill:${colour}` }, g);
    GD.tip(g, [
      `Confidence ${Math.round((index / bins.length) * 100)}–${Math.round(((index + 1) / bins.length) * 100)}%`,
      `Right ${GD.pct(accuracy)} of the time`,
      `Average stated confidence ${GD.pct(confidence)}`,
      `${GD.pct(count / total)} of all answers`,
    ]);
  });
  GD.svg("line", { x1: x(0), y1: y(0), x2: x(1), y2: y(1), "stroke-width": 1.5, "stroke-dasharray": "5 4", style: "stroke:var(--text-2)" }, svg);
};

/* differences with intervals against a zero line */
GD.diffChart = function (container, spec) {
  const rowH = 40;
  const height = spec.rows.length * rowH + 30;
  const { svg, width } = GD.chartRoot(container, height, "differences in accuracy with 95% intervals");
  const labelW = Math.min(150, width * 0.3);
  const low = Math.min(-0.1, ...spec.rows.map((r) => r.lo - 0.02));
  const high = Math.max(0.2, ...spec.rows.map((r) => r.hi + 0.02));
  const x = GD.scale(low, high, labelW + 10, width - 62);
  GD.ticks(Math.ceil(low * 10) / 10, high, 0.1).forEach((tick) => {
    GD.svg("line", { x1: x(tick), x2: x(tick), y1: 0, y2: height - 26, class: tick === 0 ? "axisline" : "gridline" }, svg);
    GD.svg("text", { x: x(tick), y: height - 10, "text-anchor": "middle", class: "sub", text: tick === 0 ? "no gap" : `${tick > 0 ? "+" : "−"}${Math.abs(Math.round(tick * 100))} pts` }, svg);
  });
  spec.rows.forEach((row, index) => {
    const cy = index * rowH + rowH / 2;
    const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
    GD.svg("rect", { x: 0, y: index * rowH, width, height: rowH, class: "hit" }, g);
    GD.svg("text", { x: labelW, y: cy + 4, "text-anchor": "end", class: "lbl", text: clip(row.label, labelW) }, g);
    const colour = row.clear ? "var(--good)" : "var(--text-3)";
    GD.svg("line", { x1: x(row.lo), x2: x(row.hi), y1: cy, y2: cy, "stroke-width": 12, "stroke-linecap": "round", class: "pop", style: `stroke:${colour};opacity:.22` }, g);
    GD.svg("line", { x1: x(row.lo), x2: x(row.hi), y1: cy, y2: cy, "stroke-width": 2.5, class: "pop", style: `stroke:${colour}` }, g);
    GD.svg("circle", { cx: x(row.diff), cy, r: 7, "stroke-width": 2.5, class: "pop", style: `fill:${colour};stroke:var(--surface)` }, g);
    GD.svg("text", { x: width - 2, y: cy + 4, "text-anchor": "end", class: "val", text: `${GD.pts(row.diff)}` }, g);
    GD.tip(g, row.tip);
  });
};

/* two values per row joined by a line */
GD.dumbbell = function (container, spec) {
  const rowH = 24;
  const height = spec.rows.length * rowH + 28;
  const { svg, width } = GD.chartRoot(container, height, spec.label);
  const labelW = Math.min(190, width * 0.38);
  const values = spec.rows.flatMap((r) => [r.a, r.b]);
  const low = Math.floor(Math.min(...values) * 10) / 10;
  const high = Math.ceil(Math.max(...values) * 10) / 10;
  const x = GD.scale(low, high, labelW + 12, width - 60);
  GD.ticks(low, high, 0.1).forEach((tick) => {
    GD.svg("line", { x1: x(tick), x2: x(tick), y1: 0, y2: height - 24, class: "gridline" }, svg);
    GD.svg("text", { x: x(tick), y: height - 8, "text-anchor": "middle", class: "sub", text: `${Math.round(tick * 100)}%` }, svg);
  });
  spec.rows.forEach((row, index) => {
    const cy = index * rowH + rowH / 2;
    const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
    GD.svg("rect", { x: 0, y: index * rowH, width, height: rowH, class: "hit" }, g);
    GD.svg("text", { x: labelW, y: cy + 4, "text-anchor": "end", class: "lbl", text: clip(row.label, labelW) }, g);
    GD.svg("line", { x1: x(row.a), x2: x(row.b), y1: cy, y2: cy, "stroke-width": 2, style: `stroke:${row.colour};opacity:.5` }, g);
    GD.svg("circle", { cx: x(row.a), cy, r: 5, style: `fill:${row.colour}` }, g);
    GD.svg("circle", { cx: x(row.b), cy, r: 4.5, "stroke-width": 2, style: `fill:var(--surface);stroke:${row.colour}` }, g);
    GD.svg("text", { x: width - 2, y: cy + 4, "text-anchor": "end", class: "val", text: `${GD.pts(row.b - row.a)}` }, g);
    GD.tip(g, row.tip);
  });
};

/* one model per generation, placed by the year of its method */
GD.trendChart = function (container, spec) {
  const height = spec.height || 220;
  const { svg, width } = GD.chartRoot(container, height, spec.label);
  const left = 40; const right = 12; const top = 26; const bottom = 40;
  const points = spec.points;
  const x = GD.scale(points[0].year - 1.6, points[points.length - 1].year + 1.8, left, width - right);
  const low = Math.max(0, Math.floor((Math.min(...points.map((p) => p.lo)) - 0.04) * 10) / 10);
  const high = Math.min(1, Math.ceil((Math.max(...points.map((p) => p.hi)) + 0.02) * 10) / 10);
  const y = GD.scale(low, high, height - bottom, top);
  GD.ticks(low, high, 0.1).forEach((tick) => {
    GD.svg("line", { x1: left, x2: width - right, y1: y(tick), y2: y(tick), class: "gridline" }, svg);
    GD.svg("text", { x: left - 8, y: y(tick) + 4, "text-anchor": "end", class: "sub", text: `${Math.round(tick * 100)}%` }, svg);
  });
  GD.svg("path", {
    d: points.map((p, i) => `${i ? "L" : "M"}${x(p.year).toFixed(1)} ${y(p.value).toFixed(1)}`).join(""),
    fill: "none", "stroke-width": 2.5, "stroke-dasharray": "2 7", "stroke-linecap": "round", class: "pop", style: "stroke:var(--text-3)",
  }, svg);
  points.forEach((point) => {
    const cx = x(point.year);
    const cy = y(point.value);
    const g = GD.svg("g", { class: "row", tabindex: "0" }, svg);
    GD.svg("rect", { x: cx - 40, y: top, width: 80, height: height - top - 4, rx: 10, class: "hit" }, g);
    GD.svg("line", { x1: cx, x2: cx, y1: y(point.hi), y2: y(point.lo), "stroke-width": 16, "stroke-linecap": "round", class: "pop", style: `stroke:${point.colour};opacity:.18` }, g);
    GD.svg("line", { x1: cx, x2: cx, y1: y(point.hi), y2: y(point.lo), "stroke-width": 2, class: "pop", style: `stroke:${point.colour};opacity:.75` }, g);
    GD.svg("circle", { cx, cy, r: 7.5, "stroke-width": 3, class: "pop", style: `fill:${point.colour};stroke:var(--surface)` }, g);
    GD.svg("text", { x: cx, y: y(point.hi) - 14, "text-anchor": "middle", class: "point", text: GD.pct(point.value) }, g);
    GD.svg("text", { x: cx, y: height - bottom + 19, "text-anchor": "middle", class: "year", text: point.year }, g);
    GD.svg("text", { x: cx, y: height - bottom + 33, "text-anchor": "middle", class: "sub", text: point.sub }, g);
    GD.tip(g, point.tip);
  });
  GD.svg("line", { x1: left, x2: width - right, y1: height - bottom, y2: height - bottom, class: "axisline" }, svg);
};
