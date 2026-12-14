"use strict";
/* Shared state, DOM helpers, navigation and error containment. */
const GD = {
  data: null, photos: {}, byId: new Map(), views: {}, state: {}, errors: [], current: "overview", quiet: false,
  order: ["overview", "results", "gaps", "trust", "errors", "helps", "method"],
};
GD.register = (id, view) => { GD.views[id] = view; };
GD.$ = (selector, root) => (root || document).querySelector(selector);
GD.$$ = (selector, root) => Array.from((root || document).querySelectorAll(selector));

/* errors stay inside the part that raised them */
GD.report = function (error, where) {
  GD.errors.push(`${where || "page"}: ${(error && error.message) || error}`);
  console.error(where || "dashboard", error);
  const toast = GD.$("#toast");
  if (!toast || GD.quiet) return;
  toast.textContent = "One part of this page had a problem. Everything else still works.";
  toast.hidden = false;
  clearTimeout(GD.toastTimer);
  GD.toastTimer = setTimeout(() => { toast.hidden = true; }, 5000);
};
GD.guard = (fn) => function (...args) {
  try { return fn.apply(this, args); } catch (error) { GD.report(error, "control"); return undefined; }
};
GD.safe = function (container, draw, label) {
  try { draw(container); } catch (error) {
    GD.report(error, label);
    container.replaceChildren(GD.el("div", { class: "panel-error", text: "This panel could not be drawn. The other panels are not affected." }));
  }
};

GD.el = function (tag, attrs, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value; /* only for strings written in these scripts */
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), GD.guard(value));
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) continue;
    node.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
};
GD.card = (title, note, ...children) => GD.el("section", { class: "card" },
  title && GD.el("div", { class: "card-head" }, GD.el("h2", { text: title }), note && GD.el("span", { class: "muted", text: note })),
  ...children);
GD.chartBox = (label, draw) => {
  const box = GD.el("div", { class: "chart" });
  box.draw = () => GD.safe(box, draw, label);
  return box;
};
/* charts need their real width, so they are drawn after being attached */
GD.drawCharts = (root) => GD.$$(".chart", root).forEach((box) => { if (box.draw) box.draw(); });

/* formatting: all shares are fractions from 0 to 1 */
GD.num = (value, digits = 1) => (value * 100).toFixed(digits);
GD.pct = (value, digits = 1) => `${GD.num(value, digits)}%`;
GD.pts = (value) => `${value >= 0 ? "+" : "−"}${Math.abs(value * 100).toFixed(1)}`;
GD.pval = (p) => (p < 0.0001 ? "< 0.0001" : p.toFixed(p < 0.01 ? 4 : 3));

/* model helpers */
GD.model = (id) => GD.byId.get(id);
GD.headline = (arm) => GD.model(GD.data.headline[arm]);
GD.genName = (arm) => `${GD.data.generations[arm].tag} · ${GD.data.generations[arm].year}`;
GD.colour = (model) => `var(--${model.family === "g2deep" || model.family === "g2abl" ? "g2" : model.arm})`;
GD.modeName = (mode) => ({ labelfree: "label-free masks", published: "oracle masks", rgb: "whole photo" })[mode] || mode;
GD.fullName = (model) => `${model.label} (${GD.modeName(model.mode)})`;
GD.className = (index) => GD.data.classes[index];
GD.photo = (index) => (GD.photos.images ? GD.photos.images[index] : null);
GD.picture = (index, cls) => {
  const source = GD.photo(index);
  if (source) return GD.el("img", { class: cls, src: source, alt: GD.className(GD.data.images[index].cls), loading: "lazy" });
  return GD.el("div", { class: `${cls || ""} ph`, text: "Photo not in this copy" });
};

/* controls: every one carries data-test so the self-test can operate it */
GD.segmented = function (key, options, value, onPick, label) {
  return GD.el("div", { class: "ctl" }, label && GD.el("span", { text: label }),
    GD.el("div", { class: "seg", role: "group", "aria-label": label || key }, options.map(([option, text]) => GD.el("button", {
      type: "button", "aria-pressed": String(option === value), "data-test": `${key}-${option}`, onclick: () => onPick(option), text,
    }))));
};
GD.select = function (key, groups, value, onPick, label) {
  const option = ([v, text]) => GD.el("option", { value: v, selected: String(v) === String(value), text });
  const select = GD.el("select", { "data-test": key, "aria-label": label || key, onchange: (event) => onPick(event.target.value) },
    groups.map((group) => (group.group ? GD.el("optgroup", { label: group.group }, group.options.map(option)) : option(group))));
  return GD.el("label", { class: "ctl" }, label && GD.el("span", { text: label }), select);
};

/* tooltip */
GD.tip = function (node, lines) {
  const tip = () => GD.$("#tooltip");
  const show = (x, y) => {
    const box = tip();
    box.replaceChildren(...lines.filter(Boolean).map((line) => GD.el("div", { text: line })));
    box.hidden = false;
    const { width, height } = box.getBoundingClientRect();
    box.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - width - 8))}px`;
    box.style.top = `${y + 16 + height > innerHeight ? y - height - 12 : y + 16}px`;
  };
  node.addEventListener("pointermove", GD.guard((event) => show(event.clientX, event.clientY)));
  node.addEventListener("pointerleave", () => GD.hideTip());
  node.addEventListener("focus", GD.guard(() => { const r = node.getBoundingClientRect(); show(r.left + r.width / 2, r.top); }));
  node.addEventListener("blur", () => GD.hideTip());
};
GD.hideTip = () => { const box = GD.$("#tooltip"); if (box) box.hidden = true; };

/* overlays */
GD.zoom = function (source) {
  const box = GD.$("#lightbox");
  GD.$("img", box).src = source;
  box.hidden = false;
};
GD.closeOverlays = () => { GD.$("#lightbox").hidden = true; GD.$("#help").hidden = true; };

/* art: icons and the gem are symbols defined once in the page */
GD.ICON_FOR = { overview: "home", results: "bars", gaps: "scale", trust: "shield", errors: "search", helps: "sliders", method: "book" };
GD.icon = (name) => {
  const svg = GD.svg("svg", { class: "ico", "aria-hidden": "true" });
  GD.svg("use", { href: `#i-${name}` }, svg);
  return svg;
};
GD.gem = (colour) => {
  const svg = GD.svg("svg", { class: "gem", "aria-hidden": "true", style: `color:${colour}` });
  GD.svg("use", { href: "#gem" }, svg);
  return svg;
};
/* a share shown as a ring with its figure in the middle */
GD.ring = (value, colour, text) => {
  const radius = 52;
  const around = 2 * Math.PI * radius;
  const svg = GD.svg("svg", { class: "ring", viewBox: "0 0 120 120", "aria-hidden": "true" });
  GD.svg("circle", { class: "ring-track", cx: 60, cy: 60, r: radius }, svg);
  GD.svg("circle", { class: "ring-value", cx: 60, cy: 60, r: radius, "stroke-dasharray": `${(value * around).toFixed(1)} ${around.toFixed(1)}`, transform: "rotate(-90 60 60)", style: `stroke:${colour}` }, svg);
  return GD.el("div", { class: "gauge" }, svg, GD.el("b", { class: "big", text }));
};
/* make the figures in a sentence stand out */
GD.emphasise = (text) => String(text)
  .split(/([+−]\d+(?:\.\d+)?(?: points)?|\d+(?:\.\d+)?%|\b\d+ of \d+\b)/g)
  .map((part, i) => (i % 2 ? GD.el("strong", { text: part }) : part));

/* drawing and navigation */
GD.header = function (id) {
  const view = GD.views[id];
  return GD.el("header", { class: "view-head" },
    GD.el("div", { class: "head-icon" }, GD.icon(GD.ICON_FOR[id])),
    GD.el("div", {},
      GD.el("div", { class: "eyebrow", text: `${GD.order.indexOf(id) + 1} / ${GD.order.length} · ${view.nav}` }),
      GD.el("h1", { text: view.title })));
};
GD.takeaway = function (id) {
  let answer = "";
  try { answer = GD.views[id].answer(); } catch (error) { GD.report(error, `${id} summary`); }
  return GD.el("div", { class: "takeaway" }, GD.icon("spark"), GD.el("p", {}, GD.emphasise(answer)));
};
GD.footer = function (id) {
  const index = GD.order.indexOf(id);
  const link = (step) => {
    const target = GD.order[index + step];
    if (!target) return GD.el("span");
    const name = GD.views[target].nav;
    return GD.el("button", { type: "button", class: step > 0 ? "next" : "prev", "data-nav": target, onclick: () => GD.go(target) },
      step > 0 ? [name, GD.icon("right")] : [GD.icon("left"), name]);
  };
  return GD.el("div", { class: "view-nav" }, link(-1), link(1));
};
GD.draw = function (id) {
  const view = GD.views[id];
  const section = GD.$(`#view-${id}`);
  GD.hideTip();
  if (view.static) {
    if (!GD.$(".view-nav", section)) section.appendChild(GD.footer(id));
    view.draw(section);
    return;
  }
  const body = GD.el("div", { class: "stack" });
  section.replaceChildren(GD.header(id), GD.takeaway(id), body, GD.footer(id));
  GD.safe(body, (container) => { view.draw(container); GD.drawCharts(container); }, id);
};
/* redraw the current section after a control changed, keeping the scroll position and focus */
GD.refresh = function () {
  const focused = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.test : null;
  const scroll = window.scrollY;
  GD.$(`#view-${GD.current}`).classList.remove("entering"); /* redrawing must not replay the entrance */
  GD.draw(GD.current);
  window.scrollTo(0, scroll);
  if (focused) {
    const again = GD.$(`#view-${GD.current} [data-test="${CSS.escape(focused)}"]`);
    if (again) again.focus({ preventScroll: true });
  }
};
GD.go = function (id) {
  const target = GD.views[id] ? id : "overview";
  GD.current = target;
  GD.$$(".view").forEach((section) => section.classList.toggle("active", section.id === `view-${target}`));
  GD.$$("#nav button").forEach((button) => {
    if (button.dataset.view === target) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  GD.draw(target);
  GD.enter(target);
  window.scrollTo(0, 0);
  if (location.hash !== `#${target}`) {
    try { history.replaceState(null, "", `#${target}`); } catch (error) { /* some browsers refuse on file:// */ }
  }
};
/* play the entrance animation once and show how far through the sections we are */
GD.enter = function (id) {
  const bar = GD.$("#progress");
  if (bar) bar.style.width = `${((GD.order.indexOf(id) + 1) / GD.order.length) * 100}%`;
  GD.$$(".view.entering").forEach((section) => section.classList.remove("entering"));
  if (GD.quiet) return;
  const section = GD.$(`#view-${id}`);
  void section.offsetWidth; /* restart the animation if this section is opened again */
  section.classList.add("entering");
  clearTimeout(GD.enterTimer);
  GD.enterTimer = setTimeout(() => section.classList.remove("entering"), 1500);
};
GD.step = (delta) => {
  const next = GD.order[GD.order.indexOf(GD.current) + delta];
  if (next) GD.go(next);
};

GD.store = {
  get(key) { try { return localStorage.getItem(key); } catch (error) { return null; } },
  set(key, value) { try { localStorage.setItem(key, value); } catch (error) { /* storage can be blocked */ } },
};
GD.setTheme = (theme) => {
  document.documentElement.dataset.theme = theme;
  GD.store.set("gd-theme", theme);
};
GD.toggleTheme = () => GD.setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
GD.toggleFullscreen = () => {
  if (!document.documentElement.requestFullscreen) return; /* iPhones have no full screen for pages */
  const request = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  if (request && request.catch) request.catch(() => { /* not allowed here */ });
};

GD.onKey = function (event) {
  if (event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Escape") { GD.closeOverlays(); return; }
  const tag = (event.target && event.target.tagName) || "";
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  const view = GD.views[GD.current];
  if (event.key === "ArrowRight" || event.key === "PageDown") GD.step(1);
  else if (event.key === "ArrowLeft" || event.key === "PageUp") GD.step(-1);
  else if (/^[1-7]$/.test(event.key)) GD.go(GD.order[Number(event.key) - 1]);
  else if (event.key === "t" || event.key === "T") GD.toggleTheme();
  else if (event.key === "f" || event.key === "F") GD.toggleFullscreen();
  else if (event.key === "?") GD.$("#help").hidden = !GD.$("#help").hidden;
  else if (!(view.key && view.key(event))) return;
  event.preventDefault();
};

GD.init = function () {
  window.addEventListener("error", (event) => GD.report(event.error || event.message, "script"));
  window.addEventListener("unhandledrejection", (event) => GD.report(event.reason, "script"));
  GD.setTheme(GD.store.get("gd-theme") === "dark" ? "dark" : "light");
  GD.$("#nav").replaceChildren(...GD.order.map((id, index) => GD.el("button", {
    type: "button", "data-view": id, title: GD.views[id].nav, onclick: () => GD.go(id),
  }, GD.icon(GD.ICON_FOR[id]), GD.el("span", { class: "nav-text", text: GD.views[id].nav }), GD.el("span", { class: "nav-key", text: index + 1 }))));
  GD.$("#btn-theme").addEventListener("click", GD.guard(GD.toggleTheme));
  const full = GD.$("#btn-full");
  if (document.documentElement.requestFullscreen) full.addEventListener("click", GD.guard(GD.toggleFullscreen));
  else full.remove();
  GD.$("#btn-help").addEventListener("click", () => { GD.$("#help").hidden = false; });
  GD.$("#help").addEventListener("click", (event) => { if (event.target.id === "help") GD.closeOverlays(); });
  GD.$("#lightbox").addEventListener("click", () => GD.closeOverlays());
  document.addEventListener("keydown", GD.guard(GD.onKey));
  window.addEventListener("hashchange", GD.guard(() => {
    const id = location.hash.slice(1);
    if (id !== GD.current) GD.go(id);
  }));
  let width = window.innerWidth;
  let timer = null;
  window.addEventListener("resize", () => {
    clearTimeout(timer);
    timer = setTimeout(GD.guard(() => {
      if (window.innerWidth !== width) { width = window.innerWidth; GD.refresh(); }
    }), 150);
  });
  window.addEventListener("beforeprint", GD.guard(() => {
    document.body.classList.add("printing");
    GD.order.forEach((id) => GD.draw(id));
  }));
  window.addEventListener("afterprint", GD.guard(() => {
    document.body.classList.remove("printing");
    GD.draw(GD.current);
  }));
  GD.go(location.hash.slice(1) || "overview");
};
