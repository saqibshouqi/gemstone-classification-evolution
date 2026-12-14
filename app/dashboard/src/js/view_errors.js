/* Errors: photo explorer, per-class scores, confused pairs and Grad-CAM. */
GD.errorsState = () => GD.state.errors || (GD.state.errors = {
  tab: "explorer", seed: 0, filter: "all", cls: "", image: 0, sort: "gain", find: "", grad: "mobilenetv2",
});
GD.openPhoto = function (index, seed) {
  Object.assign(GD.errorsState(), { tab: "explorer", image: index, filter: "all", cls: "", seed: seed || 0 });
  GD.go("errors");
};
GD.right = (arm, seed, i) => {
  const model = GD.headline(arm);
  return model.bits[model.seeds.indexOf(seed)][i] === "1";
};
GD.FILTERS = [
  ["all", "All test photos", () => true],
  ["allwrong", "All three wrong", (r) => !r[0] && !r[1] && !r[2]],
  ["allright", "All three right", (r) => r[0] && r[1] && r[2]],
  ["only3", "Only 2025 right", (r) => !r[0] && !r[1] && r[2]],
  ["g2not3", "2022 right, 2025 wrong", (r) => r[1] && !r[2]],
  ["g1not2", "2015 right, 2022 wrong", (r) => r[0] && !r[1]],
  ["dup", "Near-duplicates of training photos", (r, image) => image.dup],
];
GD.matching = function (state) {
  const rule = GD.FILTERS.find((f) => f[0] === state.filter)[2];
  return GD.data.images.map((image, i) => i).filter((i) => {
    const image = GD.data.images[i];
    if (state.cls !== "" && image.cls !== Number(state.cls)) return false;
    return rule(["g1", "g2", "g3"].map((arm) => GD.right(arm, state.seed, i)), image);
  });
};

GD.register("errors", {
  nav: "Errors",
  title: "Where do they fail?",
  answer() {
    const count = (filter) => GD.matching({ filter, cls: "", seed: 0 }).length;
    return `On seed 0, ${count("allwrong")} of ${GD.data.meta.test} photos beat all three generations, and ${count("only3")} are solved only by the 2025 network.`;
  },
  key(event) {
    const state = GD.errorsState();
    if (state.tab !== "explorer" || (event.key !== "[" && event.key !== "]")) return false;
    GD.stepPhoto(event.key === "]" ? 1 : -1);
    return true;
  },
  draw(root) {
    const state = GD.errorsState();
    root.appendChild(GD.segmented("tab", [["explorer", "Photo explorer"], ["classes", "By class"], ["pairs", "Confused pairs"], ["gradcam", "Where 2025 looks"]],
      state.tab, (value) => { state.tab = value; GD.refresh(); }));
    const tabs = { explorer: explorerTab, classes: classesTab, pairs: pairsTab, gradcam: gradcamTab };
    tabs[state.tab](root, state);
  },
});

function explorerTab(root, state) {
  const set = (name) => (value) => { state[name] = name === "seed" ? Number(value) : value; GD.refresh(); };
  const list = GD.matching(state);
  if (list.length && !list.includes(state.image)) state.image = list[0];
  root.appendChild(GD.el("div", { class: "controls" },
    GD.select("filter", GD.FILTERS.map((f) => [f[0], f[1]]), state.filter, set("filter"), "Show"),
    GD.select("cls", [["", "All classes"], ...GD.data.classes.map((name, i) => [String(i), name])], state.cls, set("cls"), "Class"),
    GD.select("seed", GD.headline("g3").seeds.map((s) => [s, `seed ${s}`]), state.seed, set("seed"), "Run"),
    GD.el("button", { type: "button", class: "btn", "data-test": "random", onclick: () => { if (list.length) { state.image = list[Math.floor(Math.random() * list.length)]; GD.selectPhoto(); } }, text: "Random photo" }),
    GD.el("button", { type: "button", class: "btn", "data-test": "prev", title: "Previous photo ([)", "aria-label": "previous photo", onclick: () => GD.stepPhoto(-1) }, GD.icon("left")),
    GD.el("button", { type: "button", class: "btn", "data-test": "next", title: "Next photo (])", "aria-label": "next photo", onclick: () => GD.stepPhoto(1) }, GD.icon("right")),
    GD.el("span", { class: "muted", text: `${list.length} photo${list.length === 1 ? "" : "s"}` })));
  if (!list.length) {
    root.appendChild(GD.card(null, null, GD.el("p", { class: "muted", text: "No test photo matches these choices." })));
    return;
  }
  const marks = (i) => GD.el("span", { class: "marks" }, ["g1", "g2", "g3"].map((arm) => {
    const ok = GD.right(arm, state.seed, i);
    return GD.el("span", { class: ok ? "ok" : "no", title: GD.genName(arm), text: ok ? "✓" : "✗" });
  }));
  const choose = (i) => () => { state.image = i; GD.selectPhoto(); };
  const items = GD.photos.images
    ? GD.el("div", { class: "thumbs" }, list.map((i) => GD.el("button", { type: "button", class: "thumb", "data-image": i, title: GD.className(GD.data.images[i].cls), "aria-selected": String(i === state.image), onclick: choose(i) }, GD.picture(i))))
    : GD.el("div", { class: "rows" }, list.map((i) => GD.el("button", { type: "button", "data-image": i, "aria-selected": String(i === state.image), onclick: choose(i) },
      GD.el("span", { text: `${GD.className(GD.data.images[i].cls)} · ${GD.data.images[i].file}` }), marks(i))));
  const detail = GD.el("section", { class: "card", id: "ex-detail" });
  root.appendChild(GD.el("div", { class: "explorer" }, GD.el("section", { class: "card ex-list", id: "ex-list" }, items), detail));
  GD.drawPhoto(detail, state);
}

GD.drawPhoto = function (detail, state) {
  const i = state.image;
  const image = GD.data.images[i];
  const columns = ["g1", "g2", "g3"].map((arm) => {
    const model = GD.headline(arm);
    const ok = GD.right(arm, state.seed, i);
    return GD.el("div", { class: "pred", style: `--c:var(--${arm})` },
      GD.el("h3", {}, GD.genName(arm), GD.el("span", { class: `chip ${ok ? "good" : "bad"}` }, GD.icon(ok ? "check" : "alert"), ok ? "right" : "wrong")),
      GD.el("div", { class: "muted", text: model.label }),
      GD.data.explorer[arm][state.seed][i].map(([cls, probability]) => GD.el("div", { class: `prob${cls === image.cls ? " truth" : ""}` },
        GD.el("div", {}, GD.el("span", { text: `${cls === image.cls ? "✓ " : ""}${GD.className(cls)}` }), GD.el("span", { text: GD.pct(probability) })),
        GD.el("div", { class: "bar" }, GD.el("i", { style: `width:${Math.max(0.5, probability * 100)}%` })))));
  });
  detail.replaceChildren(
    GD.el("div", { class: "ex-head" }, GD.picture(i, "photo"),
      GD.el("div", {}, GD.el("div", { class: "muted", text: "True class" }), GD.el("div", { class: "big", text: GD.className(image.cls) }),
        GD.el("div", { class: "muted", text: `Test photo ${image.file}` }),
        image.dup && GD.el("span", { class: "chip warn", text: "near-duplicate of a training photo" }),
        GD.el("p", { class: "muted", text: "Top five guesses stored from the evaluation run. This is not live prediction." }))),
    GD.el("div", { class: "preds" }, columns));
};
/* change the photo without redrawing the list, so its scroll position stays */
GD.selectPhoto = function () {
  const state = GD.errorsState();
  const list = GD.$("#ex-list");
  if (!list) return;
  GD.$$("[data-image]", list).forEach((node) => {
    const chosen = Number(node.dataset.image) === state.image;
    node.setAttribute("aria-selected", String(chosen));
    if (chosen) node.scrollIntoView({ block: "nearest" });
  });
  GD.drawPhoto(GD.$("#ex-detail"), state);
};
GD.stepPhoto = function (delta) {
  const state = GD.errorsState();
  const list = GD.matching(state);
  if (!list.length) return;
  const at = Math.max(0, list.indexOf(state.image));
  state.image = list[(at + delta + list.length) % list.length];
  GD.selectPhoto();
};

function classesTab(root, state) {
  const support = GD.data.classes.map(() => 0);
  GD.data.images.forEach((image) => { support[image.cls] += 1; });
  const rows = GD.data.classes.map((name, i) => {
    const [g1, g2, g3] = ["g1", "g2", "g3"].map((arm) => GD.headline(arm).recall[i]);
    return { i, name, n: support[i], g1, g2, g3, gain: g3 - g2 };
  });
  const sorts = {
    name: (a, b) => a.name.localeCompare(b.name), gain: (a, b) => b.gain - a.gain, hard: (a, b) => (a.g3 + a.g2 + a.g1) - (b.g3 + b.g2 + b.g1),
    g1: (a, b) => b.g1 - a.g1, g2: (a, b) => b.g2 - a.g2, g3: (a, b) => b.g3 - a.g3,
  };
  rows.sort(sorts[state.sort]);
  root.appendChild(GD.el("div", { class: "controls" },
    GD.segmented("sort", [["gain", "Biggest 2025 gain"], ["hard", "Hardest"], ["g3", "Best for 2025"], ["name", "A to Z"]], state.sort, (v) => { state.sort = v; GD.refresh(); }, "Order")));
  const cell = (value, arm) => GD.el("td", { class: "heat" }, GD.el("i", { style: `--c:var(--${arm});opacity:${(value * 0.42).toFixed(2)}` }), GD.el("span", { text: `${Math.round(value * 100)}%` }));
  root.appendChild(GD.card("Share of each class's test photos that are recognised", "4–5 photos per class, so one photo moves a score by 20–25 points",
    GD.el("div", { class: "scroll-x" }, GD.el("table", { class: "t" },
      GD.el("thead", {}, GD.el("tr", {}, ["Class", "Test photos", GD.genName("g1"), GD.genName("g2"), GD.genName("g3"), "2025 − 2022"].map((t, k) => GD.el("th", { class: k ? "num" : null, text: t })))),
      GD.el("tbody", {}, rows.map((r) => GD.el("tr", {},
        GD.el("td", {}, GD.el("button", { type: "button", class: "btn", "data-nav": "errors", onclick: () => { Object.assign(state, { tab: "explorer", cls: String(r.i), filter: "all" }); GD.refresh(); }, text: r.name })),
        GD.el("td", { class: "num", text: r.n }), cell(r.g1, "g1"), cell(r.g2, "g2"), cell(r.g3, "g3"),
        GD.el("td", { class: "num", text: GD.pts(r.gain) })))))))).classList.add("long"); // may break across printed pages
}

function pairsTab(root) {
  const example = (cls) => GD.data.images.findIndex((image) => image.cls === cls);
  root.appendChild(GD.el("div", { class: "grid cols-3" }, ["g1", "g2", "g3"].map((arm) => GD.card(GD.genName(arm), GD.headline(arm).label,
    GD.el("ul", { class: "pairlist" }, GD.data.confusions[arm].map(([actual, guess, count]) => GD.el("li", {},
      GD.photos.images && GD.picture(example(actual)), GD.photos.images && GD.icon("right"), GD.photos.images && GD.picture(example(guess)),
      GD.el("span", {}, GD.el("b", { text: GD.className(actual) }), ` taken for ${GD.className(guess)}`),
      GD.el("span", { class: "times", text: `×${count}` }))))))));
  root.appendChild(GD.el("p", { class: "muted", text: "Counts add up the five seeds. Small photos, where shown, are examples of each class." }));
}

function gradcamTab(root, state) {
  const names = [...new Set(GD.data.gradcam.map((c) => c.model))];
  if (!names.length) { root.appendChild(GD.card(null, null, GD.el("p", { class: "muted", text: "No Grad-CAM cases are stored." }))); return; }
  if (!names.includes(state.grad)) state.grad = names[0];
  const label = (name) => { const m = GD.data.models.find((x) => x.arm === "g3" && x.model === name); return m ? m.label : name; };
  root.appendChild(GD.segmented("grad", names.map((n) => [n, label(n)]), state.grad, (v) => { state.grad = v; GD.refresh(); }, "Network"));
  const source = GD.photos.gradcam && GD.photos.gradcam[state.grad];
  root.appendChild(GD.card("Grad-CAM: the areas that drove each answer (seed 0)", source ? "click the figure to enlarge" : "",
    source
      ? GD.el("img", { class: "figure-img", src: source, alt: `Grad-CAM for ${label(state.grad)}`, "data-zoom": "1", onclick: () => GD.zoom(source) })
      : GD.el("p", { class: "muted", text: `The heat-map figure contains dataset photos, so it is only in the viva copy. It is also at results/figures/gradcam_${state.grad}_s0.png.` })));
  root.appendChild(GD.card("The cases in the figure", "click a row to open the photo",
    GD.el("div", { class: "scroll-x" }, GD.el("table", { class: "t" },
      GD.el("thead", {}, GD.el("tr", {}, ["Result", "True class", "Predicted", "Confidence", ""].map((t) => GD.el("th", { text: t })))),
      GD.el("tbody", {}, GD.data.gradcam.filter((c) => c.model === state.grad).map((c) => GD.el("tr", {},
        GD.el("td", {}, GD.el("span", { class: `chip ${c.true === c.pred ? "good" : "bad"}`, text: c.true === c.pred ? "right" : "wrong" })),
        GD.el("td", { text: GD.className(c.true) }), GD.el("td", { text: GD.className(c.pred) }), GD.el("td", { text: GD.pct(c.conf) }),
        GD.el("td", {}, GD.el("button", { type: "button", class: "btn", "data-nav": "errors", onclick: () => GD.openPhoto(c.image, 0), text: "Open" })))))))));
}
