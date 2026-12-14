/* Leaderboard: every model, with switches for metric, masks and test set. */
GD.FAMILIES = [
  ["g1", "2015 · colour statistics + tree committees"],
  ["g2", "2022 · engineered features, classical classifiers"],
  ["g2deep", "2022 · frozen deep baselines"],
  ["g3", "2025 · fine-tuned networks"],
];
GD.METRICS = {
  top1: ["Top-1 accuracy", "top1", "top1sd"], top5: ["Top-5 accuracy", "top5", "top5sd"],
  f1: ["Macro-F1", "f1", "f1sd"], ece: ["Calibration error", "ece", "ecesd"],
};
GD.paperValue = function (model) {
  const anchor = GD.data.reference.anchor.find((a) => a.id === model.id);
  if (anchor) return anchor.paper / 100;
  const other = GD.data.reference.kamatar[model.id];
  return other === undefined ? null : other / 100;
};

GD.register("results", {
  nav: "Results",
  title: "How accurate is every model?",
  answer() {
    const best = (family) => GD.data.models.filter((m) => m.family === family && m.mode !== "published")
      .sort((a, b) => b.stats.test.top1 - a.stats.test.top1)[0];
    const tuned = best("g3");
    const classical = best("g2");
    return `${tuned.label} leads at ${GD.pct(tuned.stats.test.top1)}. ${classical.label} is the best 2022 classical model at ${GD.pct(classical.stats.test.top1)}.`;
  },
  draw(root) {
    const state = GD.state.results || (GD.state.results = { metric: "top1", masks: "labelfree", where: "test", paper: false, sort: "value", dir: -1 });
    const [metricName, key, sdKey] = GD.METRICS[state.metric];
    const set = (name) => (value) => { state[name] = value; GD.refresh(); };
    const inMode = (m) => m.mode === "rgb" || state.masks === "both" || m.mode === state.masks;
    const models = GD.data.models.filter((m) => m.family !== "g2abl" && inMode(m));
    const stat = (m) => m.stats[state.where];
    const lowerIsBetter = state.metric === "ece";
    const paperOn = state.paper && state.metric === "top1";

    const groups = GD.FAMILIES.map(([family, title]) => {
      const members = models.filter((m) => m.family === family);
      const names = [...new Set(members.map((m) => m.model))];
      const rows = names.map((name) => {
        const runs = members.filter((m) => m.model === name);
        const solid = runs.find((m) => m.mode !== "published");
        const oracle = runs.find((m) => m.mode === "published");
        const main = solid || oracle;
        const s = stat(main);
        const whisker = state.metric === "top1" ? [s.lo, s.hi] : [s[key] - s[sdKey], s[key] + s[sdKey]];
        return {
          label: main.label, colour: GD.colour(main), bold: GD.data.headline[main.arm] === main.id,
          value: solid ? s[key] : null, lo: whisker[0], hi: whisker[1],
          ring: oracle ? stat(oracle)[key] : null,
          ref: paperOn ? GD.paperValue(main) : null,
          sortBy: s[key],
          tip: [main.label,
            solid && `${metricName}: ${GD.pct(stat(solid)[key])} (${GD.modeName(solid.mode)})`,
            oracle && `${metricName}: ${GD.pct(stat(oracle)[key])} (oracle masks)`,
            state.metric === "top1" && `95% interval ${GD.num(s.lo)} to ${GD.num(s.hi)}`,
            `± ${GD.num(s[sdKey])} across ${main.seeds.length} seeds`,
            paperOn && GD.paperValue(main) !== null && `Paper reported ${GD.pct(GD.paperValue(main))}`],
        };
      }).sort((a, b) => (lowerIsBetter ? a.sortBy - b.sortBy : b.sortBy - a.sortBy));
      return { title, rows };
    });
    const top = Math.max(...models.map((m) => stat(m)[key] + stat(m)[sdKey]));
    const domain = state.metric === "ece" ? [0, Math.ceil(top * 10) / 10] : [0, 1];

    root.appendChild(GD.el("div", { class: "controls" },
      GD.segmented("metric", [["top1", "Top-1"], ["top5", "Top-5"], ["f1", "Macro-F1"], ["ece", "Calibration error"]], state.metric, set("metric"), "Measure"),
      GD.segmented("masks", [["labelfree", "Label-free"], ["published", "Oracle"], ["both", "Both"]], state.masks, set("masks"), "Masks"),
      GD.segmented("where", [["test", `All ${GD.data.meta.test}`], ["test_no_dup", `Without near-duplicates (${GD.data.meta.test - GD.data.meta.duplicates})`]], state.where, set("where"), "Test photos"),
      state.metric === "top1" && GD.el("label", { class: "check" },
        GD.el("input", { type: "checkbox", checked: state.paper, "data-test": "paper", onchange: (e) => set("paper")(e.target.checked) }), "Show paper figures")));

    const legend = GD.el("div", { class: "legend" },
      GD.el("span", {}, GD.el("i", { class: "key" }), "label-free masks or whole photo"),
      state.masks !== "labelfree" && GD.el("span", {}, GD.el("i", { class: "key ring" }), "oracle masks (picked using the true class)"),
      paperOn && GD.el("span", {}, GD.el("i", { class: "key tick" }), "reported in the paper"),
      GD.el("span", { class: "muted", text: state.metric === "top1" ? "bar: 95% interval" : "bar: ± 1 SD across seeds" }),
      lowerIsBetter && GD.el("span", { class: "muted", text: "lower is better" }));
    const chart = GD.chartBox("results chart", (box) => GD.dotChart(box, { groups, domain, label: metricName }));
    root.appendChild(GD.card(metricName, "mean of 5 seeds · bold name: headline model", legend, chart));

    const columns = [
      ["label", "Model", (m) => m.label], ["gen", "Generation", (m) => GD.genName(m.family === "g2deep" ? "g2" : m.arm)],
      ["mode", "Input", (m) => GD.modeName(m.mode)], ["value", "Top-1 ± SD", (m) => stat(m).top1],
      ["lo", "95% interval", (m) => stat(m).lo], ["top5", "Top-5", (m) => stat(m).top5],
      ["f1", "Macro-F1", (m) => stat(m).f1], ["ece", "Calib. error", (m) => stat(m).ece],
    ];
    const accessor = columns.find((c) => c[0] === state.sort)[2];
    const sorted = [...models].sort((a, b) => {
      const [x, y] = [accessor(a), accessor(b)];
      return (x < y ? -1 : x > y ? 1 : 0) * state.dir;
    });
    const sortBy = (name) => { state.dir = state.sort === name ? -state.dir : (name === "label" || name === "gen" || name === "mode" || name === "ece" ? 1 : -1); state.sort = name; GD.refresh(); };
    const table = GD.el("table", { class: "t" },
      GD.el("thead", {}, GD.el("tr", {}, columns.map(([name, title], i) => GD.el("th", { class: i > 2 ? "num" : null },
        GD.el("button", { type: "button", "data-test": `sort-${name}`, "aria-pressed": String(state.sort === name), onclick: () => sortBy(name), text: `${title}${state.sort === name ? (state.dir > 0 ? " ▲" : " ▼") : ""}` }))))),
      GD.el("tbody", {}, sorted.map((m) => {
        const s = stat(m);
        return GD.el("tr", {},
          GD.el("td", {}, GD.el("i", { class: "swatch", style: `--c:${GD.colour(m)}` }), m.label, " ", GD.data.headline[m.arm] === m.id && GD.el("span", { class: "chip neutral", text: "headline" })),
          GD.el("td", { text: columns[1][2](m) }), GD.el("td", { text: GD.modeName(m.mode) }),
          GD.el("td", { class: "num meter", style: `--c:${GD.colour(m)};--v:${GD.num(s.top1)}%`, text: `${GD.num(s.top1)} ± ${GD.num(s.top1sd)}` }),
          GD.el("td", { class: "num", text: `${GD.num(s.lo)}–${GD.num(s.hi)}` }),
          GD.el("td", { class: "num", text: GD.num(s.top5) }), GD.el("td", { class: "num", text: GD.num(s.f1) }),
          GD.el("td", { class: "num", text: GD.num(s.ece) }));
      })));
    root.appendChild(GD.card("All figures", "click a column to sort", GD.el("div", { class: "scroll-x" }, table)));
  },
});
