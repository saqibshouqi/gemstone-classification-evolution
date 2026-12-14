/* Are the gaps real? Headline pairs, then any two models. */
GD.verdictOf = function (seeds) {
  const k = seeds.filter((s) => s.p < 0.05).length;
  if (k === seeds.length) return { tone: "real", text: "clear gap", k };
  if (k === 0) return { tone: "tied", text: "statistically tied", k };
  return { tone: "mixed", text: "uncertain", k };
};
GD.pairSentence = function (pair) {
  const v = GD.verdictOf(pair.test.seeds);
  const [a, b] = [GD.data.generations[pair.a].year, GD.data.generations[pair.b].year];
  const better = pair.test.diff >= 0 ? [b, a] : [a, b];
  if (v.tone === "real") return `${better[0]} beats ${better[1]} on all ${v.k} seeds`;
  if (v.tone === "tied") return `${a} and ${b} cannot be told apart`;
  return `${better[0]} is ahead of ${better[1]} on ${v.k} of ${pair.test.seeds.length} seeds only`;
};

GD.register("gaps", {
  nav: "Gaps real?",
  title: "Are the gaps real, or just luck of the test set?",
  answer() {
    const find = (a, b) => GD.data.comparisons.find((c) => c.a === a && c.b === b);
    return `${GD.pairSentence(find("g2", "g3"))}; ${GD.pairSentence(find("g1", "g2"))}.`;
  },
  draw(root) {
    const state = GD.state.gaps || (GD.state.gaps = { a: GD.data.headline.g2, b: GD.data.headline.g3, seed: 0, where: "test", all: false });
    const year = (arm) => GD.data.generations[arm].year;

    const mark = { real: "check", tied: "equal", mixed: "alert" };
    root.appendChild(GD.el("div", { class: "grid cols-3" }, GD.data.comparisons.map((pair) => {
      const r = pair.test;
      const v = GD.verdictOf(r.seeds);
      return GD.el("section", { class: `card pair ${v.tone}`, style: `--a:var(--${pair.a});--b:var(--${pair.b})` },
        GD.el("div", { class: "card-head" }, GD.el("h2", { text: `${year(pair.b)} against ${year(pair.a)}` }),
          GD.el("span", { class: `chip ${v.tone}` }, GD.icon(mark[v.tone]), v.text)),
        GD.el("div", { class: "versus" }, GD.gem(`var(--${pair.b})`), GD.headline(pair.b).label, ` ${GD.pct(r.accB)}`),
        GD.el("div", { class: "versus" }, GD.gem(`var(--${pair.a})`), GD.headline(pair.a).label, ` ${GD.pct(r.accA)}`),
        GD.el("div", { class: "diff" }, GD.pts(r.diff), GD.el("small", { text: "points" })),
        GD.el("div", { class: "muted", text: `95% interval ${GD.pts(r.lo)} to ${GD.pts(r.hi)} (paired bootstrap)` }),
        GD.el("div", { class: "seed-dots" }, r.seeds.map((s) => GD.el("div", { class: `seed-dot${s.p < 0.05 ? " sig" : ""}`, title: s.p < 0.05 ? "significant at 0.05" : "not significant" },
          GD.el("i", {}, GD.icon(s.p < 0.05 ? "check" : "equal")), GD.el("span", { text: `seed ${s.seed}` }),
          GD.el("small", { text: `p ${s.p < 0.0001 ? "" : "= "}${GD.pval(s.p)}` })))));
    })));

    const rows = GD.data.comparisons.map((pair) => ({
      label: `${year(pair.b)} − ${year(pair.a)}`, diff: pair.test.diff, lo: pair.test.lo, hi: pair.test.hi,
      clear: pair.test.lo > 0 || pair.test.hi < 0,
      tip: [`${year(pair.b)} minus ${year(pair.a)}: ${GD.pts(pair.test.diff)} points`, `95% interval ${GD.pts(pair.test.lo)} to ${GD.pts(pair.test.hi)}`,
        pair.test.lo > 0 || pair.test.hi < 0 ? "Interval does not reach zero" : "Interval includes zero: could be no gap at all"],
    }));
    root.appendChild(GD.card("Size of each gap", "green: the 95% interval stays clear of zero",
      GD.chartBox("difference chart", (box) => GD.diffChart(box, { rows }))));

    root.appendChild(compareCard(state));
  },
});

function compareCard(state) {
  const groups = ["g1", "g2", "g3"].map((arm) => ({
    group: GD.genName(arm),
    options: GD.data.models.filter((m) => m.arm === arm).map((m) => [m.id, GD.fullName(m)]),
  }));
  const set = (name) => (value) => { state[name] = name === "seed" ? Number(value) : value; state.all = false; GD.refresh(); };
  const [a, b] = [GD.model(state.a), GD.model(state.b)];
  const seeds = a.seeds.filter((s) => b.seeds.includes(s));
  if (!seeds.includes(state.seed)) state.seed = seeds[0];
  const run = (seed) => GD.mcnemar(a.bits[a.seeds.indexOf(seed)], b.bits[b.seeds.indexOf(seed)], GD.keep(state.where));
  const here = run(state.seed);
  const perSeed = seeds.map((seed) => ({ seed, ...run(seed) }));
  const significant = perSeed.filter((s) => s.p < 0.05).length;
  const lead = (here.bOnly - here.aOnly) / here.n;
  const winner = lead === 0 ? null : lead > 0 ? b : a;
  const loser = winner === b ? a : b;

  let sentence;
  if (state.a === state.b) sentence = "Both sides are the same model, so there is nothing to compare.";
  else if (!winner) sentence = `Both get the same number of photos right (seed ${state.seed}).`;
  else {
    sentence = `${GD.fullName(winner)} is ahead of ${GD.fullName(loser)} by ${Math.abs(lead * 100).toFixed(1)} points on seed ${state.seed}. `
      + (here.p < 0.05 ? "A gap this lopsided is unlikely to be chance." : "A gap like this could easily be chance.")
      + ` It passes the test on ${significant} of ${seeds.length} seeds.`;
  }

  const differ = [];
  const ia = a.seeds.indexOf(state.seed);
  const ib = b.seeds.indexOf(state.seed);
  const include = GD.keep(state.where);
  GD.data.images.forEach((image, i) => {
    if (include && !include(i)) return;
    if (a.bits[ia][i] !== b.bits[ib][i]) differ.push(i);
  });
  const onlyB = differ.filter((i) => b.bits[ib][i] === "1");
  const onlyA = differ.filter((i) => b.bits[ib][i] !== "1");
  /* show up to twelve, taking from both sides so neither model's wins are hidden */
  const fromA = Math.min(onlyA.length, Math.max(6, 12 - onlyB.length));
  const shown = state.all ? [...onlyB, ...onlyA] : [...onlyB.slice(0, 12 - fromA), ...onlyA.slice(0, fromA)];

  const tile = (value, text) => GD.el("div", { class: "tile" }, GD.el("b", { text: value }), GD.el("span", { text }));
  return GD.card("Compare any two models", "exact McNemar test on the same photos",
    GD.el("div", { class: "controls" },
      GD.select("model-a", groups, state.a, set("a"), "A"),
      GD.select("model-b", groups, state.b, set("b"), "B"),
      GD.select("seed", seeds.map((s) => [s, `seed ${s}`]), state.seed, set("seed"), "Run"),
      GD.segmented("cmp-where", [["test", `All ${GD.data.meta.test}`], ["test_no_dup", "Without near-duplicates"]], state.where, set("where"))),
    GD.el("div", { class: "matrix" },
      tile(here.both, "photos both get right"), tile(here.aOnly, "only A gets right"),
      tile(here.bOnly, "only B gets right"), tile(here.neither, "both get wrong")),
    GD.el("p", { class: `verdict${here.p < 0.05 ? " real" : ""}` }, GD.icon(here.p < 0.05 ? "check" : "equal"),
      GD.el("b", { text: `p ${here.p < 0.0001 ? "" : "= "}${GD.pval(here.p)}` }), GD.el("span", { text: sentence })),
    differ.length > 0 && GD.el("div", { class: "card-head", style: "margin-top:12px" }, GD.el("h3", { text: `The ${differ.length} photos they disagree on` }),
      differ.length > 12 && GD.el("button", { type: "button", class: "btn", "data-test": "show-all", onclick: () => { state.all = !state.all; GD.refresh(); }, text: state.all ? "Show fewer" : "Show all" })),
    GD.el("div", { class: "gallery" }, shown.map((i) => {
      const bRight = b.bits[ib][i] === "1";
      const wrong = bRight ? a.pred[ia][i] : b.pred[ib][i];
      return GD.el("button", { type: "button", class: "shot", "data-nav": "errors", onclick: () => GD.openPhoto(i, state.seed) },
        GD.picture(i), GD.el("div", {}, GD.el("b", { text: GD.className(GD.data.images[i].cls) })),
        GD.el("div", { class: bRight ? "ok" : "no", text: bRight ? "only B right" : "only A right" }),
        GD.el("div", { class: "muted", text: `${bRight ? "A" : "B"} said ${GD.className(wrong)}` }));
    })));
}
