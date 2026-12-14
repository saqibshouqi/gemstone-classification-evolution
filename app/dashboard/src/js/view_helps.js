/* What made the difference inside each generation, and what would have flattered the scores. */
GD.find = (arm, model, mode) => GD.data.models.find((m) => m.arm === arm && m.model === model && m.mode === mode);

GD.register("helps", {
  nav: "What helps",
  title: "What actually made the difference?",
  answer() {
    return "Local regions and many trees lifted 2015; colour carried 2022; fine-tuning drives 2025. Shortcuts would have changed little here.";
  },
  draw(root) {
    const state = GD.state.helps || (GD.state.helps = { where: "g1" });
    root.appendChild(GD.segmented("part", [["g1", GD.genName("g1")], ["g2", GD.genName("g2")], ["g3", GD.genName("g3")], ["short", "Shortcuts"]],
      state.where, (value) => { state.where = value; GD.refresh(); }));
    ({ g1: partOne, g2: partTwo, g3: partThree, short: partShortcuts })[state.where](root);
  },
});

const missing = () => GD.card(null, null, GD.el("p", { class: "muted", text: "These results are not available." }));
const top1 = (m) => m.stats.test.top1;

function partOne(root) {
  const { ladder, ring, committee } = GD.data.sweeps;
  if (!ladder || !ring || !committee) { root.appendChild(missing()); return; }
  const names = { "dt-allpix": "One tree, whole image", "pdt-allpix": "Pruned tree, whole image", "dt-rings400": "One tree, 400-px rings", "random16-rings400": "16 trees, random subsets", "hh16-rings400": "16 trees, Half&Half" };
  const rows = ladder.map((r) => ({ label: names[r.model] || r.model, value: r.cv_acc, colour: "var(--g1)", tip: [names[r.model] || r.model, `${GD.pct(r.cv_acc)} ± ${GD.num(r.cv_acc_std)} across folds`] }));
  root.appendChild(GD.card("Building the 2015 pipeline up, step by step", "cross-validation on the training photos, not the test set",
    GD.chartBox("ladder", (box) => GD.barChart(box, { rows, max: 1, deltas: true }))));

  const order = ["all", "3200", "1600", "800", "400", "200"];
  const ringPoints = order.map((size, i) => [i, (ring.find((r) => r.ring_size === size) || {}).cv_acc]).filter((p) => p[1] !== undefined);
  const sizes = [1, 2, 4, 8, 16, 32];
  const series = (selection) => sizes.map((n, i) => [i, (committee.find((r) => r.selection === selection && Number(r.n_trees) === n) || {}).cv_acc]).filter((p) => p[1] !== undefined);
  root.appendChild(GD.el("div", { class: "grid cols-2" },
    GD.card("Smaller rings score higher", "one tree, cross-validation",
      GD.chartBox("ring size", (box) => GD.lineChart(box, { height: 230, x: [-0.2, 5.2], y: [0.3, 0.8], yTicks: GD.ticks(0.3, 0.8, 0.1), xTicks: order.map((s, i) => [i, s === "all" ? "whole" : `${s} px`]), xLabel: "ring size", series: [{ colour: "var(--g1)", points: ringPoints, dots: true, area: true }],
        tip: (i) => [order[i] === "all" ? "Whole image" : `${order[i]}-pixel rings`, `${GD.pct(ringPoints[i][1])} cross-validation accuracy`] })),
      GD.el("p", { class: "muted", text: "The final models use 400-px rings, although 200-px rings scored higher in cross-validation." })),
    GD.card("More trees help, by less each time", "400-px rings, cross-validation",
      GD.el("div", { class: "legend" }, GD.el("span", {}, GD.el("i", { class: "key line", style: "--c:var(--g1)" }), "Half&Half"), GD.el("span", {}, GD.el("i", { class: "key line", style: "--c:var(--text-3)" }), "random subsets (dashed)")),
      GD.chartBox("committee size", (box) => GD.lineChart(box, { height: 230, x: [-0.2, 5.2], y: [0.3, 0.8], yTicks: GD.ticks(0.3, 0.8, 0.1), xTicks: sizes.map((n, i) => [i, String(n)]), xLabel: "trees in the committee",
        series: [{ colour: "var(--g1)", points: series("halfhalf"), dots: true, area: true }, { colour: "var(--text-3)", points: series("random"), dots: true, dash: "5 4" }],
        tip: (i) => [`${sizes[i]} tree${sizes[i] > 1 ? "s" : ""}`, `Half&Half ${GD.pct(series("halfhalf")[i][1])}`, `Random ${GD.pct(series("random")[i][1])}`] })))));
}

function partTwo(root) {
  const variants = [["rf_rgb8", "Colour histogram only"], ["rf_lbp8_r1", "Texture (LBP) only"], ["rf", "Colour + texture"]];
  const rows = variants.map(([name, label]) => [GD.find("g2", name, "labelfree"), label]).filter(([m]) => m)
    .map(([m, label]) => ({ label, value: top1(m), colour: "var(--g2)", tip: [label, `${GD.pct(top1(m))} on the test set (Random Forest, label-free masks)`] }));
  if (rows.length < 3) { root.appendChild(missing()); return; }
  root.appendChild(GD.card("Colour does almost all the work", "Random Forest, test set, label-free masks",
    GD.chartBox("features", (box) => GD.barChart(box, { rows, max: 1 }))));
}

function partThree(root) {
  const names = ["resnet18", "resnet50", "convnext_small", "convnext_small_cbam", "mobilenetv2", "densenet169"];
  const rows = names.map((n) => GD.find("g3", n, "rgb")).filter(Boolean).map((m) => ({
    label: m.label, colour: GD.colour(m), value: top1(m), lo: m.stats.test.lo, hi: m.stats.test.hi,
    tip: [m.label, `${GD.pct(top1(m))} (95% interval ${GD.num(m.stats.test.lo)} to ${GD.num(m.stats.test.hi)})`, m.family === "g2deep" ? "Pretrained, frozen: only a new output layer is trained" : "Fine-tuned on gemstones"],
  }));
  const plain = GD.find("g3", "convnext_small", "rgb");
  const cbam = GD.find("g3", "convnext_small_cbam", "rgb");
  root.appendChild(GD.card("Fine-tuning matters; which network matters much less", "test set, mean of 5 seeds",
    GD.el("div", { class: "legend" }, GD.el("span", {}, GD.el("i", { class: "key", style: "--c:var(--g2)" }), "frozen pretrained ResNet"), GD.el("span", {}, GD.el("i", { class: "key", style: "--c:var(--g3)" }), "fine-tuned")),
    GD.chartBox("deep models", (box) => GD.dotChart(box, { groups: [{ rows }], rowHeight: 28 })),
    plain && cbam && GD.el("p", { class: "muted", text: `Adding the CBAM attention module to ConvNeXt-S changes accuracy by ${GD.pts(top1(cbam) - top1(plain))} points.` })));
}

function partShortcuts(root) {
  const pairs = GD.data.models.filter((m) => m.mode === "labelfree" && m.family !== "g2abl")
    .map((m) => [m, GD.find(m.arm, m.model, "published")]).filter(([, oracle]) => oracle);
  const rows = pairs.sort((a, b) => top1(b[0]) - top1(a[0])).map(([free, oracle]) => ({
    label: free.label, a: top1(free), b: top1(oracle), colour: GD.colour(free),
    tip: [free.label, `Label-free ${GD.pct(top1(free))}`, `Oracle ${GD.pct(top1(oracle))}`],
  }));
  root.appendChild(GD.card("Shortcut 1: choosing each mask with knowledge of the true class", "filled: honest (label-free) · ring: oracle · right: change in points",
    GD.chartBox("mask gap", (box) => GD.dumbbell(box, { rows, label: "label-free against oracle masks" }))));
  root.appendChild(GD.card("Shortcut 2: test photos that are near-duplicates of training photos", `${GD.data.meta.duplicates} photos were flagged and removed`,
    GD.el("div", { class: "scroll-x" }, GD.el("table", { class: "t" },
      GD.el("thead", {}, GD.el("tr", {}, ["Headline model", `All ${GD.data.meta.test}`, "Without them", "Change"].map((t, i) => GD.el("th", { class: i ? "num" : null, text: t })))),
      GD.el("tbody", {}, ["g1", "g2", "g3"].map((arm) => {
        const m = GD.headline(arm);
        return GD.el("tr", {}, GD.el("td", { text: `${GD.genName(arm)} · ${m.label}` }), GD.el("td", { class: "num", text: GD.pct(m.stats.test.top1) }),
          GD.el("td", { class: "num", text: GD.pct(m.stats.test_no_dup.top1) }), GD.el("td", { class: "num", text: GD.pts(m.stats.test_no_dup.top1 - m.stats.test.top1) }));
      }))))));
}
