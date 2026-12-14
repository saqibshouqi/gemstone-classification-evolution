/* Confidence: rejecting doubtful photos, and whether stated confidence means what it says. */
GD.atCoverage = (model, percent) => {
  const k = Math.max(1, Math.round((percent / 100) * GD.data.meta.test));
  return { k, accuracy: model.coverage[k - 1] };
};

GD.register("trust", {
  nav: "Trust",
  title: "Can a model be trusted when it says it is sure?",
  answer() {
    const model = GD.headline("g3");
    return `If ${model.label} answers only its most confident 80% of photos, accuracy rises from ${GD.pct(model.stats.test.top1)} to ${GD.pct(GD.atCoverage(model, 80).accuracy)}.`;
  },
  draw(root) {
    const state = GD.state.trust || (GD.state.trust = { coverage: 80 });
    const arms = ["g1", "g2", "g3"];
    const total = GD.data.meta.test;

    const label = GD.el("div", { class: "slider-label" });
    const readout = GD.el("div", { class: "readout" });
    const chart = GD.chartBox("coverage chart", (box) => {
      const first = Math.round(total * 0.1);
      const points = (model) => model.coverage.slice(first - 1).map((v, i) => [(first + i) / total, v]);
      const marker = GD.atCoverage(GD.headline("g3"), state.coverage).k / total;
      GD.lineChart(box, {
        height: 270, x: [0.1, 1], y: [0.3, 1], yTicks: GD.ticks(0.3, 1, 0.1), marker,
        xTicks: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((v) => [v / 100, `${v}%`]),
        xLabel: "share of photos the model answers, most confident first",
        series: arms.map((arm) => ({ name: GD.genName(arm), colour: `var(--${arm})`, area: arm === "g3", points: points(GD.headline(arm)) })),
        tip: (at) => {
          const k = Math.round(at * total);
          return [`Answering ${k} of ${total} photos`, ...arms.map((arm) => `${GD.genName(arm)}: ${GD.pct(GD.headline(arm).coverage[k - 1])} right`)];
        },
      });
    });
    const update = () => {
      const { k } = GD.atCoverage(GD.headline("g3"), state.coverage);
      label.replaceChildren(GD.el("span", { text: `Answer only the most confident ${state.coverage}% of photos` }),
        GD.el("span", { text: `${k} answered · ${total - k} passed to a human` }));
      readout.replaceChildren(...arms.map((arm) => {
        const model = GD.headline(arm);
        const gain = GD.atCoverage(model, state.coverage).accuracy - model.stats.test.top1;
        const accuracy = GD.atCoverage(model, state.coverage).accuracy;
        return GD.el("div", { class: "tile" }, GD.ring(accuracy, `var(--${arm})`, GD.pct(accuracy)),
          GD.el("div", {}, GD.el("strong", { text: GD.genName(arm) }), GD.el("span", { text: model.label }),
            GD.el("span", { text: `${GD.pts(gain)} points against answering everything` })));
      }));
    };
    const slider = GD.el("input", {
      type: "range", min: "30", max: "100", step: "1", value: state.coverage, "data-test": "coverage", "aria-label": "share of photos answered",
      oninput: (event) => { state.coverage = Number(event.target.value); fill(); update(); chart.draw(); },
    });
    const fill = () => slider.style.setProperty("--fill", `${((state.coverage - 30) / 70) * 100}%`);
    fill();
    update();
    root.appendChild(GD.card("Let the model say “not sure”", "accuracy on the photos it chooses to answer", label, slider, readout,
      GD.el("div", { class: "legend" }, arms.map((arm) => GD.el("span", {}, GD.el("i", { class: "key line", style: `--c:var(--${arm})` }), GD.genName(arm)))),
      chart));

    root.appendChild(GD.card("Does “90% sure” mean right 90% of the time?",
      `bars on the dashed line are honest · ${GD.data.meta.eceBins} confidence bins, all seeds`,
      GD.el("div", { class: "grid cols-3" }, arms.map((arm) => {
        const model = GD.headline(arm);
        return GD.el("div", {}, GD.el("div", { class: "model-head" }, GD.gem(`var(--${arm})`), GD.el("h3", { text: `${GD.genName(arm)} · ${model.label}` })),
          GD.el("div", { class: "muted", text: `calibration error ${GD.pct(model.stats.test.ece)} (lower is better)` }),
          GD.chartBox(`reliability ${arm}`, (box) => GD.reliability(box, model.calibration, `var(--${arm})`, `reliability of ${model.label}`)));
      })),
      GD.el("p", { class: "muted", text: "Bars above the line: the model is better than it claims. Bars below it: the model is over-confident." })));

    const median = (values) => [...values].sort((a, b) => a - b)[Math.floor(values.length / 2)];
    const odd = GD.data.models.filter((m) => m.family === "g3" && m.seedTop1.some((v) => median(m.seedTop1) - v > 0.08));
    if (!odd.length) return;
    root.appendChild(GD.card("One training run to be careful with", "the same model, five random seeds",
      odd.map((m) => GD.el("div", {}, GD.el("h3", { text: m.label }),
        GD.el("div", { class: "seeds" }, m.seeds.map((seed, i) => GD.el("span", { class: "seed", text: `seed ${seed}: ${GD.pct(m.seedTop1[i])}` }))),
        GD.el("p", { class: "muted", text: `Its average of ${GD.pct(m.stats.test.top1)} is pulled down by one weak run. The headline 2025 model, ${GD.headline("g3").label}, varies by ±${GD.num(GD.headline("g3").stats.test.top1sd)} points between seeds.` }),
        m.model === "densenet169" && GD.data.replication && GD.el("p", { class: "muted", text: `A second, separately written DenseNet169 script in the repository scored ${GD.pct(GD.data.replication.top1)} on the same ${GD.data.replication.n} photos (one seed).` })))));
  },
});
