/* The cards on this screen are plain HTML written at build time; only the chart is drawn here. */
GD.register("overview", {
  nav: "Overview",
  static: true,
  draw(section) {
    const box = GD.$("#ov-chart", section);
    GD.safe(box, (container) => {
      const rows = ["g1", "g2", "g3"].map((arm) => {
        const model = GD.headline(arm);
        const s = model.stats.test;
        return {
          label: GD.genName(arm), sub: model.label, colour: `var(--${arm})`, value: s.top1, lo: s.lo, hi: s.hi, bold: true,
          tip: [`${GD.genName(arm)}: ${model.label}`, `Top-1 ${GD.pct(s.top1)} (95% interval ${GD.num(s.lo)} to ${GD.num(s.hi)})`, `Top-5 ${GD.pct(s.top5)}`, GD.modeName(model.mode)],
        };
      });
      GD.dotChart(container, { groups: [{ rows }], rowHeight: window.innerHeight < 800 ? 50 : 62, labelWidth: 160, label: "Accuracy of the three generations" });
    }, "overview chart");
  },
});
