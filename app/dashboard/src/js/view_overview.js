/* The hero and cards are plain HTML written at build time; only the chart and photos are added here. */
/* in the copy with dataset photos, the drawn gems give way to real stones */
GD.HERO_STONES = ["Emerald", "Ruby", "Sapphire Blue", "Amethyst", "Citrine", "Aquamarine", "Tanzanite", "Rhodolite", "Tsavorite", "Spessartite"];
GD.heroPhotos = function (art) {
  if (!GD.photos.images || art.classList.contains("photos")) return;
  const picks = GD.HERO_STONES.map((name) => {
    const cls = GD.data.classes.indexOf(name);
    return GD.data.images.findIndex((image) => image.cls === cls);
  }).filter((i) => i >= 0);
  if (picks.length < 10) return;
  art.replaceChildren(...picks.map((i) => GD.el("button", {
    type: "button", class: "hero-photo", title: `${GD.className(GD.data.images[i].cls)} (open in the explorer)`, "data-nav": "errors", onclick: () => GD.openPhoto(i, 0),
  }, GD.picture(i))));
  art.classList.add("photos");
};

GD.register("overview", {
  nav: "Overview",
  static: true,
  draw(section) {
    const art = GD.$("#hero-art", section);
    try { GD.heroPhotos(art); } catch (error) { GD.report(error, "hero photos"); }
    const box = GD.$("#ov-chart", section);
    GD.safe(box, (container) => {
      const points = ["g1", "g2", "g3"].map((arm) => {
        const model = GD.headline(arm);
        const s = model.stats.test;
        return {
          year: GD.data.generations[arm].year, sub: model.label, colour: `var(--${arm})`, value: s.top1, lo: s.lo, hi: s.hi,
          tip: [`${GD.genName(arm)}: ${model.label}`, `Top-1 ${GD.pct(s.top1)} (95% interval ${GD.num(s.lo)} to ${GD.num(s.hi)})`, `Top-5 ${GD.pct(s.top5)}`, GD.modeName(model.mode)],
        };
      });
      GD.trendChart(container, { points, height: window.innerHeight <= 800 ? 172 : window.innerHeight < 980 ? 232 : 300, label: "Accuracy of the three generations by year" });
    }, "overview chart");
  },
});
