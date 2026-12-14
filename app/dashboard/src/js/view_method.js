/* How the comparison was run, what it cannot show, and the checks behind the numbers. */
GD.register("method", {
  nav: "Method",
  title: "How do we know these numbers are fair?",
  answer() {
    return "One fixed split, one scoring program and five seeds for every model, with the limits stated openly.";
  },
  draw(root) {
    const meta = GD.data.meta;
    const inside = GD.data.reference.anchor.filter((a) => a.inside).length;
    const forest = GD.headline("g2").stats.test.top1;
    const frozen = Math.max(0, ...GD.data.models.filter((m) => m.family === "g2deep").map((m) => m.stats.test.top1));

    root.appendChild(GD.el("div", { class: "grid cols-3" }, ["g1", "g2", "g3"].map((arm) => {
      const g = GD.data.generations[arm];
      return GD.card(`${g.tag} · ${g.year}`, g.paper, GD.el("div", { class: "model-head" }, GD.gem(`var(--${arm})`), GD.el("h3", { text: g.title })),
        GD.el("div", { class: "steps" }, g.steps.map((step) => GD.el("div", { class: "step", style: `--c:var(--${arm})`, text: step }))));
    })));

    const item = (text, mark = "check") => GD.el("li", {}, GD.icon(mark), GD.el("span", { text }));
    root.appendChild(GD.el("div", { class: "grid cols-2" },
      GD.card("Same conditions for everyone", null, GD.el("ul", { class: "plain" },
        item(`${meta.classes} gemstone classes; ${meta.train.toLocaleString("en-GB")} training and ${meta.test} test photos, fixed in advance.`),
        item("No model is tuned on the test photos: settings come from the papers, training folds or a validation fold."),
        item("Every model writes the same prediction file, scored by the same program."),
        item(`Five seeds per model; 95% bootstrap intervals; exact McNemar tests for paired comparisons.`),
        item("Headline results for 2015 and 2022 use label-free masks, so no true class leaks into the input."))),
      GD.card("What this cannot show", null, GD.el("ul", { class: "plain limits" },
        item(`Only ${meta.test} test photos, 4–5 per class: small differences are noise.`, "alert"),
        item("The headline models were chosen with the test scores in view, so read their accuracy as slightly optimistic.", "alert"),
        frozen > forest && item(`The 2022 headline is the Random Forest, the paper's best model. In our rebuild its frozen ResNet baselines score higher (up to ${GD.num(frozen)}% against ${GD.num(forest)}%).`, "alert"),
        item(`Our 2022 rebuild matches the paper on ${inside} of ${GD.data.reference.anchor.length} reference rows, so it is a partial reproduction.`, "alert"),
        item("The 2025 networks were trained on Colab; their weights are not in the repository, so this page shows stored predictions.", "alert"),
        item("Speed, model size and robustness to new lighting or backgrounds were not measured.", "alert")))));

    root.appendChild(GD.card("Does our 2022 rebuild match the 2022 paper?", `${inside} of ${GD.data.reference.anchor.length} paper figures fall inside our 95% interval`,
      GD.el("div", { class: "scroll-x" }, GD.el("table", { class: "t" },
        GD.el("thead", {}, GD.el("tr", {}, ["Model", "Paper", "Ours", "Our 95% interval", "Match"].map((t, i) => GD.el("th", { class: i && i < 4 ? "num" : null, text: t })))),
        GD.el("tbody", {}, GD.data.reference.anchor.map((a) => GD.el("tr", {},
          GD.el("td", { text: GD.model(a.id).label }), GD.el("td", { class: "num", text: a.paper.toFixed(1) }),
          GD.el("td", { class: "num", text: a.ours.toFixed(1) }), GD.el("td", { class: "num", text: `${a.lo.toFixed(1)}–${a.hi.toFixed(1)}` }),
          GD.el("td", {}, GD.el("span", { class: `chip ${a.inside ? "good" : "warn"}`, text: a.inside ? "inside" : "outside" })))))))));

    const terms = [
      ["Top-1 / Top-5", "The true class is the first guess / is among the first five."],
      ["Macro-F1", "A balance of precision and recall, averaged so every class counts equally."],
      ["95% interval", "The range the accuracy would plausibly fall in if the test photos were drawn again."],
      ["McNemar p", "Looks only at photos where exactly one model is right. Below 0.05: unlikely to be chance."],
      ["Calibration error", "Gap between how sure a model says it is and how often it is right."],
      ["Label-free mask", "The gemstone is cut out without knowing its class."],
      ["Oracle mask", "The cut-out method is picked using the true class. Shown only as a diagnostic."],
    ];
    root.appendChild(GD.card("Words used on this page", null,
      GD.el("dl", { class: "gloss" }, terms.map(([term, meaning]) => [GD.el("dt", { text: term }), GD.el("dd", { text: meaning })]))));

    root.appendChild(GD.card("Where the data comes from", null, GD.el("ul", { class: "plain" },
      item("Photos: the Gemstones Images dataset, kaggle.com/datasets/lsind18/gemstones-images. No licence was listed when we checked; they are shown for coursework only."),
      item("Benchmark and split: Chow and Reyes-Aldasoro (2022), Minerals 12(1), 60, and github.com/hybchow/gems."))));

    const result = GD.el("div", { id: "selftest-result" });
    root.appendChild(GD.card("Checks behind the numbers", `data ${meta.fingerprint} · predictions as of commit ${meta.commit}`,
      GD.el("ul", { class: "plain" }, meta.checks.map((text) => item(text)),
        meta.skipped.length > 0 && item(`Not used (different file layout): ${meta.skipped.join(", ")}`, "alert")),
      GD.el("p", { class: "muted", text: "Rebuild with: python scripts/build_dashboard.py (add --viva for photos)." }),
      GD.el("button", { type: "button", class: "btn primary no-print", "data-action": "selftest", onclick: () => GD.runSelftest(), text: "Run page self-test" }),
      result));
    if (GD.selftestReport) result.replaceChildren(GD.selftestBanner(GD.selftestReport));
  },
});
