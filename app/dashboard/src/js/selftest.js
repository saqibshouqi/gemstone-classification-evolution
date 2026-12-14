/* Operates every section and control, and checks the in-page statistics. Run it before presenting. */
GD.selftest = function () {
  const problems = [];
  const before = GD.errors.length;
  const saved = JSON.stringify(GD.state);
  const start = GD.current;
  let actions = 0;
  GD.quiet = true;
  GD.order.forEach((id) => {
    try {
      GD.go(id);
      const section = () => GD.$(`#view-${id}`);
      const find = (key) => GD.$(`[data-test="${CSS.escape(key)}"]`, section());
      const done = new Set();
      for (let guard = 0; guard < 200; guard += 1) {
        const next = GD.$$("[data-test]", section()).find((node) => !done.has(node.dataset.test));
        if (!next) break;
        const key = next.dataset.test;
        done.add(key);
        if (next.tagName === "SELECT") {
          const values = Array.from(next.options, (o) => o.value);
          const sample = values.length > 8 ? [...values.slice(0, 6), values[values.length - 1], values[0]] : [...values, values[0]];
          sample.forEach((value) => {
            const node = find(key);
            if (!node) return;
            node.value = value;
            node.dispatchEvent(new Event("change"));
            actions += 1;
          });
        } else if (next.type === "range") {
          [next.min, next.max, "55", "80"].forEach((value) => { next.value = value; next.dispatchEvent(new Event("input")); actions += 1; });
        } else {
          next.click();
          actions += 1;
          if (next.type === "checkbox" && find(key)) find(key).click();
        }
        const current = section();
        if (GD.$(".panel-error", current)) problems.push(`${id}: a panel failed after "${key}"`);
        GD.$$(".chart", current).forEach((chart) => { if (!GD.$("svg", chart)) problems.push(`${id}: an empty chart after "${key}"`); });
        if (GD.current !== id) GD.go(id);
      }
    } catch (error) {
      problems.push(`${id}: ${error.message}`);
    }
  });
  try {
    GD.data.comparisons.forEach((pair) => {
      ["test", "test_no_dup"].forEach((where) => pair[where].seeds.forEach((expected) => {
        const [a, b] = [GD.headline(pair.a), GD.headline(pair.b)];
        const got = GD.mcnemar(a.bits[a.seeds.indexOf(expected.seed)], b.bits[b.seeds.indexOf(expected.seed)], GD.keep(where));
        actions += 1;
        if (got.aOnly !== expected.aOnly || got.bOnly !== expected.bOnly || Math.abs(got.p - expected.p) > 1e-9) {
          problems.push(`McNemar differs from Python for ${pair.a}-${pair.b}, seed ${expected.seed}, ${where}`);
        }
      }));
    });
  } catch (error) {
    problems.push(`statistics: ${error.message}`);
  }
  problems.push(...GD.errors.slice(before));
  GD.state = JSON.parse(saved);
  GD.closeOverlays();
  GD.go(start);
  GD.quiet = false;
  return { ok: problems.length === 0, actions, problems: [...new Set(problems)] };
};
GD.selftestBanner = (report) => GD.el("div", { class: `banner ${report.ok ? "pass" : "fail"}`, role: "status" },
  report.ok ? `Self-test passed: ${report.actions} actions, no errors.` : `Self-test found ${report.problems.length} problem(s): ${report.problems.slice(0, 5).join(" | ")}`);
GD.runSelftest = function () {
  GD.selftestReport = GD.selftest();
  document.documentElement.dataset.selftest = GD.selftestReport.ok ? "pass" : "fail";
  const slot = GD.current === "method" ? GD.$("#selftest-result") : GD.$(`#view-${GD.current}`);
  if (!slot) return;
  if (slot.id === "selftest-result") {
    slot.replaceChildren(GD.selftestBanner(GD.selftestReport));
    slot.scrollIntoView({ block: "center" }); // the test itself leaves the page scrolled to the top
  } else {
    slot.prepend(GD.selftestBanner(GD.selftestReport));
  }
};
