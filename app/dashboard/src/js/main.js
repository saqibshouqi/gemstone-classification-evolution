(function start() {
  try {
    GD.data = JSON.parse(document.getElementById("data").textContent);
    GD.byId = new Map(GD.data.models.map((model) => [model.id, model]));
    try { GD.photos = JSON.parse(document.getElementById("photos").textContent) || {}; } catch (error) { GD.photos = {}; }
    GD.init();
    if (new URLSearchParams(location.search).has("selftest")) GD.runSelftest();
  } catch (error) {
    console.error(error);
    const note = document.createElement("div");
    note.className = "notice";
    note.textContent = "The interactive parts could not start. The headline numbers below are still correct.";
    document.getElementById("main").prepend(note);
  }
})();
