"""Build the offline findings dashboard from the committed results.

    python scripts/build_dashboard.py           # shareable file, no dataset photos
    python scripts/build_dashboard.py --viva    # also a local copy with photos (git-ignored)

The result is one HTML file that needs no server and no internet. Every number is read from,
or checked against, results/, so the build stops with a message instead of showing stale figures.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gemstone_trends.config import load_config  # noqa: E402
from gemstone_trends.data.splits import read_lines  # noqa: E402
from gemstone_trends.evaluation.io import (  # noqa: E402
    normalize_path,
    read_predictions,
    read_split_contract,
    validate_predictions,
)
from gemstone_trends.evaluation.metrics import exact_mcnemar  # noqa: E402
from gemstone_trends.evaluation.report import FILENAME_PATTERN, HEADLINE_PAIRS  # noqa: E402

APP_DIR = ROOT / "app" / "dashboard"
SOURCE_DIR = APP_DIR / "src"
SHARE_FILE = APP_DIR / "gemstone_dashboard.html"
VIVA_FILE = APP_DIR / "local" / "gemstone_dashboard_viva.html"
SCRIPTS = (
    "core.js", "stats.js", "charts.js", "view_overview.js", "view_results.js", "view_gaps.js",
    "view_trust.js", "view_errors.js", "view_helps.js", "view_method.js", "selftest.js", "main.js",
)

LABELS = {
    ("g1", "dt-allpix"): "Single tree, whole image",
    ("g1", "dt-rings400"): "Single tree on 400-px rings",
    ("g1", "random16-rings400"): "Random-subset committee",
    ("g1", "hh16-rings400"): "Half&Half committee",
    ("g2", "rf"): "Random Forest",
    ("g2", "svm"): "SVM",
    ("g2", "lr"): "Logistic Regression",
    ("g2", "lda"): "LDA",
    ("g2", "nb"): "Naive Bayes",
    ("g2", "knn"): "k-NN",
    ("g2", "dt"): "Decision Tree",
    ("g2", "rf_rgb8"): "Random Forest, colour only",
    ("g2", "rf_lbp8_r1"): "Random Forest, texture only",
    ("g3", "resnet50"): "ResNet-50 (frozen)",
    ("g3", "resnet18"): "ResNet-18 (frozen)",
    ("g3", "mobilenetv2"): "MobileNetV2",
    ("g3", "densenet169"): "DenseNet169",
    ("g3", "convnext_small"): "ConvNeXt-S",
    ("g3", "convnext_small_cbam"): "ConvNeXt-S + CBAM",
}
GENERATIONS = {
    "g1": {"tag": "G1", "year": 2015, "paper": "Sinkevicius et al.", "title": "Colour statistics + tree committees",
           "steps": ["Colour statistics", "400-pixel rings", "Decision-tree committee"]},
    "g2": {"tag": "G2", "year": 2022, "paper": "Chow and Reyes-Aldasoro", "title": "Engineered colour + texture features",
           "steps": ["Otsu mask", "Colour histogram + LBP texture", "Random Forest"]},
    "g3": {"tag": "G3", "year": 2025, "paper": "Kamatar et al.", "title": "Fine-tuned deep networks",
           "steps": ["Whole photo", "Pretrained CNN", "Fine-tuned on gemstones"]},
}


def fail(message: str) -> None:
    raise SystemExit(f"build_dashboard: {message}")


def family_of(arm: str, model: str) -> str:
    """Which block of the leaderboard a model belongs to."""
    if arm == "g3" and model.startswith("resnet"):
        return "g2deep"  # the 2022 paper's frozen deep baselines
    if arm == "g2" and model.startswith("rf_"):
        return "g2abl"  # feature ablation, shown only under "What helps"
    return arm


def read_table(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        fail(f"missing {path.relative_to(ROOT).as_posix()} - run: python scripts/evaluate.py")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(pred_dir: Path, split_rows, split_by_path, classes, test_paths):
    runs: dict[tuple[str, str, str], dict[int, np.ndarray]] = {}
    skipped: list[str] = []
    for path in sorted(pred_dir.glob("*.csv")):
        match = FILENAME_PATTERN.fullmatch(path.stem)
        if not match:
            skipped.append(path.name)
            continue
        arm, model, mode, seed = match.groups()
        rows = validate_predictions(path, split_rows, split_by_path, classes)
        by_path = {row["path"]: row["probabilities"] for row in rows if row["where"] == "test"}
        if by_path:
            runs.setdefault((arm, model, mode), {})[int(seed)] = np.stack([by_path[p] for p in test_paths])
    if not runs:
        fail(f"no prediction files in {pred_dir}")
    return runs, skipped


def summarise(key, by_seed, truth, keep, scoreboard, ece_bins, class_count):
    arm, model, mode = key
    seeds = sorted(by_seed)
    probs = np.stack([by_seed[seed] for seed in seeds])  # seeds x images x classes
    predicted = probs.argmax(axis=2)
    correct = predicted == truth
    confidence = probs.max(axis=2)
    images = len(truth)

    stats = {}
    for where, mask in (("test", np.ones(images, dtype=bool)), ("test_no_dup", keep)):
        row = scoreboard.get((arm, model, mode, where))
        if row is None:
            fail(f"scoreboard.csv has no row for {arm} {model} {mode} - run: python scripts/evaluate.py")
        ours = float(correct[:, mask].mean(axis=1).mean())
        if int(row["seed_count"]) != len(seeds) or abs(ours - float(row["top1_accuracy_mean"])) > 1e-9:
            fail(f"scoreboard.csv is out of date for {arm} {model} {mode} - run: python scripts/evaluate.py")
        value = lambda name: round(float(row[name]), 6)
        stats[where] = {
            "n": int(row["n_images"]),
            "top1": value("top1_accuracy_mean"), "top1sd": value("top1_accuracy_std"),
            "top5": value("top5_accuracy_mean"), "top5sd": value("top5_accuracy_std"),
            "f1": value("macro_f1_mean"), "f1sd": value("macro_f1_std"),
            "ece": value("ece_mean"), "ecesd": value("ece_std"),
            "lo": value("bootstrap_95_low_mean"), "hi": value("bootstrap_95_high_mean"),
        }

    order = np.argsort(-confidence, axis=1, kind="stable")
    hits = np.take_along_axis(correct, order, axis=1)
    coverage = (np.cumsum(hits, axis=1) / np.arange(1, images + 1)).mean(axis=0)

    bins = np.minimum((confidence * ece_bins).astype(int), ece_bins - 1)
    calibration = []
    for index in range(ece_bins):
        members = bins == index
        count = int(members.sum())
        calibration.append([
            count,
            round(float(correct[members].mean()), 4) if count else 0,
            round(float(confidence[members].mean()), 4) if count else 0,
        ])

    support = np.bincount(truth, minlength=class_count)
    recall = np.stack([
        np.bincount(truth[row], minlength=class_count) / np.maximum(support, 1) for row in correct
    ]).mean(axis=0)

    return {
        "id": f"{arm}|{model}|{mode}",
        "arm": arm,
        "model": model,
        "mode": mode,
        "family": family_of(arm, model),
        "label": LABELS.get((arm, model), model),
        "seeds": seeds,
        "stats": stats,
        "bits": ["".join("1" if ok else "0" for ok in row) for row in correct],
        "pred": [[int(c) for c in row] for row in predicted],
        "seedTop1": [round(float(row.mean()), 6) for row in correct],
        "coverage": [round(float(v), 4) for v in coverage],
        "calibration": calibration,
        "recall": [round(float(v), 3) for v in recall],
    }


def top_five(by_seed) -> dict[str, list]:
    result = {}
    for seed, probs in sorted(by_seed.items()):
        ranked = np.argsort(-probs, axis=1, kind="stable")[:, :5]
        result[str(seed)] = [
            [[int(c), round(float(probs[i, c]), 4)] for c in ranked[i]] for i in range(len(probs))
        ]
    return result


def confused_pairs(by_seed, truth, limit: int = 8) -> list[list[int]]:
    counts: dict[tuple[int, int], int] = {}
    for probs in by_seed.values():
        for actual, guess in zip(truth, probs.argmax(axis=1)):
            if actual != guess:
                counts[(int(actual), int(guess))] = counts.get((int(actual), int(guess)), 0) + 1
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return [[a, b, n] for (a, b), n in ordered[:limit]]


def headline_results(rows, runs, headline, truth, keep, test_paths):
    """Read headline_comparisons.csv and confirm every per-seed test against the predictions."""
    result = []
    for arm_a, arm_b in HEADLINE_PAIRS:
        entry = {"a": arm_a, "b": arm_b}
        for where, mask in (("test", np.ones(len(truth), dtype=bool)), ("test_no_dup", keep)):
            chosen = [r for r in rows if (r["where"], r["arm_a"], r["arm_b"]) == (where, arm_a, arm_b)]
            mean = next((r for r in chosen if r["seed"] == "mean"), None)
            if mean is None:
                fail(f"headline_comparisons.csv lacks {arm_a}-{arm_b} - run: python scripts/evaluate.py")
            seeds = []
            for row in chosen:
                if row["seed"] == "mean":
                    continue
                correct = []
                for arm in (arm_a, arm_b):
                    probs = runs[(arm, headline[arm]["model"], headline[arm]["mode"])][int(row["seed"])]
                    correct.append((probs.argmax(axis=1) == truth)[mask])
                a_only, b_only, p_value = exact_mcnemar(*correct)
                if (a_only, b_only) != (int(row["a_correct_b_wrong"]), int(row["a_wrong_b_correct"])) \
                        or abs(p_value - float(row["mcnemar_exact_p"])) > 1e-9:
                    fail("headline_comparisons.csv is out of date - run: python scripts/evaluate.py")
                seeds.append({"seed": int(row["seed"]), "aOnly": a_only, "bOnly": b_only, "p": p_value})
            entry[where] = {
                "accA": float(mean["accuracy_a"]), "accB": float(mean["accuracy_b"]),
                "diff": float(mean["difference_b_minus_a"]),
                "lo": float(mean["difference_ci_low"]), "hi": float(mean["difference_ci_high"]),
                "seeds": seeds,
            }
        result.append(entry)
    return result


def read_sweep(name: str) -> list[dict] | None:
    path = ROOT / "results" / "g1" / name
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("cv_acc", "cv_acc_std"):
            row[key] = round(float(row[key]), 4)
    return rows


def anchor_rows(reference, scoreboard):
    result = {"anchor": [], "kamatar": {}}
    for item in reference["anchor_2022"]:
        row = scoreboard.get((item["arm"], item["model"], item["mode"], "test"))
        if row is None:
            continue
        low, high = float(row["bootstrap_95_low_mean"]) * 100, float(row["bootstrap_95_high_mean"]) * 100
        result["anchor"].append({
            "id": f"{item['arm']}|{item['model']}|{item['mode']}",
            "paper": item["top1"], "ours": round(float(row["top1_accuracy_mean"]) * 100, 2),
            "lo": round(low, 2), "hi": round(high, 2), "inside": bool(low <= item["top1"] <= high),
        })
    for item in reference.get("kamatar_2025", []):
        result["kamatar"][f"{item['arm']}|{item['model']}|{item['mode']}"] = item["top1"]
    return result


def replication(pred_dir: Path, split_by_path, classes, data_root: str):
    """A teammate's independent DenseNet169 run uses another file layout; show it only if it checks out."""
    path = pred_dir / "g3ii_densenet169_rgb_s0.csv"
    if not path.is_file():
        return None
    try:
        hits = total = 0
        for row in read_predictions(path, classes):
            if row["where"] != "test":
                continue
            split_row = split_by_path[f"{data_root}/{row['path']}"]
            if split_row["split"] != "test" or split_row["class"] != row["true"]:
                return None
            total += 1
            hits += classes[int(np.argmax(row["probabilities"]))] == row["true"]
    except (KeyError, ValueError):
        return None
    expected = sum(1 for r in split_by_path.values() if r["split"] == "test")
    return {"top1": hits / total, "n": total} if total == expected else None


def gradcam_cases(path: Path, test_paths: list[str], class_index: dict[str, int]):
    if not path.is_file():
        return []
    positions = {p: i for i, p in enumerate(test_paths)}
    cases = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            image = positions.get(normalize_path(row["path"]))
            if image is None or row["true"] not in class_index or row["pred"] not in class_index:
                continue
            cases.append({
                "model": row["model"], "group": row["group"], "image": image,
                "true": class_index[row["true"]], "pred": class_index[row["pred"]],
                "conf": round(float(row["conf"]), 4),
            })
    return cases


def source_commit() -> str:
    try:
        return subprocess.run(
            ["git", "log", "-1", "--format=%h", "--", "results/preds"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def collect() -> dict:
    config = load_config()
    data_config, evaluation = config["data"], config["evaluation"]
    headline = evaluation.get("headline_models") or fail("configs/default.yaml has no evaluation.headline_models")
    tables = ROOT / evaluation["table_directory"]
    pred_dir = ROOT / evaluation["prediction_directory"]

    classes = read_lines(ROOT / data_config["classes_file"])
    class_index = {name: i for i, name in enumerate(classes)}
    split_rows, split_by_path = read_split_contract(ROOT / data_config["split_file"])
    test_rows = [row for row in split_rows if row["split"] == "test"]
    test_paths = [normalize_path(row["path"]) for row in test_rows]
    train_groups = {row["dup_group"] for row in split_rows if row["split"] == "train"}
    duplicate = np.array([row["dup_group"] in train_groups for row in test_rows])
    truth = np.array([class_index[row["class"]] for row in test_rows])

    runs, skipped = load_runs(pred_dir, split_rows, split_by_path, classes, test_paths)
    scoreboard_path = tables / "scoreboard.csv"
    scoreboard = {(r["arm"], r["model"], r["mode"], r["where"]): r for r in read_table(scoreboard_path)}
    ece_bins = int(evaluation["ece_bins"])

    models = [
        summarise(key, runs[key], truth, ~duplicate, scoreboard, ece_bins, len(classes))
        for key in sorted(runs)
    ]
    by_id = {m["id"]: m for m in models}

    headline_ids = {}
    for arm in ("g1", "g2", "g3"):
        wanted = headline[arm]
        identifier = f"{arm}|{wanted['model']}|{wanted['mode']}"
        if identifier not in by_id:
            fail(f"headline model {identifier} has no predictions")
        if len(by_id[identifier]["seeds"]) < 5:
            fail(f"headline model {identifier} has fewer than 5 seeds")
        headline_ids[arm] = identifier

    keys = {arm: (arm, headline[arm]["model"], headline[arm]["mode"]) for arm in headline_ids}
    comparisons_path = tables / "headline_comparisons.csv"
    comparisons = headline_results(read_table(comparisons_path), runs, headline, truth, ~duplicate, test_paths)

    reference = yaml.safe_load((APP_DIR / "reference_values.yaml").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256()
    for path in (scoreboard_path, comparisons_path):
        fingerprint.update(path.read_bytes().replace(b"\r\n", b"\n"))

    test_count, class_count = len(test_paths), len(classes)
    train_count = sum(row["split"] == "train" for row in split_rows)
    prediction_count = sum(len(v) for v in runs.values())
    checks = [
        f"{prediction_count} prediction files follow the naming rule, and each covers all {test_count} test photos.",
        "Every top-1 figure equals the one in results/tables/scoreboard.csv.",
        "Every headline McNemar result equals results/tables/headline_comparisons.csv.",
        "Each headline model has all 5 seeds.",
    ]

    return {
        "meta": {
            "classes": class_count, "train": train_count, "test": test_count,
            "duplicates": int(duplicate.sum()), "seeds": 5, "eceBins": ece_bins,
            "fingerprint": fingerprint.hexdigest()[:10], "commit": source_commit(),
            "skipped": skipped, "checks": checks, "viva": False,
        },
        "classes": classes,
        "images": [
            {"file": Path(p).name, "cls": int(truth[i]), "dup": bool(duplicate[i])} for i, p in enumerate(test_paths)
        ],
        "generations": GENERATIONS,
        "headline": headline_ids,
        "models": models,
        "comparisons": comparisons,
        "explorer": {arm: top_five(runs[keys[arm]]) for arm in headline_ids},
        "confusions": {arm: confused_pairs(runs[keys[arm]], truth) for arm in headline_ids},
        "sweeps": {
            "ladder": read_sweep("ladder_labelfree.csv"),
            "ring": read_sweep("ringsweep_labelfree.csv"),
            "committee": read_sweep("committees_labelfree.csv"),
        },
        "reference": anchor_rows(reference, scoreboard),
        "replication": replication(pred_dir, split_by_path, classes, data_config["root"]),
        "gradcam": gradcam_cases(tables / "gradcam_cases_log.csv", test_paths, class_index),
        "_test_paths": test_paths,
    }


def by_id(data: dict, identifier: str) -> dict:
    return next(m for m in data["models"] if m["id"] == identifier)


def significance(entry: dict) -> tuple[str, str]:
    """Plain-language verdict for one headline pair: (css tone, short tag)."""
    seeds = entry["test"]["seeds"]
    significant = sum(s["p"] < 0.05 for s in seeds)
    if significant == len(seeds):
        return "real", "clear gap"
    if significant == 0:
        return "tied", "statistically tied"
    return "mixed", "uncertain"


def overview_html(data: dict) -> str:
    """The first screen is written as plain HTML so its numbers show even if a script fails."""
    esc = html.escape
    pct = lambda v: f"{v * 100:.1f}"
    models = {arm: by_id(data, identifier) for arm, identifier in data["headline"].items()}
    pairs = {(c["a"], c["b"]): c for c in data["comparisons"]}
    g12, g23 = pairs[("g1", "g2")], pairs[("g2", "g3")]

    def count(entry):
        seeds = entry["test"]["seeds"]
        return sum(s["p"] < 0.05 for s in seeds), len(seeds)

    def card(arm):
        model, gen = models[arm], GENERATIONS[arm]
        stats = model["stats"]["test"]
        steps = "".join(f"<li>{esc(step)}</li>" for step in gen["steps"])
        return (
            f'<article class="gen {arm}"><div class="gen-top"><span class="gen-tag">{gen["tag"]}</span>'
            f'<span class="gen-year">{gen["year"]}</span></div><h3>{esc(gen["title"])}</h3>'
            f'<div class="big">{pct(stats["top1"])}<small>%</small></div>'
            f'<div class="ci">95% interval {pct(stats["lo"])} to {pct(stats["hi"])}</div>'
            f'<div class="which">{esc(model["label"])}</div><ol class="flow">{steps}</ol></article>'
        )

    def gap(entry):
        tone, tag = significance(entry)
        k, n = count(entry)
        diff = entry["test"]["diff"] * 100
        return (
            f'<div class="gap {tone}"><div class="gap-val">{diff:+.1f}</div><div class="gap-unit">points</div>'
            f'<div class="gap-tag">{tag}</div><div class="gap-sub">significant on {k} of {n} seeds</div></div>'
        )

    d12, d23 = g12["test"]["diff"] * 100, g23["test"]["diff"] * 100
    tone12, tone23 = significance(g12)[0], significance(g23)[0]
    second = (
        f"The 2015 and 2022 pipelines are statistically tied ({d12:+.1f} points)." if tone12 == "tied"
        else f"2022 is {d12:+.1f} points from 2015."
    )
    first = (
        f"Yes for the 2025 networks: {d23:+.1f} points over the 2022 Random Forest." if tone23 == "real" and d23 > 0
        else f"2025 is {d23:+.1f} points from 2022."
    )

    frozen = [m for m in data["models"] if m["family"] == "g2deep"]
    tuned = [m for m in data["models"] if m["family"] == "g3"]
    span = lambda group: f'{pct(min(m["stats"]["test"]["top1"] for m in group))}–{pct(max(m["stats"]["test"]["top1"] for m in group))}%'
    findings = []
    if frozen and tuned:
        findings.append(f"<b>Fine-tuning is the step that matters.</b> Fine-tuned networks reach {span(tuned)}, "
                        f"frozen pretrained ResNets {span(frozen)}.")
    errors = {arm: models[arm]["stats"]["test"]["ece"] for arm in models}
    lead = ("The 2025 network is the most honest about its confidence." if min(errors, key=errors.get) == "g3"
            else "Stated confidence differs a lot between generations.")
    ranked = ", ".join(f"{models[arm]['label']} {pct(errors[arm])}%" for arm in sorted(errors, key=errors.get))
    findings.append(f"<b>{lead}</b> Calibration error, lower is better: {ranked}.")
    findings.append(
        f"<b>Rejecting doubtful photos helps.</b> Answering its most confident 80%, {models['g3']['label']} "
        f"rises from {pct(models['g3']['stats']['test']['top1'])}% to "
        f"{pct(models['g3']['coverage'][round(0.8 * data['meta']['test']) - 1])}%."
    )
    meta = data["meta"]
    facts = "".join(
        f"<div><b>{value}</b><span>{label}</span></div>" for value, label in (
            (meta["classes"], "gemstone classes"), (f'{meta["train"]:,}', "training photos"),
            (meta["test"], "test photos"), (meta["seeds"], "random seeds"),
        )
    )
    return f"""<header class="view-head">
<div class="eyebrow">1 / 7 · Overview</div>
<h1>Did ten years of methods make gemstone classification better?</h1>
<p class="answer">{first} {second}</p>
</header>
<div class="gens">{card("g1")}{gap(g12)}{card("g2")}{gap(g23)}{card("g3")}</div>
<div class="grid overview-grid">
<section class="card"><div class="card-head"><h2>Top-1 accuracy on the same {meta["test"]} photos</h2>
<span class="muted">dot: mean of 5 seeds · bar: 95% interval</span></div><div id="ov-chart" class="chart"></div></section>
<section class="card"><h2>What we found</h2><ul class="findings">{''.join(f'<li>{f}</li>' for f in findings)}</ul>
<div class="facts">{facts}</div></section>
</div>"""


def photo_uri(path: Path, max_side: int, quality: int) -> str:
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=quality, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def photos(test_paths: list[str]) -> dict:
    missing = [p for p in test_paths if not (ROOT / p).is_file()]
    if missing:
        fail(f"--viva needs the dataset: {len(missing)} test photos not found, e.g. {missing[0]}")
    figures = ROOT / "results" / "figures"
    return {
        "images": [photo_uri(ROOT / p, 360, 84) for p in test_paths],
        "gradcam": {
            path.stem.removeprefix("gradcam_").rsplit("_s", 1)[0]: photo_uri(path, 2000, 82)
            for path in sorted(figures.glob("gradcam_*.png"))
        },
    }


def script_json(value) -> str:
    """JSON that is safe inside a <script> element."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")


def render(data: dict, photo_data: dict) -> str:
    template = (SOURCE_DIR / "template.html").read_text(encoding="utf-8")
    styles = (SOURCE_DIR / "styles.css").read_text(encoding="utf-8")
    scripts = "\n".join(
        f"/* {name} */\n" + (SOURCE_DIR / "js" / name).read_text(encoding="utf-8") for name in SCRIPTS
    )
    if "</script" in scripts.lower():
        fail("a script source contains '</script', which would break the page")
    public = {key: value for key, value in data.items() if not key.startswith("_")}
    public["meta"] = {**public["meta"], "viva": bool(photo_data.get("images"))}
    page = template
    for marker, content in (
        ("/*__STYLES__*/", styles),
        ("<!--__OVERVIEW__-->", overview_html(data)),
        ("/*__SCRIPTS__*/", scripts),
        ("__PHOTOS__", script_json(photo_data)),
        ("__DATA__", script_json(public)),
    ):
        if page.count(marker) != 1:
            fail(f"template.html must contain {marker} exactly once")
        page = page.replace(marker, content)
    return page


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)
    print(f"  wrote {path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path} "
          f"({len(text.encode('utf-8')) / 1_048_576:.1f} MB)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--viva", action="store_true", help="also build the local copy with dataset photos")
    parser.add_argument("--out", type=Path, default=SHARE_FILE, help="where to write the shareable file")
    args = parser.parse_args(argv)

    data = collect()
    print("Checks passed:")
    for line in data["meta"]["checks"]:
        print(f"  - {line}")
    for name in data["meta"]["skipped"]:
        print(f"  note: not used (naming rule): {name}")
    write(args.out.resolve(), render(data, {}))
    if args.viva:
        write(VIVA_FILE, render(data, photos(data["_test_paths"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
