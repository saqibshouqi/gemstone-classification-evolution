from __future__ import annotations

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gemstone_trends.evaluation.metrics import paired_bootstrap_difference
from gemstone_trends.evaluation.report import main, split_by_contract

CLASSES = [f"class{index:02d}" for index in range(68)]
TEST_PATHS = [f"set/test/{name}/a.jpg" for name in CLASSES[:6]]


def _write_split(folder: Path) -> tuple[Path, Path]:
    classes_file, split_file = folder / "classes.txt", folder / "split.csv"
    classes_file.write_text("\n".join(CLASSES) + "\n", encoding="utf-8")
    with split_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "class", "split", "fold", "dup_group"])
        for index, path in enumerate(TEST_PATHS):
            writer.writerow([path, CLASSES[index], "test", "", f"dup-{index}"])
    return split_file, classes_file


def _write_predictions(path: Path, right: int) -> None:
    """A prediction file that gets the first `right` test images correct."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "true", "where", *CLASSES])
        for index, image in enumerate(TEST_PATHS):
            predicted = index if index < right else (index + 1) % len(CLASSES)
            row = [0.0] * len(CLASSES)
            row[predicted] = 1.0
            writer.writerow([image, CLASSES[index], "test", *row])


class SplitByContractTests(unittest.TestCase):
    def test_badly_named_files_are_skipped_unless_named_explicitly(self) -> None:
        good, bad = Path("g3_densenet169_rgb_s0.csv"), Path("g3ii_densenet169_rgb_s0.csv")
        self.assertEqual(split_by_contract([good, bad], set()), ([good], [bad]))
        self.assertEqual(split_by_contract([good, bad], {bad.resolve()}), ([good, bad], []))

    def test_evaluator_scores_a_folder_that_holds_a_stray_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory).resolve()
            split_file, classes_file = _write_split(folder)
            _write_predictions(folder / "preds" / "g2_rf_labelfree_s0.csv", right=2)
            _write_predictions(folder / "preds" / "g3_mobilenetv2_rgb_s0.csv", right=6)
            _write_predictions(folder / "preds" / "g3ii_densenet169_rgb_s0.csv", right=1)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main([
                    str(folder / "preds"), "--split-file", str(split_file), "--classes-file", str(classes_file),
                    "--table-dir", str(folder / "tables"), "--figure-dir", str(folder / "figures"),
                ])
            self.assertEqual(code, 0)
            self.assertIn("g3ii_densenet169_rgb_s0.csv", err.getvalue())
            self.assertIn("prediction_files: 2", out.getvalue())

            with (folder / "tables" / "headline_comparisons.csv").open(encoding="utf-8") as handle:
                rows = [row for row in csv.DictReader(handle) if row["where"] == "test"]
            seed_row = next(row for row in rows if row["seed"] == "0")
            self.assertEqual((seed_row["arm_a"], seed_row["arm_b"]), ("g2", "g3"))
            self.assertEqual((seed_row["a_correct_b_wrong"], seed_row["a_wrong_b_correct"]), ("0", "4"))
            self.assertAlmostEqual(float(seed_row["mcnemar_exact_p"]), 0.125)
            self.assertAlmostEqual(float(seed_row["difference_b_minus_a"]), 4 / 6)
            self.assertTrue((folder / "figures" / "trend_headline_test.svg").is_file())


class PairedBootstrapTests(unittest.TestCase):
    def test_identical_runs_have_no_difference(self) -> None:
        correct = np.array([1, 0, 1, 1, 0])
        self.assertEqual(paired_bootstrap_difference(correct, correct), (0.0, 0.0, 0.0))

    def test_seed_matrix_is_averaged_before_resampling_images(self) -> None:
        worse = np.array([[0, 0, 0, 0], [0, 0, 0, 0]])
        better = np.array([[1, 1, 1, 1], [1, 1, 1, 1]])
        self.assertEqual(paired_bootstrap_difference(worse, better), (1.0, 1.0, 1.0))

    def test_shape_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_difference(np.array([1, 0]), np.array([1]))


if __name__ == "__main__":
    unittest.main()
