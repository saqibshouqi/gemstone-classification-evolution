<div align="center">

# Gemstone Classification Evolution

**Did ten years of methods make gemstone classification better?**<br>
Methods from 2015, 2022 and 2025, compared on one benchmark with one evaluator.

[![Live dashboard](https://img.shields.io/badge/Open_the_live_dashboard-6D4AFF?style=for-the-badge)](https://saqibshouqi.github.io/gemstone-classification-evolution/)

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
![68 classes](https://img.shields.io/badge/classes-68-0F9D7A)
![2,042 training and 284 test photos](https://img.shields.io/badge/photos-2%2C042_train_%C2%B7_284_test-555555)
![5 seeds per model](https://img.shields.io/badge/seeds-5_per_model-555555)

<a href="https://saqibshouqi.github.io/gemstone-classification-evolution/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard-overview-dark.webp">
    <img alt="Dashboard overview: top-1 accuracy of 63.1% for 2015, 65.6% for 2022 and 77.3% for 2025" src="docs/images/dashboard-overview-light.webp" width="900">
  </picture>
</a>

</div>

## The answer

**Yes for the 2025 deep networks. Not measurably between 2015 and 2022.**

| Generation | Representative model | Top-1 (%) | Top-5 (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| **G1 · 2015** | Colour statistics, Half&Half tree committee | 63.1 ± 1.0 | 93.7 | 61.0 |
| **G2 · 2022** | Colour histogram + LBP texture, Random Forest | 65.6 ± 1.5 | 93.9 | 64.0 |
| **G3 · 2025** | Fine-tuned MobileNetV2 | **77.3 ± 1.5** | **97.2** | **76.3** |

<sub>Mean of 5 seeds on the 284 test photos; ± is the standard deviation across seeds. G1 and G2 use label-free stone masks; G3 uses the whole photo.</sub>

| Comparison | Gain (points) | 95% interval | Exact McNemar *p*, per seed | Verdict |
|---|---:|:---:|:---:|---|
| 2022 over 2015 | +2.5 | −2.2 to +7.3 | 0.15 to 0.73 | Not significant on any seed |
| 2025 over 2022 | **+11.8** | +6.5 to +16.7 | ≤ 0.0032 | Significant on all 5 seeds |
| 2025 over 2015 | **+14.2** | +8.9 to +19.8 | ≤ 0.00013 | Significant on all 5 seeds |

<sub>Intervals are paired bootstrap intervals on the same test photos.</sub>

## What we learned

- **Fine-tuning is the step that matters.** Fine-tuned networks reach 74.6 to 77.3%, while pretrained ResNets used frozen reach 68.5 to 70.4%.
- **In the hand-built features, colour carries the signal.** Random Forest scores 64.6% on the colour histogram alone, 21.3% on LBP texture alone and 65.6% on both.
- **The 2015 method gains from its rings and committees.** One tree on all pixels scores 42.7%, one tree on 400-pixel rings 59.8%, and 16 trees 63.1%.
- **The 2025 network is the best calibrated.** Expected calibration error is 5.9% for MobileNetV2, 17.1% for the tree committee and 41.6% for the Random Forest.
- **Rejecting doubtful photos pays off.** Answering only its most confident 80%, MobileNetV2 rises from 77.3% to 86.0%.

<details>
<summary><b>Every model on the shared scoreboard</b></summary>

| Generation | Model | Top-1 (%) | Top-5 (%) | Macro-F1 (%) |
|---|---|---:|---:|---:|
| G1 | Decision tree, all pixels | 42.7 ± 0.8 | 46.5 | 42.3 |
| G1 | Decision tree, 400-pixel rings | 59.8 ± 1.0 | 89.7 | 58.6 |
| G1 | 16 trees, random subsets | 62.8 ± 1.7 | 93.6 | 60.9 |
| G1 | 16 trees, Half&Half | 63.1 ± 1.0 | 93.7 | 61.0 |
| G2 | Decision tree | 25.4 ± 4.4 | 56.1 | 23.3 |
| G2 | k-nearest neighbours | 51.6 ± 1.1 | 83.2 | 50.1 |
| G2 | Linear discriminant analysis | 54.9 ± 2.4 | 92.7 | 53.6 |
| G2 | Logistic regression | 59.1 ± 0.6 | 92.5 | 57.8 |
| G2 | Naive Bayes | 63.3 ± 0.7 | 80.7 | 62.2 |
| G2 | SVM | 64.1 ± 1.5 | 87.4 | 62.1 |
| G2 | Random Forest | 65.6 ± 1.5 | 93.9 | 64.0 |
| G2 | Random Forest, colour only | 64.6 ± 1.1 | 94.2 | 62.8 |
| G2 | Random Forest, texture only | 21.3 ± 1.5 | 41.1 | 18.7 |
| G3 | ResNet18, frozen | 68.5 ± 1.7 | 92.5 | 66.9 |
| G3 | ResNet50, frozen | 70.4 ± 1.1 | 92.4 | 69.4 |
| G3 | DenseNet169 | 74.6 ± 6.2 | 97.3 | 73.6 |
| G3 | ConvNeXt-Small | 74.6 ± 1.9 | 96.3 | 73.6 |
| G3 | ConvNeXt-Small + CBAM | 76.7 ± 1.1 | 96.1 | 75.7 |
| G3 | MobileNetV2 | 77.3 ± 1.5 | 97.2 | 76.3 |

Source: [results/tables/scoreboard.csv](results/tables/scoreboard.csv), which also holds calibration, Brier score and the scores without near-duplicates.

</details>

## How it works

```mermaid
flowchart LR
    D["Chow 68-class benchmark<br/>2,042 train · 284 test"]
    D --> G1["G1 · 2015<br/>stone mask → colour statistics<br/>→ decision-tree committee"]
    D --> G2["G2 · 2022<br/>Otsu mask → colour + texture<br/>→ classical classifiers"]
    D --> G3["G3 · 2025<br/>whole photo → pretrained CNN<br/>→ fine-tuning"]
    G1 --> E["One prediction format<br/>One evaluator"]
    G2 --> E
    G3 --> E
    E --> R["Scores · significance tests<br/>dashboard"]
    classDef g1 stroke:#2a78d6,stroke-width:3px
    classDef g2 stroke:#eb6834,stroke-width:3px
    classDef g3 stroke:#12a57d,stroke-width:3px
    class G1 g1
    class G2 g2
    class G3 g3
```

Every method writes one probability per class for each test photo. The same evaluator then computes all scores, so no method grades its own work.

## The dashboard

[Open it in a browser](https://saqibshouqi.github.io/gemstone-classification-evolution/), or open `app/dashboard/gemstone_dashboard.html` from a clone. It is a single offline page with seven sections:

| Section | Question it answers |
|---|---|
| Overview | Did the newer methods do better? |
| Results | How does every model score? |
| Gaps real? | Could the differences be luck? |
| Trust | How far can the confidence scores be believed? |
| Errors | Which stones does each generation get wrong? |
| What helps | Which design choices made the difference? |
| Method | How was it measured, and what are the limits? |

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/images/dashboard-gaps-light.webp">
    <img alt="Dashboard section testing whether the gaps between generations are statistically significant" src="docs/images/dashboard-gaps-dark.webp" width="900">
  </picture>
</div>

The public copy includes thumbnails of the test photos; the copy committed here does not. See [app/dashboard/README.md](app/dashboard/README.md) for keyboard shortcuts and the viva checklist.

## Quick start

Reproduce every score and the dashboard from the committed predictions. No image dataset or GPU is needed.

```powershell
git clone https://github.com/saqibshouqi/gemstone-classification-evolution.git
cd gemstone-classification-evolution
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .

python scripts/evaluate.py          # tables and figures in results/
python scripts/build_dashboard.py   # app/dashboard/gemstone_dashboard.html
```

On macOS or Linux, create the environment with `python3 -m venv .venv && source .venv/bin/activate`. On Windows, Git may list the regenerated files as modified because of line endings alone.

<details>
<summary><b>Run the tests</b></summary>

```powershell
python -m pip install -r requirements-g1.txt pytest
python -m pip install -e ".[g2]"
python -m pytest tests
```

</details>

## Train from the images

Download the [Kaggle Gemstones Images dataset](https://www.kaggle.com/datasets/lsind18/gemstones-images) into `Gem Stone Images Dataset/` at the repository root, so that it holds `train/` and `test/`. Git ignores this folder.

The raw download has 87 classes. The benchmark uses 68 classes and the paper's selected 2,042 training and 284 test files. Filtering by class alone would keep 207 extra training images, so the file lists in `data/manifests/` are required. Omissions are recorded in `splits/excluded_classes.csv` and `splits/excluded_training_images.csv`.

The split is already committed. To rebuild it and repeat the duplicate audit:

```powershell
python -m pip install -r requirements-vision.txt
python scripts/build_split.py --data-root ".\Gem Stone Images Dataset"
python scripts/audit_duplicates.py
```

The audit writes candidate pairs and a contact sheet for manual review of the thresholds. For each model, the evaluator reports the full test score and `test_no_dup`, which drops test photos that have a near-duplicate in training.

Training writes to `results/preds/` and replaces the committed file for the same model and seed.

<details>
<summary><b>G1 · 2015 colour statistics and tree committees</b></summary>

<br>

A re-implementation of the 2015 amber colour method (Sinkevicius et al.): stone mask, grey and HSV pixels, concentric 400-pixel rings, 16 colour statistics per ring, a decision tree on rings with a vote per stone, and committees of 16 trees (random subsets or Half&Half). It uses the paper's fixed settings with no tuning.

G1 needs OpenCV and G2's label-free masks. Build the masks once, then link G2's folder to the name G1 expects (PowerShell; on macOS or Linux use `ln -s g2_labelfree masks/labelfree`):

```powershell
python -m pip install -r requirements-g1.txt
python -m pip install -e ".[g2]"
python -m g2.segmentation --modes saturation grey labelfree
New-Item -ItemType Junction -Path masks\labelfree -Target masks\g2_labelfree
```

Run from the repository root. `--data-root .` is needed because the split's paths start with `Gem Stone Images Dataset/`:

```powershell
python -m tests.test_g1
python -m src.g1.run_g1 final --data-root . --mode labelfree --seeds 0 1 2 3 4 --models dt-allpix dt-rings400 random16-rings400 hh16-rings400
python scripts/check_predictions.py results/preds/g1_hh16-rings400_labelfree_s0.csv
```

Three images have an empty label-free mask and fall back to the whole image. Tables in `results/tables/g1_standin_split` came from an earlier stand-in split and are not comparable. A run with the published (oracle) masks has not been done.

See [docs/g1_implementation.md](docs/g1_implementation.md) for how the code maps to the paper and [docs/g1_handoff.md](docs/g1_handoff.md) for hand-off notes.

</details>

<details>
<summary><b>G2 · 2022 engineered features and classical classifiers</b></summary>

<br>

Train the Random Forest anchor on label-free Otsu masks. This writes the held-out test predictions, a reusable model file and the fold-search table:

```powershell
python -m pip install -e ".[g2]"
python -m g2.training --models rf --mode labelfree --seed 0
python scripts/check_predictions.py results/preds/g2_rf_labelfree_s0.csv
```

Omit `--seed` to run seeds 0 to 4. The other classifiers use the same features, with SMOTE applied inside each fold:

```powershell
python -m g2.training --models lr lda knn dt nb svm --mode labelfree
python scripts/evaluate.py
python scripts/render_g2_report.py
```

G2 also provides grey and saturation mask controls. Masks and feature caches are generated locally and ignored by Git. See [docs/g2_anchor.md](docs/g2_anchor.md) for the features and search grids, and [docs/g2_reproduction_report.md](docs/g2_reproduction_report.md) for the full comparison.

</details>

<details>
<summary><b>G3 · 2025 fine-tuned deep networks</b></summary>

<br>

A GPU is strongly recommended; we trained on Google Colab. Seeds 0 to 4 run by default.

```powershell
python -m pip install -r requirements-gpu.txt
python -m src.g3.train --model mobilenetv2 --img-dir "Gem Stone Images Dataset"
```

Models: `densenet169`, `convnext_small`, `convnext_small_cbam` and `mobilenetv2`. Weights are saved to `models/` and are not committed. The frozen ResNet baselines are in `src/g3/resnet_baseline.py`, and Grad-CAM figures come from `src/g3/gradcam.py`.

</details>

<details>
<summary><b>G3-II · a second, independent G3 implementation</b></summary>

<br>

Fine-tunes ImageNet-pretrained DenseNet169, ConvNeXt-Small and MobileNetV2 on the same split, with an optional CBAM attention block on ConvNeXt. It is re-implemented from the description in Kamatar et al. (2025), not the authors' code. Settings the paper does not give (epochs, learning rates, batch size, unfrozen layers, augmentation) are our own.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas pillow torch torchvision
```

Put the images under `data/images/` (git-ignored) so that `data/images/train/` and `data/images/test/` exist. The script reads `splits/chow68.csv` and `splits/classes.txt` and checks at start-up that every image is found.

```powershell
# quick check: 1 epoch per stage, a few minutes on CPU
python src/g3-II/g3_train.py --model densenet169 --epochs_a 1 --epochs_b 1

# full run, one model and one seed
python src/g3-II/g3_train.py --model densenet169 --seed 0

# all models, seeds 0 to 4 (GPU)
foreach ($m in "densenet169","convnext_small","mobilenet_v2") {
  foreach ($s in 0..4) { python src/g3-II/g3_train.py --model $m --seed $s }
}
foreach ($s in 0..4) { python src/g3-II/g3_train.py --model convnext_small --cbam --seed $s }
```

Models: `densenet169`, `convnext_small`, `mobilenet_v2` and `densenet201`. Options: `--seed`, `--val_fold` (0 to 4), `--img_root` (default `data/images`), `--bs` (32), `--epochs_a` (5), `--epochs_b` (25), `--patience` (5).

Stage A trains only the new 68-way head. Stage B also unfreezes the deepest layers, with early stopping on validation loss. DenseNet and ConvNeXt use SGD, MobileNetV2 uses RMSprop. Input is 224 × 224 RGB with ImageNet normalisation; augmentation is crop, flip, rotation and brightness/contrast jitter, with no hue or saturation jitter. One training fold is held out for validation, and the test set is scored once with the model chosen on validation.

Output:

- `results/preds/g3ii_<model>[_cbam]_rgb_s<seed>.csv`: `path, true, where` (`oof` or `test`) and one probability per class, in the order of `splits/classes.txt`.
- `models/g3ii_<model>[_cbam]_rgb_s<seed>.pt`: saved weights (git-ignored).

The `g3ii_` prefix keeps these files apart from `src/g3`. The shared scoreboard currently skips them, because its file names must start with `g1_`, `g2_` or `g3_`.

</details>

## Read the results with care

- **The test set is small.** One photo is 0.35 points, and a single model's 95% interval is about ±5 points.
- **The headline figures are a little optimistic.** The model shown for each generation is also its strongest on this test set.
- **G1 is a method transfer.** The 2015 paper graded amber colour; its data and code are not public, so its numbers are not reproduced.
- **Paper figures are higher than ours.** Chow reports 69.4% for Random Forest (ours 65.6%) and Kamatar et al. report 99.02% for DenseNet169 (ours 74.6%).
- **Published masks are diagnostic only.** They depend on the true class, so the headline results use label-free masks.
- **The near-duplicate thresholds are provisional.** Dropping the two flagged test photos takes MobileNetV2 from 77.3% to 77.2%.
- **There is no live prediction yet.** The dashboard shows stored test-set predictions.

## Repository layout

```text
app/          Dashboard (built page and sources) and demo notes
configs/      Shared protocol, headline models and review thresholds
data/         Manifests of the selected source files (paths only)
docs/         Protocol, provenance, method notes and team contracts
models/       Local model weights, not committed
results/      Predictions, tables, figures and audits
scripts/      Command-line entry points
splits/       Fixed class order and the canonical split
src/          gemstone_trends (shared data and evaluation), g1, g2, g3, g3-II
tests/        Tests for the evaluator, the dashboard build and the methods
```

More detail: [experiment protocol](docs/experiment_protocol.md) · [data provenance](docs/data_provenance.md) · [team contracts](docs/team_contracts.md)

## Sources and credits

- Sinkevicius, Lipnickas and Rimkus (2015), amber colour classification: the G1 method.
- Chow, B.H.Y. and Reyes-Aldasoro, C.C. (2022), "Automatic Gemstone Classification Using Computer Vision", *Minerals*, 12(1), 60. <https://doi.org/10.3390/min12010060>. Benchmark split and G2 method; reference code at [hybchow/gems](https://github.com/hybchow/gems).
- Kamatar et al. (2025): the G3 approach.
- [Gemstones Images](https://www.kaggle.com/datasets/lsind18/gemstones-images) on Kaggle. No licence was found on the dataset or reference repository pages, so please check before reusing any image.

Built as coursework for CM4604 Research Trends.
