# Gemstone Classification Evolution

Reproducible project comparing gemstone image classification approaches from
2015, 2022, and 2025. The common 2022 benchmark, data split, prediction format,
and evaluator are shared by all method packages.

## Project layout

    configs/                    Shared protocol and review thresholds
    data/manifests/             Selected source-file manifests (paths only)
    app/                        Offline viva dashboard and demo notes
    docs/                       Protocol, provenance, team contracts
    src/gemstone_trends/         Shared data and scoreboard code
    src/g1/ src/g2/ src/g3/  src/g3-II   Stable method-package boundaries
    scripts/                    Thin command-line entry points
    splits/                     Fixed class order and canonical split CSV
    results/                    Generated predictions, tables, figures, audits
    models/                      Local/shared model weights; never committed
    notebooks/                   Exploration only; shared code lives under src/

The dataset directory is ignored by Git. The project stores only paths,
manifests, source code, and generated numeric results.

## Setup

Use Python 3.10 or newer. The pinned baseline requirements are in
requirements.txt; CNN, image-processing, and demo dependencies are split into
optional requirement files. From the project root:

    py -3.12 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
    python -m pip install -e .

## Data and scoreboard

The raw Kaggle download has 87 classes. The canonical Chow benchmark uses 68
classes and the paper's selected 2,042/284 train/test files; filtering by class
alone would incorrectly retain 207 additional training images. The selected
file manifests are required to build the fixed split. The class-level
omissions and the 207 omitted retained-class training paths are recorded in
splits/excluded_classes.csv and splits/excluded_training_images.csv.

    python scripts/build_split.py --data-root ".\Gem Stone Images Dataset"
    python scripts/audit_duplicates.py
    python scripts/check_predictions.py results/preds/g2_rf_labelfree_s0.csv
    python scripts/evaluate.py

The duplicate audit emits candidate pairs and a contact sheet for manual
threshold review. Record the selected thresholds before reporting any
de-duplicated result. evaluate.py accepts any subset of prediction files, so
the scoreboard can be regenerated as packages deliver results.

For each final test prediction file, the evaluator writes both full-test and
test_no_dup scores. The latter drops test images whose high-confidence
duplicate group also contains a training image; the full-test result remains
available alongside it.

## Viva dashboard

Open it in a browser: <https://saqibshouqi.github.io/gemstone-classification-evolution/>

`app/dashboard/gemstone_dashboard.html` shows the results of all three
generations in one offline page: open it in Chrome or Edge. For the viva copy
with test photos, run `python scripts/build_dashboard.py --viva`. See
[app/dashboard/README.md](app/dashboard/README.md).

## G1: 2015 rebuild

A re-implementation of the 2015 amber colour method (Sinkevicius et al.) on the
shared split: stone mask, grey + HSV pixels, concentric 400-pixel rings, 16
colour statistics per ring, a decision tree on rings with a vote per stone, and
committees of 16 trees (random subsets or Half&Half). This is a method-transfer
test on a different problem (68 gem varieties from web photos, not amber colour
grades), not a reproduction of the paper's numbers; the paper's data and code
are not public. See docs/g1_implementation.md for the mapping to the paper and
the choices the paper leaves open, and docs/g1_handoff.md for hand-off notes.

G1 needs OpenCV and G2's label-free masks. Build the masks once, then link
G2's folder to the name G1 expects (PowerShell; on macOS/Linux use
`ln -s g2_labelfree masks/labelfree`):

    python -m pip install -r requirements-g1.txt
    python -m pip install -e ".[g2]"
    python -m g2.segmentation --modes saturation grey labelfree
    New-Item -ItemType Junction -Path masks\labelfree -Target masks\g2_labelfree

Run from the repository root. `--data-root .` is needed because the split's
paths start with "Gem Stone Images Dataset/" (see the data policy above):

    python -m tests.test_g1
    python -m src.g1.run_g1 final --data-root . --mode labelfree --seeds 0 1 2 3 4 --models dt-allpix dt-rings400 random16-rings400 hh16-rings400
    python scripts/check_predictions.py results/preds/g1_hh16-rings400_labelfree_s0.csv

Top-1 on the 284-image test set, label-free masks, mean of 5 seeds
(results/g1/final_labelfree.csv): all pixels one tree 42.8, 400-px rings one
tree 59.8, 16 trees with random subsets 62.8, 16 trees with Half&Half 63.1.
G1 uses the paper's fixed settings with no tuning. Three images have an empty
label-free mask and fall back to the whole image. Tables in
results/tables/g1_standin_split came from an earlier stand-in split and are not
comparable. Not yet done: a run with the published (oracle) masks.

## G2: 2022 anchor

Install G2's class-balancing dependency, then train the Random Forest anchor on
the label-free Otsu selector. This writes the shared-format held-out test
prediction file, a reusable model artifact, and the fold-search table:

    python -m pip install -e ".[g2]"
    python -m g2.training --models rf --mode labelfree --seed 0
    python scripts/check_predictions.py results/preds/g2_rf_labelfree_s0.csv
    python scripts/evaluate.py results/preds/g2_rf_labelfree_s0.csv

Omit --seed to run the protocol seeds 0 through 4. Other classifier grids use
the same fixed features and fold-safe SMOTE:

    python -m g2.training --models lr lda knn dt nb svm --mode labelfree

See docs/g2_anchor.md for mask details, feature definitions, grid parameters,
and why the published per-class mask mode is diagnostic-only. G2 also provides
fixed gray and saturation controls; masks and feature caches are generated
locally and ignored by Git.

The completed seven-classifier comparison, E3 feature ablation, paper-reference
table, and duplicate-excluded results are summarized in
docs/g2_reproduction_report.md. Regenerate the report after evaluation with:

    python scripts/evaluate.py
    python scripts/render_g2_report.py

See docs/experiment_protocol.md for the split and prediction contracts and
docs/data_provenance.md for dataset limits.

## G3-II: fine-tuned deep networks (`src/g3-II/g3_train.py`)

A second G3 implementation. It fine-tunes ImageNet-pretrained DenseNet169, ConvNeXt-Small and MobileNetV2
on the shared Chow 68-class split, with an optional CBAM attention block on ConvNeXt. It is a
re-implementation from the description in Kamatar et al. (2025), not the authors' code. Hyper-parameters the
paper does not give (epochs, learning rates, batch size, unfrozen layers, augmentation) are our own choices.
Output files are prefixed `g3ii_` so they do not collide with `src/g3`.

### Setup
Run all commands from the repository root.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install numpy pandas pillow torch torchvision
```

Put the gemstone images under `data/images/` (git-ignored) so that `data/images/train/...` and
`data/images/test/...` exist. The script reads `splits/chow68.csv` and `splits/classes.txt`
and checks at start-up that every image file is found.

### Run
Quick check (1 epoch per stage, about a few minutes on CPU):

```powershell
python src/g3-II/g3_train.py --model densenet169 --epochs_a 1 --epochs_b 1
```

Full run, one model and one seed:

```powershell
python src/g3-II/g3_train.py --model densenet169 --seed 0
```

Models: `densenet169`, `convnext_small`, `mobilenet_v2` (and `densenet201`).
Attention ablation: `--model convnext_small --cbam`.

All models, seeds 0 to 4 (a GPU is strongly recommended, for example Google Colab):

```powershell
foreach ($m in "densenet169","convnext_small","mobilenet_v2") {
  foreach ($s in 0..4) { python src/g3-II/g3_train.py --model $m --seed $s }
}
foreach ($s in 0..4) { python src/g3-II/g3_train.py --model convnext_small --cbam --seed $s }
```

Options: `--seed`, `--val_fold` (0 to 4), `--img_root` (default `data/images`), `--bs` (32),
`--epochs_a` (5), `--epochs_b` (25), `--patience` (5).

### Method
Stage A trains only the new 68-way head. Stage B also unfreezes the deepest layers, with early
stopping on validation loss. SGD for DenseNet and ConvNeXt, RMSprop for MobileNetV2. Input is 224 x 224 RGB
with ImageNet normalisation; augmentation is crop, flip, rotation and brightness/contrast jitter
(no hue or saturation jitter). One training fold is held out for validation; the test set is scored once,
with the model chosen on validation.

### Output
- `results/preds/g3ii_<model>[_cbam]_rgb_s<seed>.csv`: `path, true, where` (`oof` or `test`) and one
  probability per class, in the order of `splits/classes.txt`.
- `models/g3ii_<model>[_cbam]_rgb_s<seed>.pt`: saved weights (git-ignored).

Score the prediction files with the shared scoreboard (`report.py`).
