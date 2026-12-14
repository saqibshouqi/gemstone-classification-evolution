# Viva dashboard

One HTML file that shows the results of all three generations. It needs no
server and no internet: open it by double-clicking.

| File | Photos | Use |
|---|---|---|
| `gemstone_dashboard.html` | none | committed; safe to share |
| `local/gemstone_dashboard_viva.html` | test photos and Grad-CAM | build it yourself for the viva; never commit or send it |

The dataset has no redistribution licence
([data_provenance.md](../../docs/data_provenance.md)), so anything containing its
photos stays on our own machines. Git ignores `app/dashboard/local/`.

## Build the viva copy

The dataset folder `Gem Stone Images Dataset` must be at the repository root.

    pip install -r requirements.txt
    python scripts/build_dashboard.py --viva

It is a single file, so it can be copied to any laptop or USB stick.

## Keys

| Key | Action |
|---|---|
| Right arrow, PageDown | next section (works with a presenter clicker) |
| Left arrow, PageUp | previous section |
| 1 to 7 | jump to a section |
| `[` and `]` | previous or next photo in the explorer |
| F | full screen |
| T | light or dark |
| ? | list of keys |

## Before the viva

1. Open the viva copy on the laptop you will present from, in Chrome or Edge.
2. Go to **Method** and press **Run page self-test**. It should report no errors.
3. Press **F** for full screen. Without it the browser bars take height and some
   sections need scrolling.
4. Check it on the projector. If the text is small, use Ctrl and + in the browser.
5. Keep a PDF of the page as a fallback: in the browser press Ctrl+P, choose
   "Save as PDF", landscape, with background graphics on.

## After results change

    python scripts/evaluate.py
    python scripts/build_dashboard.py --viva

The build stops with a message if the predictions and the result tables disagree.
Commit the refreshed `gemstone_dashboard.html` with the new results; a test fails
if it is out of date.

## What it does not show

- No live prediction. The photo explorer shows predictions stored by the
  evaluation runs.
- No speed, model-size or robustness figures, because they were not measured.

## Source

Edit the files in `src/` and rebuild; do not edit the built HTML. Figures quoted
from the 2022 and 2025 papers are in `reference_values.yaml`.
