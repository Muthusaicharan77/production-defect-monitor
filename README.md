# Production defect monitor

A noncommercial portfolio demonstrator on the public MVTec AD dataset: U-Net defect segmentation
trained on synthetic defects, with input-drift monitoring; lighting, blur, noise and contrast shifts
are simulations; the Azure ML job was validated locally only.

![Fixture replay: 20 clean images, then 20 brightened ones raise the drift alert](docs/demo.gif)

The GIF shows the local service and dashboard on **generated fixture images** (checkerboards, labelled
as fixture mode on screen). It shows that the alert wiring works end to end. How the monitor behaves
on real MVTec images is a different story, measured below.

## Problem

A visual inspection model on a production line is trained once and then sees whatever the camera
delivers. If the lighting changes or the lens gets dirty, the model's accuracy can drop without anyone
noticing, because nobody labels production images. This project trains defect segmentation models
for four MVTec AD textures (carpet, grid, leather, tile), measures how much four simulated camera
shifts hurt them, and tests whether a cheap input-drift monitor would have raised an alert.

## Data and training

- **Data:** MVTec AD (Bergmann et al.), carpet, grid, leather and tile, read from the pinned
  Hugging Face mirror `Voxel51/mvtec-ad`. Licence: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  see the [MVTec AD page](https://www.mvtec.com/research-teaching/datasets/mvtec-ad). This repository
  contains no images, masks or checkpoints, only aggregate metrics and plots.
- **Splits:** the official train set (good images only) is split 80/20 into train and validation by a
  seeded hash of the image id; the official test set (good and defective, 436 images) is used once,
  for the final assessment.
- **Synthetic defects:** the model never sees a real defect during training. Each training image also
  appears in an altered copy: a random rectangle (12–48 x 4–24 px on the 256x256 grid) is replaced by a
  blend of 30% original and 70% a patch from another image, shifted by ±35 grey levels. The rectangle
  is the training mask.
- **Model:** one U-Net per category (segmentation-models-pytorch 0.5.0, ResNet34 encoder initialized
  from ImageNet), 256x256 input, BCE loss, AdamW (lr 3e-4, weight decay 0.01), batch 8, mixed precision,
  12 epochs, best epoch chosen by Dice on synthetic validation defects.
- **Decision rules, frozen before any test image was scored:** image score = mean of the 656 highest
  pixel probabilities; image threshold = 95th percentile of validation good scores; pixel cutoff tuned
  on synthetic validation defects (0.1 to 0.9). Thresholds are stored in `bundle.json` with each
  checkpoint's SHA-256.
- **Baseline:** each image resized to 16x16, scored by mean absolute distance to the nearest
  training image of the same category.
- **Compute:** Kaggle, one Tesla T4 (driver 580.178.04, CUDA 12.6, torch 2.8.0+cu126). Training all
  four models took 365 s; the full session including data download and assessment took 48 min. The
  whole build used about 59 GPU minutes (timing run in [`results/timing/RUN.md`](results/timing/RUN.md),
  full run in [`results/full/RUN.md`](results/full/RUN.md)).

## Clean results

Official MVTec test set, no shift. Square brackets are 95% bootstrap intervals over test images
(2,000 resamples, stratified by good/defective). Dice and IoU are per defective image at native
resolution, then averaged. "Good flagged" is the share of good test images called defective.

| category | test images (good / defective) | baseline AUROC | U-Net AUROC | Dice | IoU | accuracy | good flagged |
|---|---|---|---|---|---|---|---|
| carpet | 117 (28 / 89) | 0.43 [0.34, 0.54] | 0.87 [0.79, 0.94] | 0.37 [0.31, 0.43] | 0.27 [0.22, 0.32] | 0.83 [0.76, 0.90] | 21% |
| grid | 78 (21 / 57) | 0.82 [0.69, 0.93] | 0.88 [0.74, 0.99] | 0.37 [0.30, 0.44] | 0.26 [0.21, 0.32] | 0.51 [0.42, 0.60] | 10% |
| leather | 124 (32 / 92) | 0.67 [0.57, 0.77] | 0.99 [0.98, 1.00] | 0.38 [0.33, 0.43] | 0.26 [0.23, 0.30] | 0.81 [0.77, 0.85] | 72% |
| tile | 117 (33 / 84) | 0.73 [0.64, 0.82] | 0.98 [0.96, 1.00] | 0.37 [0.30, 0.43] | 0.27 [0.22, 0.32] | 0.85 [0.79, 0.91] | 0% |

The U-Net ranks defective above good images much better than the baseline in every category
(AUROC 0.87 to 0.99 against 0.43 to 0.82). Segmentation overlap is modest: mean Dice 0.37 to 0.38.
The model was trained only on pasted rectangles, so it finds that something is wrong more reliably
than it outlines the real defect shape.

Two numbers need the drift section to make sense: leather flags 72% of good test images, and grid
reaches only 51% accuracy. Grid misses most defects at its frozen threshold, mainly bent mesh and
glue (table below).

Per defect type ("missed images" = defective images scored below the image threshold):

| category | type | n | missed images | mean Dice |
|---|---|---|---|---|
| carpet | color | 19 | 3 | 0.64 |
| carpet | cut | 17 | 6 | 0.14 |
| carpet | hole | 17 | 0 | 0.26 |
| carpet | metal contamination | 17 | 0 | 0.49 |
| carpet | thread | 19 | 5 | 0.30 |
| grid | bent | 12 | 10 | 0.19 |
| grid | broken | 12 | 6 | 0.40 |
| grid | glue | 11 | 10 | 0.28 |
| grid | metal contamination | 11 | 6 | 0.61 |
| grid | thread | 11 | 4 | 0.38 |
| leather | color | 19 | 0 | 0.37 |
| leather | cut | 19 | 0 | 0.37 |
| leather | fold | 17 | 0 | 0.36 |
| leather | glue | 19 | 0 | 0.41 |
| leather | poke | 18 | 0 | 0.37 |
| tile | crack | 17 | 2 | 0.38 |
| tile | glue strip | 18 | 0 | 0.63 |
| tile | gray stroke | 16 | 1 | 0.51 |
| tile | oil | 18 | 10 | 0.02 |
| tile | rough | 15 | 5 | 0.30 |

Leather finds every defect. The weak spots are defects unlike a pasted patch: tile oil stains (10 of
18 missed, Dice 0.02), bent grid wires (10 of 12 missed) and glue on grid (10 of 11 missed).

## Shift replay and failure analysis

Each test image was also scored under four simulated shifts applied to the native image:
**bright** (+40 grey levels), **blur** (Gaussian, 9x9, sigma 2), **noise** (Gaussian, sigma 12, fixed
seed per image) and **contrast** (scaled by 0.6 around grey 128). Changes are paired, on the same
images and the same bootstrap resamples as the clean result.

![Performance change and alert rate per shift](docs/shift.png)

| category | condition | accuracy change (pp) | AUROC change | Dice change (pp) | median window score | alert threshold | alerts / 100 |
|---|---|---|---|---|---|---|---|
| carpet | clean | – | – | – | 10.3 | 2.57 | 100 |
| carpet | bright | -6.8 [-13.7, +0.0] | -0.56 [-0.67, -0.45] | -32.8 [-38.9, -26.9] | 95.5 | 2.57 | 100 |
| carpet | blur | -12.8 [-19.7, -6.0] | -0.19 [-0.26, -0.12] | -5.9 [-8.6, -3.7] | 29.7 | 2.57 | 100 |
| carpet | noise | +1.7 [-1.7, +5.1] | +0.00 [-0.01, +0.02] | -1.6 [-2.4, -0.8] | 10.1 | 2.57 | 100 |
| carpet | contrast | -6.8 [-13.7, +0.0] | -0.55 [-0.65, -0.45] | -30.1 [-36.1, -24.3] | 67.5 | 2.57 | 100 |
| grid | clean | – | – | – | 4.8 | 1.82 | 100 |
| grid | bright | +35.9 [+26.9, +46.2] | +0.03 [-0.02, +0.11] | -5.6 [-14.3, +3.0] | 10.6 | 1.82 | 100 |
| grid | blur | -15.4 [-23.1, -7.7] | -0.14 [-0.26, -0.03] | -13.2 [-16.4, -10.0] | 6.0 | 1.82 | 100 |
| grid | noise | +1.3 [-2.6, +5.1] | +0.00 [-0.02, +0.03] | -0.4 [-1.8, +1.0] | 4.6 | 1.82 | 100 |
| grid | contrast | -24.4 [-33.3, -15.4] | +0.00 [-0.04, +0.03] | -14.8 [-19.6, -10.4] | 10.5 | 1.82 | 100 |
| leather | clean | – | – | – | 12.0 | 2.22 | 100 |
| leather | bright | -7.3 [-11.3, -3.2] | -0.39 [-0.49, -0.30] | -35.9 [-40.9, -31.2] | 37.2 | 2.22 | 100 |
| leather | blur | -0.8 [-4.0, +1.6] | -0.03 [-0.06, -0.00] | +0.3 [-1.1, +1.6] | 14.1 | 2.22 | 100 |
| leather | noise | +0.8 [-1.6, +3.2] | -0.00 [-0.01, +0.00] | +1.0 [+0.2, +1.9] | 14.9 | 2.22 | 100 |
| leather | contrast | -7.3 [-11.3, -3.2] | -0.46 [-0.56, -0.37] | -35.9 [-40.9, -31.2] | 28.6 | 2.22 | 100 |
| tile | clean | – | – | – | 3.0 | 2.04 | 100 |
| tile | bright | -12.8 [-18.8, -6.8] | -0.19 [-0.27, -0.12] | -11.1 [-17.3, -4.8] | 12.7 | 2.04 | 100 |
| tile | blur | -12.0 [-19.7, -5.1] | -0.08 [-0.13, -0.03] | -13.9 [-17.6, -10.2] | 6.2 | 2.04 | 100 |
| tile | noise | -1.7 [-5.1, +1.7] | +0.01 [-0.01, +0.04] | -1.9 [-3.1, -0.8] | 2.7 | 2.04 | 100 |
| tile | contrast | -15.4 [-23.9, -6.8] | -0.27 [-0.36, -0.18] | -18.3 [-23.4, -13.1] | 19.4 | 2.04 | 100 |

**What the shifts do to the model.** Brightness and contrast hurt most. In carpet and leather the
AUROC falls by 0.39 to 0.56 and Dice by 30 to 36 percentage points. Blur costs carpet and grid
0.14 to 0.19 AUROC, and leather hardly at all. Noise at sigma 12 changes AUROC by less than 0.02 and
Dice by less than 2 points in every category. Grid's +36 point accuracy gain under brightening is
not an improvement: its AUROC change interval includes zero, so the ranking is unchanged. Brighter
images simply push more scores over a threshold that was missing most grid defects.

**What the drift monitor does.** The monitor looks at the last 20 images of a category. It compares
their mean grey level, contrast and edge strength, and the mean of the model's 512-d encoder
embedding, with the training images, scaled so that a typical validation window scores 1. The alert
fires above the 95th percentile of 500 validation windows (thresholds 1.8 to 2.6).

On MVTec it alerted on **100 of 100 windows in every condition, including clean**. So on this
benchmark the monitor does not separate a lighting change from no change. The cause is in the data,
not in the shifts. MVTec's test "good" images were not taken under the same conditions as its train
"good" images:

| category | mean grey, train | val | test good | spread across train images (SD) |
|---|---|---|---|---|
| carpet | 0.355 | 0.354 | 0.371 | 0.009 |
| grid | 0.448 | 0.446 | 0.408 | 0.039 |
| leather | 0.296 | 0.293 | 0.341 | 0.020 |
| tile | 0.466 | 0.456 | 0.451 | 0.032 |

Leather's test images are about two training SDs brighter, carpet's about 1.8 SDs. Averaging 20
images shrinks image-to-image noise by about 4.5x, so a shift of that size puts every clean test
window far above the threshold (median clean window scores 3.0 to 12.0). The same shift is why
leather flags 72% of its good test images. Validation and test images go through the same code;
the comparison above was computed from the raw image files. Nothing was recalibrated on test data:
the numbers are published as measured.

The honest reading: the monitor is sensitive enough to notice a small change in acquisition
conditions, which is what it is for, but MVTec's own train/test gap is already such a change. A
fair test of alert rates would need clean production images taken under the training conditions,
which this benchmark does not provide.

**The worst real defects.** The two lowest-Dice defective images per category (`reports/worst.csv`,
overlays kept locally in `work/overlays`) all have Dice 0. Seven of the eight are complete misses
with no predicted pixels: small low-contrast stains (carpet colour x2, leather colour, leather glue,
grid glue), a thin tile crack, and a large rough tile patch whose texture blends into the pattern.
The eighth (grid glue) is predicted in the wrong place, on a bright area of the mesh.

## Reproduce

Requirements: [uv](https://docs.astral.sh/uv/) 0.13.15, CPython 3.11.14, Docker for the service.

```bash
uv python install 3.11.14
uv sync --locked --extra cpu
uv run --locked --extra cpu pytest -q            # unit and fixture tests

# data: downloads the pinned MVTec subset (about 1.8 GB) into work/data
uv run --locked --extra cpu python -m inspectline prepare --root work/data

# training and assessment run on Kaggle: build the notebook, import it into a private Kaggle
# notebook (GPU T4, Internet on), set RUN_MODE = "full", Save & Run All, download defect-run.tgz
uv run --locked --extra cpu python -m inspectline notebook --out work/defect-monitor.ipynb
uv run --locked --extra cpu python -m inspectline unpack --archive work/defect-run.tgz --dest work/run

# reports and overlays (CPU)
uv run --locked --extra cpu python -m inspectline drift-report --scores work/run/scores.jsonl \
  --bundle work/run/bundle.json --out work/run/reports
uv run --locked --extra cpu python -m inspectline overlays --data work/data --run work/run --out work/overlays
# CPU re-assessment, same code as on Kaggle: inspectline assess --data work/data --run work/run --device cpu
```

Service and fixture replay (FastAPI, SQLite prediction log, dashboard at `http://127.0.0.1:8000/`):

```bash
docker build -t defect-monitor:local .
mkdir -p work/service && d=$(mktemp -d "$PWD/work/service/run.XXXXXX") && chmod 777 "$d"
docker run --rm -d --name defect-monitor -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$d,dst=/var/defect" \
  -e DEFECT_FIXTURE=1 -e DEFECT_DB_PATH=/var/defect/smoke.sqlite defect-monitor:local
uv run --locked --extra cpu python -m inspectline replay --base-url http://127.0.0.1:8000 --interval 1 --expect-fixture
docker stop defect-monitor
```

For the trained models, mount `work/run` read-only at `/models`, set `DEFECT_RUN_DIR=/models` and
leave out `DEFECT_FIXTURE`; the service checks every checkpoint hash before it reports ready.

Azure ML: [`azure-job.yml`](azure-job.yml) is a command job for the same training entry point.
`python -m inspectline azure-check --job azure-job.yml --schema work/commandJob.schema.json` validates it
against Microsoft's pinned commandJob schema, and the job's command ran in the Docker image on fixture
data. It has never been submitted to Azure.

**Where each check ran.** Unit tests, data preparation, reports, the Docker service check and the
Azure check ran on a Raspberry Pi 5 (Linux aarch64). Training and assessment ran on Kaggle (x86_64,
Tesla T4). GitHub Actions runs the tests and the container replay on ubuntu-24.04 x86_64 on every push.

## Limits

- Four texture categories of one public benchmark; no object categories, no production data.
- Trained on synthetic defects only, so real defect shapes are outlined poorly (Dice 0.37 to 0.38).
- The camera shifts are simulations on still images, not real lighting or optics changes.
- The drift monitor's alert rate on MVTec is not informative, because the test set already differs
  from the training set (see above). The fixture demo shows the mechanism, not field performance.
- One training run per category with one seed; the intervals describe variation over test images,
  not over training runs.
- The Azure ML job was validated locally only.
- Noncommercial: the MVTec AD licence (CC BY-NC-SA 4.0) applies to anything derived from the data.
  The code is MIT licensed.
