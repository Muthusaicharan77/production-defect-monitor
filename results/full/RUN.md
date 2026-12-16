# Kaggle full run (spec T5 part 2, T6, T7)

- Notebook: https://www.kaggle.com/code/arrydauror/defect-monitor (private), version 3 "full 085a51a",
  log https://www.kaggle.com/code/arrydauror/defect-monitor/log?scriptVersionId=383700772
- Source commit embedded in the notebook: 085a51aed64250f8e8bd497034d44b06ca7801c1
- Session: GPU T4 x2 setting (Kaggle's editor offered no single-T4 option); one Tesla T4 used
- Status: successfully ran in 2,892.7 s (48.2 GPU minutes). With the 10.1-minute timing run and the
  0.3-minute failed first setup, the build used about 59 GPU minutes of the 4 h budget.
- Config (`train.json`): ResNet34 U-Net, ImageNet encoder, 256x256, batch 8, AdamW lr 3e-4,
  weight decay 0.01, AMP, seed 42, `EPOCHS = 12`, `TRAIN_MINUTES = 140`
- Training: all four categories `complete` after 12 epochs, 365.1 s of training in total
  (per-category seconds: carpet 105.2, grid 88.1, leather 86.8, tile 84.9); `history.csv` has the
  per-epoch loss and synthetic-defect validation Dice
- Assessment: 2,180 test rows (436 images x 5 conditions) and 203 validation rows in `scores.jsonl`;
  thresholds frozen in `bundle.json` from train and val before any test row was scored; the four
  `best.pt` SHA-256 values in the bundle match the downloaded checkpoints
- Archive: `defect-run.tgz`, 366,449,958 bytes, sha256 9da3741d11f43c6e365960b307c9e83a7d5c5f56d9885e6bf4c52b5db832fde3
  (kept in `work/`, not committed)
- Reports here: `clean.csv` and `defect_types.csv` (written on Kaggle by `assess`), `shifts.csv` and
  `shift.png` (`drift-report` on the Pi from the downloaded `scores.jsonl` and `bundle.json`)

## Drift monitor: clean windows alert too

The monitor alerted on 100 of 100 windows in every category and condition, including **clean**
(no simulated shift). Validation and test images go through the same code path, so this was traced to
the images themselves: MVTec AD's test "good" images differ from its train "good" images.
Mean gray level per image on the 256x256 grid (`drift.luminance_stats`, computed on the Pi from
`work/data`), mean over images and the standard deviation across images:

| category | train | val | test good | SD across train images |
|---|---|---|---|---|
| carpet | 0.355 | 0.354 | 0.371 | 0.009 |
| grid | 0.448 | 0.446 | 0.408 | 0.039 |
| leather | 0.297 | 0.293 | 0.341 | 0.020 |
| tile | 0.466 | 0.456 | 0.451 | 0.032 |

A window averages 20 images, which shrinks image-to-image noise by about 4.5x, so a difference of one
to two and a half image SDs puts clean test windows far above a threshold calibrated on validation
windows (median clean window score 3.0 to 12.0 against thresholds 1.8 to 2.6). The same shift explains
leather's 72% false-positive rate on good test images. Nothing was recalibrated on test data; the
results are published as measured.
