# Kaggle timing run (spec T5, part 1)

- Notebook: https://www.kaggle.com/code/arrydauror/defect-monitor (private), version 2 "timing 085a51a"
  (version 1 on 238b112 failed after 16 s in setup: no ensurepip on Kaggle's Python 3.13 image; fixed in 085a51a)
- Commit: 085a51aed64250f8e8bd497034d44b06ca7801c1
- Session: accelerator setting GPU T4 x2; the run used one Tesla T4 (driver 580.178.04, CUDA runtime 12.6,
  torch 2.8.0+cu126, Python 3.11.14 x86_64)
- Status: successfully ran in 606.5 s (10.1 GPU minutes); GPU quota after the run: 0:10 of 30 h used
- Data preparation (full `prepare`): 470.8 s (7.8 min)
- Timing on carpet, batch 8, 10 warm-up + 50 measured optimizer steps: median 0.0713 s/step,
  p95 0.0747 s/step, peak allocated 783 MiB

## Budget gate (spec "Training budget")

| term | minutes |
|---|---|
| pilot (whole timing session) | 10.1 |
| preparation | 7.8 |
| training, 1.25 x 2448 x 0.0747 s / 60 | 3.8 |
| final preparation and assessment reserve | 45 |
| **estimate** | **66.8** |

66.8 min is within 240 min and within the remaining quota, so the full run keeps `EPOCHS = 12`
and sets `TRAIN_MINUTES = min(140, 210 - 7.8 - 45) = 140`.
