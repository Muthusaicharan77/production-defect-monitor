# Build decisions

Approved by the candidate on 2026-12-14, before any code was written. Everything below is
pre-approved for this build; anything outside it is a new question.

## Repository
- Name `production-defect-monitor`, **public** on GitHub from the start, **MIT** licence for the code.
- The README credits MVTec AD and links its licence (CC BY-NC-SA 4.0). No dataset pixels, masks,
  data-derived montages, checkpoints, SQLite files or Kaggle outputs are committed; only aggregate
  metrics, plots and independently generated fixture visuals.
- Commit after each passing step; push to `main` after each finished task. Never force-push.
  (The candidate lifts the auto-mode `git push` deny rule for this.)

## Platform
- Development, tests and Docker checks run on the Raspberry Pi 5 (Linux aarch64), not the spec's
  x86_64 laptop. `uv.lock` resolves for both; GitHub Actions CI on ubuntu-24.04 x86_64 covers the
  spec's platform. The README says where each check ran.
- Docker: the candidate adds himself to the `docker` group and restarts the session before T8.
  T1-T7 go ahead without Docker.

## Kaggle
- The coding agent runs T5 itself in the candidate's signed-in Kaggle (the Pi's Chromium): private
  notebook, upload of the generated .ipynb, T4 GPU, internet on, Save & Run All, log checks,
  download of the output archive. Anything Kaggle asks to accept or verify goes to the candidate.
- GPU budget: **4 h total**. Timing run at most 30 min; full run at most 3.5 h (training cap
  140 min, final preparation and assessment 45 min).
- Notebooks private. Checkpoints stay in the private notebook output (attached as input if a resume
  is needed); no Kaggle dataset. `defect-run.tgz` is downloaded to `work/` (git-ignored).

## Budget overrun
- Spec fallback: 12 -> 6 epochs for all four categories, decided before any test metric is seen and
  documented in the README. If that still does not fit, stop and ask.

## Wording
- README: "A noncommercial portfolio demonstrator on the public MVTec AD dataset: U-Net defect
  segmentation trained on synthetic defects, with input-drift monitoring; lighting, blur, noise and
  contrast shifts are simulations; the Azure ML job was validated locally only."
- Applications may say: "I built a defect segmentation model on public industrial images and added
  drift monitoring that raises an alert when lighting changes." Never presented as company or
  production experience.

## Definition of done
- `uv run --locked --extra cpu pytest -q` passes; the Docker fixture check (T8) passes; README has the
  four-category clean comparison and the paired shift results (T6-T7); CI green; tag `v1.0`;
  60-second demo GIF of the lighting alert.
- Results below the baseline, or shifts the monitor misses, are published as measured. No tuning
  on the test set.

## Demo
- The coding agent records the 60 s fixture replay of the dashboard with the Chrome GIF recorder;
  the candidate approves the GIF before it is committed.
