# Production Defect Monitor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A noncommercial inspection demonstrator on four MVTec AD texture categories: per-category ResNet34 U-Nets trained on synthetic defects, a frozen evaluation against a nearest-normal baseline, a paired lighting/blur/noise/contrast shift study with a calibrated drift monitor, and a FastAPI + SQLite service with a replayable dashboard.

**Architecture:** One Python package `inspectline`, driven by `python -m inspectline <command>`. Data comes from the pinned Hugging Face mirror over stdlib HTTP; training runs on one Kaggle T4 from a generated notebook that embeds the tracked source and lock; assessment runs on Kaggle right after training and writes per-row JSONL; aggregate reports, the service, Docker and the Azure check run on the Pi.

**Tech Stack:** CPython 3.11.14, uv 0.13.15, torch 2.8.0 / torchvision 0.23.0 (CPU and cu126), segmentation-models-pytorch 0.5.0, OpenCV headless 4.12.0.88, NumPy 2.2.6, scikit-learn 1.7.2, Pillow 11.3.0, matplotlib 3.10.6, FastAPI 0.116.1, Uvicorn 0.35.0, httpx 0.28.1, pytest 8.4.2, PyYAML 6.0.2, jsonschema 4.25.1, SQLite (stdlib).

**Spec:** `docs/spec.md` (all numbers, formulas and test names come from there). **Decisions:** `docs/decisions.md` (overrides the spec where they differ: Pi aarch64 host, GitHub push after each task, agent runs Kaggle and records the GIF).

## Global Constraints

- Python `==3.11.14` (`.python-version`, `requires-python`), every direct pin from spec "Checked facts", committed `uv.lock`, `[tool.uv] package = false`. Matplotlib backend Agg.
- Lock must resolve for Linux x86_64 (CI, Kaggle) **and** Linux aarch64 (the Pi): `[tool.uv] environments = ["sys_platform == 'linux'"]`; extras `cpu` and `cu126` declared conflicting; torch/torchvision from `https://download.pytorch.org/whl/cpu` resp. `/whl/cu126` only (explicit indexes).
- Dataset: `Voxel51/mvtec-ad` at revision `30a183a3b96e3aef953f230784b123b719b09d97`, categories carpet, grid, leather, tile. CC BY-NC-SA 4.0: no pixels, masks, montages, checkpoints, SQLite or Kaggle output in Git. Commit only aggregates and fixture visuals.
- Seeds: synthesis `42:<epoch>:<id>`, split `42:<filepath>`, noise `77:<id>`, val windows 43, bootstrap 44, test windows 45, torch 42.
- Free compute only, one T4 on `cuda:0`, 4 GPU hours total (timing ≤30 min, full ≤3.5 h). Check Kaggle quota before each run.
- Labels in all docs: shifts are *simulations*, training defects *synthetic*, Azure *validated locally only*. No result without a run in `work/` or `results/` behind it.
- Commit after each passing step; `git push` after each finished task (never force). If push is denied, keep committing and report it.
- All CLI commands exit nonzero on any failure (the notebook relies on this).

`cpu` below means `cpu() { uv run --locked --extra cpu python -m inspectline "$@"; }`; `t` means `uv run --locked --extra cpu pytest -q`.

## Review Focus

1. **Grayscale MVTec images.** `grid` PNGs are single-channel; decoding must always yield HxWx3 uint8 RGB (also RGBA uploads to the service). Test: `test_gray_and_rgba_decode` (Task 2), `test_predict_gray_png` (Task 9).
2. **Interrupted download on the Pi or Kaggle.** A killed `prepare` must leave no partial file under its final name, and a rerun must complete without refetching finished files. Test: `test_prepare_resume_after_interrupt` (Task 2).
3. **Truncated or empty upload / missing request ID.** Must return 422 and write no row, never 500. Test: extended `test_bad_input_leaves_no_rows` (Task 9).
4. **Failed subprocess inside the notebook.** A failing `prepare`/`train` must stop the notebook run, not continue into packing an empty archive. Test: `test_notebook_cells_check_returncode` (Task 4).
5. **Unsafe output archive.** `defect-run.tgz` members with absolute paths, `..` or links must be refused before extraction (resume on Kaggle and unpack on the Pi). Test: `test_safe_extract_rejects_traversal` (Task 4).

---

### Task 1: Pin and smoke-test the environment (spec T1)

**Files:** Create `.python-version`, `pyproject.toml`, `uv.lock`, `.dockerignore` (stub, completed in Task 9), `inspectline/__init__.py`, `inspectline/__main__.py`, `inspectline/env.py`, `tests/test_env.py`.

**Interfaces:**
- Produces: `inspectline.env.smoke(device: str) -> dict` with keys `python, torch, torchvision, cv2, sqlite, device, cuda_check`; for `cuda` it runs one conv forward + backward on `cuda:0` and reports both results. CLI `python -m inspectline smoke --device {cpu,cuda}` prints the dict as JSON. `__main__.py` uses argparse subcommands; later tasks add theirs.

- [ ] **Step 1: Bootstrap uv** — run the spec "Environment" block up to `uv python install 3.11.14`. Expected: `uv --version` → `uv 0.13.15`.
- [ ] **Step 2: Write failing `tests/test_env.py::test_versions_and_ops`**

```python
def test_versions_and_ops():
    import sys, sqlite3, numpy as np, cv2, torch, torchvision
    assert sys.version.split()[0] == "3.11.14"
    assert torch.__version__.startswith("2.8.0") and torch.version.cuda is None   # CPU build on x86_64 and aarch64
    keep = torchvision.ops.nms(torch.tensor([[0., 0, 10, 10]]), torch.tensor([0.9]), 0.5)
    assert keep.tolist() == [0]
    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    ok, buf = cv2.imencode(".png", img); assert ok
    assert (cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) == img).all()
    con = sqlite3.connect(":memory:"); assert con.execute("select 1").fetchone() == (1,)
```
(Decision "Platform": the spec's "+cpu suffix" check becomes `torch.version.cuda is None`, because aarch64 CPU wheels may not carry the suffix.)
- [ ] **Step 3: Write `pyproject.toml`** with the pins and index/extra layout from Global Constraints; `uv lock`; `uv sync --locked --extra cpu`. If the resolver fails: show the conflict and stop before changing any direct pin.
- [ ] **Step 4: Implement `env.smoke` and the `smoke` subcommand.**
- [ ] **Step 5: Verify** — `t tests/test_env.py` PASS; `cpu smoke --device cpu` prints JSON with python 3.11.14 and torch 2.8.0.
- [ ] **Step 6: Commit and push** (`chore: pin environment and smoke test`).

### Task 2: Dataset manifest (spec T2)

**Files:** Create `inspectline/data.py`, `tests/test_data.py`. Modify `__main__.py`.

**Interfaces:**
- Produces: `REVISION`, `CATEGORIES = ("carpet","grid","leather","tile")`, `prepare(root: Path, train_only: bool = False, fetch=None) -> dict` (returns counts per category/split, `n_images`, `n_masks`, `payload_bytes`), `read_sample(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray]` (RGB uint8 HxWx3, bool mask HxW at native size; good → zeros), `read_rgb(path_or_bytes) -> np.ndarray` (always 3-channel RGB), `load_rows(csv_path: Path) -> list[dict]`. `fetch(url: str, dest: Path) -> None` is injectable for tests; default streams via urllib to `dest.with_suffix(dest.suffix + ".part")`, then `os.replace`, with 3 retries at 1/2/4 s. CSV columns `id,category,split,defect,image,mask,sha256`, LF, sorted by id; `train.csv` holds splits `train`/`val`, `test.csv` holds `test`.
- Split rule, manifest URL form, path checks and mask binarization (`>0`): exactly as spec T2.

- [ ] **Step 1: Write failing tests** in `tests/test_data.py` using a fake `fetch` that serves a tiny in-memory manifest + PNGs written with cv2: `test_missing_mask` (raises with the sample id in the message), `test_mask_size_mismatch`, `test_cross_split_duplicate` (same bytes under two names in train and test → raises), `test_split_five` (five train ids → the lowest `sha256("42:"+id)` goes to val, four to train), `test_good_mask_is_zero`, `test_train_only_fetch` (no requested URL contains a test image or mask path), `test_rejects_unsafe_paths` (`/abs.png`, `../x.png`), `test_gray_and_rgba_decode` (1-channel and 4-channel PNG → shape (h,w,3) uint8), `test_prepare_resume_after_interrupt` (fetch raises after writing 2 files; no `.part` remains under a final name; second `prepare` succeeds and refetches only the missing files).
- [ ] **Step 2: Run** `t tests/test_data.py` → FAIL (module missing).
- [ ] **Step 3: Implement `data.py`** and the `prepare --root DIR [--train-only]` subcommand (prints the returned dict as JSON).
- [ ] **Step 4: Run** `t tests/test_data.py` → PASS.
- [ ] **Step 5: Real data** — `cpu prepare --root work/data`. Expected counts train/val/test: carpet 224/56/117, grid 212/52/78, leather 196/49/124, tile 184/46/117; 1,455 images, 322 masks; payload bytes printed (record it in the task report; it fills the spec's "unchecked" row). On any count, mask or overlap failure: keep the output, stop, report the ids.
- [ ] **Step 6: Commit (source only) and push.**

### Task 3: Synthetic-defect training (spec T3)

**Files:** Create `inspectline/model.py`, `inspectline/fixture.py`, `tests/test_model.py`. Modify `__main__.py`, `tests/test_env.py`.

**Interfaces:**
- Consumes: `data.load_rows`, `data.read_sample`, `data.CATEGORIES`.
- Produces:
  - `build_model(pretrained: bool) -> nn.Module` — `smp.Unet("resnet34", encoder_weights="imagenet" if pretrained else None, classes=1)`; pretrained load failure raises.
  - `preprocess(rgb: np.ndarray) -> torch.Tensor` (1,3,256,256): INTER_AREA, /255, ImageNet mean/std.
  - `synthesize(rgb256: np.ndarray, donor256: np.ndarray, epoch: int, image_id: str) -> tuple[np.ndarray, np.ndarray]` — spec T3 rectangle rule (w 12–48, h 4–24, PCG64 seed from first 8 bytes big-endian of `sha256("42:<epoch>:<id>")`, patch `round(clip(0.3*dst + 0.7*donor + sign*35))`); donor = next sorted id in same category and split (cyclic).
  - `predict(model, rgb) -> tuple[np.ndarray, np.ndarray]` — (256,256) float32 sigmoid map, (512,) L2-normalized mean of the last encoder feature; one encoder pass (call `model.encoder`, then `model.decoder`, `model.segmentation_head`).
  - `train(data: Path, out: Path, device: str, epochs: int, max_minutes: float, resume: bool, fixture: bool = False) -> dict` — outputs and checkpoint contents exactly as spec T3; status per category in `train.json` is `complete | capped | pending`.
  - `load_checkpoint(path: Path, device: str) -> dict` (`weights_only=True`, `map_location=device`), `atomic_save(obj, path: Path) -> None` (write `.tmp`, fsync, `os.replace`).
  - `fixture.write_train_fixture(root: Path) -> None` — spec T3 fixture (one `carpet` category, 8 train ids 0–7 and 2 val ids 8–9, 8 px checkerboard cells with `96+index` / `128+index`), plus its `train.csv`.
- Hyperparameters (spec T3): AdamW lr 3e-4, wd 0.01, BCEWithLogits, batch 8, 12 epochs, 2 workers, seed 42, FP16 autocast + GradScaler on CUDA only, float32 on CPU; best = earliest epoch with max mean synthetic-positive val Dice at 0.5.

- [ ] **Step 1: Write failing tests**: `test_unet_shape` (in `test_env.py`: `build_model(False)` on zeros (1,3,256,256) → (1,1,256,256)), `test_synthesis_is_reproducible` (same args → identical bytes; mask sum == w*h; pixels outside mask unchanged), `test_resume_manifest_mismatch` (resume with altered manifest digest raises before any optimizer step and leaves `last.pt` bytes unchanged), `test_resume_state` (train 1 epoch fixture, resume to 2 → optimizer step count, best score/state restored, epoch-1 sample order equals that of an uninterrupted 2-epoch run).
- [ ] **Step 2: Run** `t tests/test_model.py tests/test_env.py` → FAIL.
- [ ] **Step 3: Implement** `model.py`, `fixture.py`, subcommand `train --data --out --device --epochs --max-minutes [--resume] [--fixture]` (fixture mode first calls `write_train_fixture(data)`).
- [ ] **Step 4: Run tests** → PASS. Then `cpu train --fixture --data work/fixture --out work/fixture-train --device cpu --epochs 1 --max-minutes 15`. Expected: finite loss in `history.csv`, 2 optimizer steps, `carpet/best.pt` and `carpet/last.pt`, a (256,256) prediction from `best.pt`. Nonfinite loss: keep `last.pt`, stop and diagnose (systematic-debugging) before touching hyperparameters.
- [ ] **Step 5: Commit and push.**

### Task 4: Kaggle notebook and timing loop (spec T4)

**Files:** Create `inspectline/kaggle.py`. Modify `model.py` (add `timing`), `__main__.py`, `tests/test_model.py`.

**Interfaces:**
- Produces: `timing(data: Path, out: Path, device: str) -> dict` (carpet, 10 warmup + 50 measured steps, CUDA sync at sample boundaries incl. data waits; median/p95 s, peak allocated MiB, device, driver, prep wall clock read from `data/prepare.json`); `build_notebook(out: Path) -> None` (nbformat 4.5, unique cell ids, base64 tar of the allowlist `pyproject.toml, uv.lock, .python-version, inspectline/**.py, inspectline/dashboard.html`); `safe_extract(tgz: Path, dest: Path) -> None` (refuses absolute, `..`, symlink and hardlink members); `pack_run(run: Path, out: Path) -> None`.
- Notebook cells in order: parameters (`RUN_MODE = "timing"`, `RESUME_ARCHIVE = ""`, `EPOCHS = 12`, `TRAIN_MINUTES = 140`), unpack to `/kaggle/temp/defect-monitor`, setup (spec Kaggle block, `set -euo pipefail`), then mode cells exactly as spec T4 (train-only prepare → timing, or full: prepare → optional `safe_extract` of `RESUME_ARCHIVE` into `/kaggle/temp/run` → train → `pack_run` → full prepare + `assess` within 45 min → repack). Every subprocess via a helper `run(args)` that raises on nonzero return.

- [ ] **Step 1: Write failing tests**: `test_notebook_archive_allowlist` (JSON loads; cell ids unique; embedded tar names ⊆ allowlist; no `work/`, `.env`, `kaggle.json`), `test_timeout_checkpoints_epoch` (deadline expires after epoch 1 → `train.json` status `capped`, `last.pt` epoch == 1 and loads), `test_notebook_cells_check_returncode` (every code cell that launches a process goes through `run(`; `run` raises `CalledProcessError` on `false`), `test_safe_extract_rejects_traversal` (members `/etc/x`, `../x`, symlink → raises, nothing written).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** `t tests/test_model.py` → PASS; `cpu notebook --out work/defect-monitor.ipynb` writes the notebook with `RUN_MODE = "timing"`.
- [ ] **Step 5: Commit and push.**

### Task 5: Kaggle timing run (spec T5, part 1; agent drives Chrome per decisions)

No code. Use the Pi's Chromium (the browser with `isLocal: true`), a new tab, the candidate's signed-in account.

- [ ] **Step 1:** Settings → Quotas: record GPU hours used/remaining. Proceed only if ≥ 4 h remain.
- [ ] **Step 2:** kaggle.com/code → New Notebook → File → Import Notebook → upload `work/defect-monitor.ipynb`. Name `defect-monitor`, keep **private**. Settings: Accelerator **GPU T4 x1**, Internet **on**. If Kaggle asks to accept terms or verify anything: stop, ask him.
- [ ] **Step 3:** Save Version → Save & Run All (Commit). Note version number. Check the log every ~10 min; stop it if it passes 30 min.
- [ ] **Step 4:** Download `timing.json` into `results/timing/`, write `results/timing/RUN.md` (version URL, commit hash, device, driver, prep minutes, median/p95 step, peak MiB, GPU minutes used).
- [ ] **Step 5: Budget gate (spec "Training budget").** Compute `pilot_minutes + prep_minutes + 1.25*2448*p95/60 + 45`. Within 240 min and remaining quota → keep `EPOCHS = 12`, set `TRAIN_MINUTES = min(140, 210 - prep - 45)`. Otherwise redo with 1,224 steps and `EPOCHS = 6`; still over → stop and ask. Write the numbers into RUN.md.
- [ ] **Step 6: Commit and push** `results/timing/`.

### Task 6: Drift monitor (spec T7, functions)

**Files:** Create `inspectline/drift.py`, `tests/test_drift.py`.

**Interfaces:**
- Produces: `CONDITIONS = ("clean","bright","blur","noise","contrast")`, `perturb(rgb, condition, image_id) -> np.ndarray`, `luminance_stats(rgb) -> np.ndarray` (3,), `fit_reference(train: list[dict], val: list[dict]) -> dict` (rows carry `stats` and `embedding`; returns a JSON-able dict with stats mean/std (floor 0.005), embedding mean, two scales (median over 500 val windows, seed 43, floor 1e-6), threshold = p95 `method="higher"`), `score_window(reference: dict, rows: list[dict]) -> dict` (`count, stats_distance, embedding_distance, score, threshold, alert`; <20 rows → nulls, `alert: False`).
- All transforms and window rules: spec T7 verbatim.

- [ ] **Step 1: Write failing tests**: `test_shift_bytes` (bright [250,20]→[255,60]; contrast [0,128]→[51,128]; noise repeat-equal for same id), `test_threshold_strict_and_warmup` (score == threshold → `alert False`; 19 rows → `score is None`), `test_known_mean_shift` (20 fixture rows +40 luminance exceed calibrated threshold).
- [ ] **Step 2–4:** run `t tests/test_drift.py` → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit and push.**

### Task 7: Assessment and reports (spec T6, T7 reports)

**Files:** Create `inspectline/evaluate.py`, `tests/test_evaluate.py`. Modify `tests/test_drift.py`, `__main__.py`.

**Interfaces:**
- Consumes: `model.predict`, `model.load_checkpoint`, `data.read_sample`, everything in Task 6.
- Produces: `image_score(prob: np.ndarray) -> float` (mean of top 656), `fit_image_threshold(val_scores) -> float` (`np.percentile(..., 95, method="higher")`, positive iff `>`), `tune_pixel_cutoff(probs, masks) -> float` (0.1…0.9, ties → higher), `native_counts(prob256, mask_native, cutoff) -> tuple[int,int,int]` (bilinear resize to native, then `>=`), `dice_iou(tp, fp, fn) -> tuple[float,float]` (both-empty → 1,1), `baseline_vectors(rgbs) -> np.ndarray` (16×16 INTER_AREA, flattened [0,1]), `nearest_normal(train_vecs, q) -> float` (min mean abs distance), `auroc(y, s) -> float` (sklearn), `assess(data: Path, run: Path, device: str) -> dict` (all five conditions), `clean_report(scores_jsonl: Path, out_dir: Path) -> None` (`clean.csv`, `defect_types.csv`, `worst.csv`; bootstrap 2,000, seed 44 per category, stratified, percentile 2.5/97.5), `shift_report(scores_jsonl, bundle, out_dir) -> None` (`shifts.csv`, `shift.png`: paired deltas with bootstrap CIs, 100 windows/category/condition from test-good ids, seed 45, same ids across conditions; four-panel plot per spec "Evaluation protocol").
- JSONL row fields and bundle content exactly as spec T6; thresholds frozen in `bundle.json` before any test row is scored.

- [ ] **Step 1: Write failing tests**: `test_perfect_and_missed` (Dice/IoU 1/1 and 0/0), `test_single_native_positive` (1-pixel mask at native 1024², all-zero prob → fn == 1), `test_tied_auc` (all scores equal → 0.5), `test_nearest_normal` (train zeros and ones, query 0.25 → 0.25), `test_thresholds_val_only` (flipping test labels leaves `bundle.json` thresholds byte-identical), `test_assess_fixture_rows` (one-category fixture run → rows for all 5 conditions, required keys, no NaN), `test_paired_windows` in `test_drift.py` (same id set for all five conditions per draw).
- [ ] **Step 2–4:** run → FAIL, implement + subcommands `assess --data --run --device` and `drift-report --scores --bundle --out`, run `t` (whole suite) → PASS.
- [ ] **Step 5:** Regenerate `work/defect-monitor.ipynb`; confirm the embedded tar contains `evaluate.py` and `drift.py` and the full-mode cells call `assess`.
- [ ] **Step 6: Commit and push.**

### Task 8: Kaggle full run and reports (spec T5 part 2, T6/T7 report steps)

- [ ] **Step 1:** Quota check again; remaining must cover the Task 5 estimate.
- [ ] **Step 2:** Import the regenerated notebook into the same private notebook (new version), set `RUN_MODE = "full"` and the `EPOCHS`/`TRAIN_MINUTES` from Task 5. Save & Run All. Log check every 20–30 min; stop if it exceeds 3.5 h.
- [ ] **Step 3:** If capped: show `train.json` to him and ask before attaching the output and resuming (counts against the 4 h; overrun → ask).
- [ ] **Step 4:** Download `defect-run.tgz` to `work/`; `tar -tzf` and inspect; `safe_extract` into `work/run`. Verify 2,180 test rows + 203 val rows in `scores.jsonl`, four bundle entries, four `best.pt`, four complete histories.
- [ ] **Step 5:** `cpu drift-report --scores work/run/scores.jsonl --bundle work/run/bundle.json --out work/run/reports`; read all 20 shift rows and look at the plot. Copy `clean.csv, defect_types.csv, shifts.csv, shift.png` to `results/full/`, write `results/full/RUN.md` (version URL, commit hash, config, GPU minutes, epochs).
- [ ] **Step 6: Commit and push** `results/full/`.

### Task 9: Service, dashboard, Docker and CI (spec T8)

**Stop first:** confirm `docker info` works (he joins the `docker` group and restarts the session). Service code and tests can be written before that.

**Files:** Create `inspectline/service.py`, `inspectline/dashboard.html`, `tests/test_service.py`, `Dockerfile`, `.dockerignore`, `.github/workflows/ci.yml`. Modify `fixture.py`, `__main__.py`.

**Interfaces:**
- Consumes: `model.predict`, `model.load_checkpoint`, `drift.luminance_stats`, `drift.score_window`, bundle from Task 6/7.
- Produces: `create_app(run_dir: Path, db_path: Path, fixture: bool = False, loader=None) -> FastAPI` (`loader(category) -> (predict_fn, model_id)` injectable for tests); endpoints and status codes exactly as spec T8; `fixture.service_fixture() -> tuple[dict, list[bytes], list[bytes]]` (reference bundle, 20 clean PNGs, 20 bright PNGs); `replay(base_url: str, interval: float, expect_fixture: bool) -> dict` (UUID5 ids per position, health retry 30 s, asserts 20 no-alert then alert on the shifted block, prints both final scores). CLI: `serve` (reads `DEFECT_RUN_DIR`, `DEFECT_DB_PATH`, `DEFECT_FIXTURE`), `replay --base-url --interval [--expect-fixture]`.
- SQLite table `predictions(seq INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT UNIQUE, category, model_id, image_sha256, response_json, stats_json, embedding_json, created_utc)`; WAL, busy timeout 5 s, one connection per operation, dedupe + insert in one transaction.

- [ ] **Step 1: Write failing tests**: `test_prediction_retry_and_restart` (same id+image twice → one row and same JSON; new app on same DB → same), `test_mixed_category_or_version_window`, `test_warmup_and_alert` (19 → null score; 20 clean → no alert; 20 bright → alert), `test_bad_input_leaves_no_rows` (non-image, empty body, truncated PNG, >10 MiB → 413, bad/missing `X-Request-ID` → 422, unknown category → 404; row count stays 0), `test_predict_gray_png` (1-channel PNG → 200), `test_real_checkpoint_load` (fixture-trained `best.pt` in a one-category bundle; hash mismatch → app refuses readiness).
- [ ] **Step 2–4:** run → FAIL, implement service + dashboard (polls `/drift/{category}` every second; shows count, both scaled distances, score, threshold, alert, a visible FIXTURE label), run → PASS.
- [ ] **Step 5:** `Dockerfile` (base `python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d`, uv 0.13.15, `uv sync --locked --extra cpu`, `WORKDIR /app`, CMD `/app/.venv/bin/python -m inspectline serve`); `.dockerignore` excludes `.git`, `work/`, `.venv/`, `.uv-bootstrap/`, caches. Run the spec T8 container block; expected: replay passes, two final scores printed. Container stopped.
- [ ] **Step 6:** CI: ubuntu-24.04, `permissions: contents: read`, checkout `34e114876b0b11c390a56381ad16ebd13914f8d5`, setup-python `a26af69be951a213d495a4c3e4e4022e16d87065`, bootstrap uv, `pytest -q`, docker build + fixture replay. On push and pull_request.
- [ ] **Step 7: Commit and push**; `gh run list --limit 1` → success.

### Task 10: Azure ML job, local validation (spec T9)

**Files:** Create `azure-job.yml`, `.amlignore`, `inspectline/azure.py`, `tests/test_azure.py`. Modify `__main__.py`.

**Interfaces:** `SCHEMA_SHA256 = "3e6ef009c98ea4a1db5f15fa2cd711e5a3611d7a4bc978ae9113a2c4e91cea88"`; `check_job(job: Path, schema: Path) -> dict` (hash check, Draft 7 validation); `local_command(job: dict, data: str, out: str) -> list[str]` (substitutes `${{inputs.data}}`/`${{outputs.run}}`, adds `--fixture`, sets `--epochs 1 --max-minutes 15`, nothing else). YAML content: spec T9 verbatim.

- [ ] **Step 1: Write failing tests**: `test_schema_hash` (one changed byte → raises), `test_azure_bindings` (diff vs. original argv is exactly the two bindings, `--fixture`, epochs and cap), `test_missing_output` (job without `outputs.run` → raises before any command is built).
- [ ] **Step 2–4:** run → FAIL, implement, fetch the schema from the URL in the Microsoft reference to `work/commandJob.schema.json` (hash differs → stop and compare), run `cpu azure-check --job azure-job.yml --schema work/commandJob.schema.json` → valid + printed command.
- [ ] **Step 5:** spec T9 `docker run --network none …` block → `work/azure-out/carpet/best.pt` exists, finite loss.
- [ ] **Step 6: Commit and push.**

### Task 11: README, overlays, verification (spec T10)

**Files:** Create `README.md`, `docs/clean.csv`, `docs/defect_types.csv`, `docs/shifts.csv`, `docs/shift.png` (copied from `results/full/`). Modify `__main__.py` (add `overlays --data --run --out`, writes worst-2 overlays per category to `work/overlays`, never committed).

- [ ] **Step 1:** `cpu overlays --data work/data --run work/run --out work/overlays`; look at all 8 overlays; note failure patterns with type and count.
- [ ] **Step 2:** README sections: Problem, Data and training, Clean results, Shift replay and failure analysis, Reproduce, Limits; approved wording from `docs/decisions.md`; MVTec attribution + licence link; Kaggle device and timing from `results/*/RUN.md`; where each check ran (Pi aarch64 vs CI x86_64); Azure "validated locally only".
- [ ] **Step 3:** `t` (full) and the T8 container check → PASS. Script-compare every number in README against the CSVs.
- [ ] **Step 4: Commit and push.**

### Task 12: Demo GIF (spec T11; agent records per decisions)

- [ ] **Step 1:** Fresh fixture container (T8 block without `--rm -d` replay). Open `http://127.0.0.1:8000/` in a new tab of the Pi's Chromium, start `gif_creator`; at ~5 s run `cpu replay --base-url http://127.0.0.1:8000 --interval 1 --expect-fixture`; hold the alert view to ~60 s.
- [ ] **Step 2:** Export `docs/demo.gif` (<10 MB). Check duration 60 ± 2 s and that clean and bright states differ visibly. Send it to him (SendUserFile) and **wait for approval**.
- [ ] **Step 3:** Link in README, commit and push.

### Task 13: Finish (/build step 6)

- [ ] CI green (`gh run list`), everything pushed, `git tag v1.0 && git push origin v1.0`.
- [ ] Walk the definition of done in `docs/decisions.md` item by item with the evidence (command + output).
- [ ] Draft the `### Production Defect Monitor (12/2026)` entry for `profile/me.md` from `results/` numbers only, add tools that were actually used and are new to `## Tools` (for example uv, Azure ML command-job YAML); show him; save only after approval.
- [ ] Final message: repo URL, headline U-Net vs baseline AUROC, GPU hours used, what was cut, what is open.
