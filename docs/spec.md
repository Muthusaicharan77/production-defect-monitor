# Build spec: Production Defect Monitor with Drift and Failure Analysis

For Simi Reality Motion Systems, Machine Learning Engineer (Production AI), posting #1. Written 2026-12-14.

> **For the coding session:** save this spec as `docs/spec.md` in the new repo. Use superpowers:writing-plans to make the implementation plan, then superpowers:executing-plans or superpowers:subagent-driven-development to build it task by task. At each task marked "who: him", ask and wait.

## Goal and definition of done

Build `production-defect-monitor`, a noncommercial industrial inspection demonstrator. Given a product category and an image, it scores defects, returns a segmentation mask and records the prediction. It tracks input drift by category and model version. Evaluate inspection performance separately so a shift alert never stands in for measured accuracy.

Done when `uv run --locked --extra cpu pytest -q` and the Docker integration check in T8 pass, the README contains the four-category comparison and paired shift results from T6–T7, and the dashboard replays a visible lighting alert in the 60-second GIF. T8 adds GitHub Actions CI and T9 validates the Azure ML job locally. Report the measured results even when the baseline wins or a shift slips past the monitor.

## What changed from the plan

- Train ResNet34 U-Nets on synthetic masks built from official normal training images. Reserve all official test images and real defect masks for final evaluation. The publisher's train split has zero annotated defects. Fix the categories to carpet, grid, leather and tile before scoring because all four are textures and suit local patch synthesis. [MVTec AD publisher](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [DRAEM paper](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_Detection_ICCV_2021_paper.html)
- Read the pinned mirror's FiftyOne export as JSON and PNGs. Its listing and manifest are sufficient for targeted retrieval without installing FiftyOne, MongoDB or a viewer. The auxiliary `fiftyone.yml` gives a conflicting license identifier. The mirror card, bundled license and publisher specify CC BY-NC-SA 4.0, which governs this build. [Pinned mirror files](https://huggingface.co/datasets/Voxel51/mvtec-ad/tree/30a183a3b96e3aef953f230784b123b719b09d97), [MVTec AD publisher](https://www.mvtec.com/research-teaching/datasets/mvtec-ad)
- Compare image AUROC with a locally measured nearest-neighbor baseline. Pixel metrics apply to U-Net. The benchmark paper evaluates different methods under a different protocol. Drift uses two inspectable distances and a normal-window threshold, with named outputs that explain an alert. [MVTec AD benchmark paper](https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html)
- Keep the Azure ML artifact to a CPU command-job schema check and a Docker training smoke test. Use one script for Kaggle and the Azure definition. Serve on laptop CPU. Leave the optional Pi/ONNX benchmark outside this build. [Azure ML command job reference](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command)

## Checked facts

Each table row is one fact or one related set of facts. Training and evaluation values set below are experimental design choices.

| Fact | Value | Source (link) | Checked on |
|---|---|---|---|
| Dataset and rights | MVTec AD, 15 categories, 5,354 images. CC BY-NC-SA 4.0. Mirror is public and ungated. | [Publisher](https://www.mvtec.com/research-teaching/datasets/mvtec-ad), [mirror API](https://huggingface.co/api/datasets/Voxel51/mvtec-ad/revision/30a183a3b96e3aef953f230784b123b719b09d97), [license](https://creativecommons.org/licenses/by-nc-sa/4.0/) | 2026-12-14 |
| Manifest and assets | `samples.json` has `samples[]` with `filepath`, `category.label`, `defect.label`, `split` and positive-only `defect_mask.mask_path`. Counts are 3,629 train good, 467 test good, 1,258 test defective with masks. | [Pinned manifest](https://huggingface.co/datasets/Voxel51/mvtec-ad/raw/30a183a3b96e3aef953f230784b123b719b09d97/samples.json) | 2026-12-14 |
| Selected data | Official train good / test good / test defective: carpet 280/28/89, grid 264/21/57, leather 245/32/92, tile 230/33/84. Five defect types each. All 1,455 image paths and 322 mask paths appear in the pinned Hub listing. | [Pinned manifest](https://huggingface.co/datasets/Voxel51/mvtec-ad/raw/30a183a3b96e3aef953f230784b123b719b09d97/samples.json), [pinned listing API](https://huggingface.co/api/datasets/Voxel51/mvtec-ad/revision/30a183a3b96e3aef953f230784b123b719b09d97) | 2026-12-14 |
| Host Python and resolver | CPython 3.11.14, uv 0.13.15. uv supports mutually exclusive accelerator extras with explicit indexes and a locked sync. | [CPython release](https://www.python.org/downloads/release/python-31114/), [uv release](https://pypi.org/project/uv/0.13.15/), [tagged uv PyTorch guide](https://github.com/astral-sh/uv/blob/0.13.15/docs/guides/integration/pytorch.md) | 2026-12-14 |
| Torch pair | torch 2.8.0 and torchvision 0.23.0, CPU and CUDA 12.6 builds. Python 3.11 supported. Published PyPI versions observed during research were 2.15.0 and 0.29.2. Use the documented 2.8.0 pair for this build. | [PyTorch install matrix](https://pytorch.org/get-started/previous-versions/#v280), [torch metadata](https://pypi.org/pypi/torch/json), [torchvision metadata](https://pypi.org/pypi/torchvision/json) | 2026-12-14 |
| Segmentation model | segmentation-models-pytorch 0.5.0 requires Python >=3.9. Its U-Net has default ResNet34, depth 5, decoder channels 256/128/64/32/16, one output class and no activation. ImageNet weights are pinned in the encoder source. Published SMP version observed was 0.6.0. | [Release](https://pypi.org/project/segmentation-models-pytorch/0.5.0/), [U-Net v0.5.0](https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.5.0/segmentation_models_pytorch/decoders/unet/model.py), [encoder revision](https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.5.0/segmentation_models_pytorch/encoders/resnet.py), [normalization](https://huggingface.co/smp-hub/resnet34.imagenet/blob/7a57b34f723329ff020b3f8bc41771163c519d0c/config.json) | 2026-12-14 |
| Torch training and loading | `torch.autocast`, `torch.amp.GradScaler`, BCE with logits and `torch.load(..., weights_only=True)` are in 2.8. Published U-Net API defines architecture, while epochs and batch size are set by this project. | [2.8 AMP](https://docs.pytorch.org/docs/2.8/amp.html), [2.8 load](https://docs.pytorch.org/docs/2.8/generated/torch.load.html) | 2026-12-14 |
| Image and metrics libraries | OpenCV headless 4.12.0.88 needs NumPy >=2,<2.3 on 3.11. Pin NumPy 2.2.6, scikit-learn 1.7.2, Pillow 11.3.0 and matplotlib 3.10.6. All admit Python 3.11. | [OpenCV](https://pypi.org/project/opencv-python-headless/4.12.0.88/), [NumPy](https://pypi.org/project/numpy/2.2.6/), [scikit-learn](https://pypi.org/project/scikit-learn/1.7.2/), [Pillow](https://pypi.org/project/Pillow/11.3.0/), [matplotlib](https://pypi.org/project/matplotlib/3.10.6/) | 2026-12-14 |
| Service and test libraries | FastAPI 0.116.1, Uvicorn 0.35.0, pytest 8.4.2, httpx 0.28.1, PyYAML 6.0.2 and jsonschema 4.25.1 admit Python 3.11. FastAPI TestClient uses httpx. SQLite is in Python's standard library. | [FastAPI](https://pypi.org/project/fastapi/0.116.1/), [Uvicorn](https://pypi.org/project/uvicorn/0.35.0/), [pytest](https://pypi.org/project/pytest/8.4.2/), [httpx](https://pypi.org/project/httpx/0.28.1/), [PyYAML](https://pypi.org/project/PyYAML/6.0.2/), [jsonschema](https://pypi.org/project/jsonschema/4.25.1/), [SQLite](https://docs.python.org/3.11/library/sqlite3.html) | 2026-12-14 |
| Docker and CI releases | Python 3.11.14 slim bookworm index digest `sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d`. checkout v4.3.1 commit `34e114876b0b11c390a56381ad16ebd13914f8d5`, setup-python v5.6.0 commit `a26af69be951a213d495a4c3e4e4022e16d87065`. | [Docker Hub tag](https://hub.docker.com/v2/repositories/library/python/tags/3.11.14-slim-bookworm), [checkout](https://github.com/actions/checkout/tree/v4.3.1), [setup-python](https://github.com/actions/setup-python/tree/v5.6.0) | 2026-12-14 |
| Kaggle limits and handoff | GPU notebooks have a 12-hour execution limit and interactive sessions idle out after 60 minutes. Save & Run All creates a separate session. Saved Notebook output under `/kaggle/working` supports up to 20 GB and can be added as input to another Notebook. | [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks), [Kaggle GPU tips](https://www.kaggle.com/page/GPU-tips-and-tricks) | 2026-12-14 |
| GPU compatibility | CUDA 12.x minor compatibility requires Linux driver >=525.60.13, subject to NVIDIA's compatibility restrictions. Test the actual device even with a newer driver. | [NVIDIA CUDA 12.6 release notes](https://docs.nvidia.com/cuda/archive/12.6.2/cuda-toolkit-release-notes/index.html) | 2026-12-14 |
| Azure command schema | Draft 7, with command, environment, code, compute, URI-folder input and named output. Command expressions bind them. The proposed job fields passed Draft 7 validation in memory. Retrieved schema SHA-256 `3e6ef009c98ea4a1db5f15fa2cd711e5a3611d7a4bc978ae9113a2c4e91cea88`. | [Microsoft reference and schema link](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command), [expression syntax](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-core-syntax) | 2026-12-14 |
| Selected payload size and mask decode | **unchecked.** Hub file listing confirms membership, and whole repo storage metadata is 15,465,644,572 bytes. T2 measures the selected bytes and validates every image and mask against its pair. | [Hub metadata](https://huggingface.co/api/datasets/Voxel51/mvtec-ad/revision/30a183a3b96e3aef953f230784b123b719b09d97) | — |
| Resolved Linux environment | **unchecked.** T1 resolves the lock and checks CPU imports and operators. T5 checks the CUDA lock and image/model prefetch in the private Notebook. T8 checks container startup. | [uv integration](https://github.com/astral-sh/uv/blob/0.13.15/docs/guides/integration/pytorch.md) | — |
| Kaggle account and T4 timing | **unchecked.** T5 verifies remaining weekly quota, T4 availability, driver, access and output persistence. Step time estimate 0.3–1.2 s, measured by T5. | [Kaggle GPU tips](https://www.kaggle.com/page/GPU-tips-and-tricks) | — |
| Azure hosted execution | **unchecked.** T9 verifies the YAML against Microsoft's schema and runs the command locally on fixture data. Cloud execution is out of scope. | [Microsoft command job reference](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command) | — |

## Where things run

Use Linux x86_64 on laptop or WSL for development, data verification, analysis, CPU serving and demo. Train and generate the blind test predictions on one Kaggle T4. No Pi run is required. T4's Notebook generator embeds the tracked source and lock in an importable notebook. The candidate imports it privately, enables Internet for the public inputs and returns the saved output archive to `work/`. Keep the Kaggle notebook and attached output private. For a capped run, attach the previous private Notebook output through Add Input, set the notebook's `RESUME_ARCHIVE` to that archive path and start the next saved run. Training restores from the last completed epoch for each category. Keep downloaded data in `/kaggle/temp` and package only results and checkpoints under `/kaggle/working`.

New to him: Azure ML command-job inputs and outputs. Read [Microsoft's command job examples](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command#examples). For drift threshold calibration, T6 defines the calculation directly. Read the [MMD paper introduction](https://www.jmlr.org/papers/v13/gretton12a.html) for the distinction between comparing distributions and measuring classification errors. This build uses centroid distances.

## Steps only he can do

1. T5. Sign in to Kaggle, confirm private visibility, turn on Internet and T4, inspect quota, import the notebook, and start and stop runs. Download the private outputs. If a saved run has incomplete checkpoints, attach its output to the continuation and start it. The commands require no API token. Keep any token he uses for account management in Kaggle Secrets or the local environment.
2. T11. Run the loopback dashboard demo, record and approve the GIF. Source-only CI can run locally before any GitHub activity. If he chooses to publish later, he handles sign-in and publishing after reviewing the data and artifacts for sharing. No Azure, Hugging Face or W&B account is needed for this build.

## Environment

From the repository root, use a bootstrap interpreter with pip and an amd64 Linux environment.

```bash
python3 -m venv .uv-bootstrap
.uv-bootstrap/bin/python -m pip install uv==0.13.15
export PATH="$PWD/.uv-bootstrap/bin:$PATH"
uv python install 3.11.14
uv sync --locked --extra cpu
uv run --locked --extra cpu python -m inspectline smoke --device cpu
```

On Kaggle, after the generated notebook has unpacked its tracked code into `/kaggle/temp/defect-monitor`, run from that directory. Run setup in one shell with error checking. Later cells call `.uv-bootstrap/bin/uv` explicitly in each subprocess and fail on nonzero exits.

```bash
python3 -m venv .uv-bootstrap
.uv-bootstrap/bin/python -m pip install uv==0.13.15
export PATH="$PWD/.uv-bootstrap/bin:$PATH"
uv python install 3.11.14
uv sync --locked --extra cu126
nvidia-smi
uv run --locked --extra cu126 python -m inspectline smoke --device cuda
```

T1 pins CPython in `.python-version` and `requires-python = "==3.11.14"`. Put torch, torchvision and SMP in both accelerator extras with the pins above, declare the extras conflicting, and use explicit PyTorch CPU/cu126 indexes only for torch and torchvision. Put the image, service and testing pins in common dependencies. Leave the project unpackaged with `[tool.uv] package = false` so module execution from the root uses the source tree. Commit `uv.lock` with the exact resolved transitive versions and hashes. Use `uv lock` only when generating or deliberately updating that lock.

## Global constraints

- Linux x86_64, headless, Python 3.11.14, the dependency versions above and `uv.lock` on all hosts. Use matplotlib's Agg backend.
- Free compute only. One T4 process on `cuda:0`. Target 4 GPU hours total and reserve checkpoint time before the 12-hour Kaggle limit.
- Portfolio use is noncommercial. Attribute MVTec and link the data license. Keep dataset pixels, masks, data-derived montage, all checkpoints, SQLite and private notebook outputs outside Git and public demo. Commit aggregate metrics and independently generated fixture visuals.
- Use only local Git commits during the build. Keep credentials outside Git. Label the data perturbations as simulations, synthetic training labels as synthetic and Azure status as locally validated.

## Failure modes to test

1. A defective image lacks its mask, or its mask has different dimensions. T2 fails early with the sample ID. Good images get zero masks in memory.
2. An original image appears in both source splits with a different filename. T2 compares selected source-image SHA-256 values across effective splits and stops on overlap.
3. Nearest-neighbor resizing removes a real defect. T2 retains the native mask for evaluation and T6 checks a one-pixel native positive. Resize probabilities back before thresholding.
4. A resumed checkpoint belongs to a different configuration or manifest. T3 refuses the resume before an optimizer update and preserves the previous file.
5. The client retries a prediction, then the service restarts. T8 returns the stored result for the same ID and image, leaves one row, and keeps category/model window counts consistent after restart.

## Repo layout

```text
.python-version                 CPython patch pin
pyproject.toml                  Exact direct dependencies and CPU/CUDA indexes
uv.lock                         Full dependency resolution
.gitignore                      Exclude work/, both virtual environments and Python caches
.dockerignore                   Exclude Git metadata, work/, both virtual environments and caches
.amlignore                      Exclude the same paths from a future Azure job snapshot
Dockerfile                      CPU image, shared by local service and Azure job
.github/workflows/ci.yml        CPU tests and container fixture check
docs/spec.md                    This spec
README.md                       Reproduction, measured results, limitations, demo
docs/clean.csv                  Aggregate clean benchmark
docs/defect_types.csv           Aggregate error breakdown
docs/shifts.csv                 Aggregate paired shift and alert results
docs/shift.png                  Paired shift metrics and alerts plot
docs/demo.gif                   Candidate's fixture replay
azure-job.yml                   CPU command job
inspectline/__init__.py         Package marker
inspectline/__main__.py         argparse command dispatch
inspectline/data.py             Pinned loader, manifests and image decoding
inspectline/model.py            U-Net, synthesis, training, timing and scores
inspectline/kaggle.py           Notebook generation and checkpoint archive
inspectline/evaluate.py         Thresholds, baseline, metrics and reports
inspectline/drift.py            Perturbations, reference fitting and window scoring
inspectline/service.py          FastAPI endpoints and SQLite transactions
inspectline/dashboard.html      Local dashboard and replay status
inspectline/fixture.py          Independently generated images and service fixture
inspectline/azure.py            Schema verification and local job smoke check
tests/test_env.py               CPU/CUDA contract and model output shape
tests/test_data.py              Manifest, integrity and decoding
tests/test_model.py             Synthesis and safe checkpoint resume
tests/test_evaluate.py          Baseline and localization metric checks
tests/test_drift.py             Perturbation and calibration checks
tests/test_service.py           HTTP and persistence contract
tests/test_azure.py             Schema hash and local binding substitution
```

## Tasks

All commands start at the repo root. Below, `cpu` in a command means the exact shell function `cpu() { uv run --locked --extra cpu python -m inspectline "$@"; }`. Unqualified tests use `uv run --locked --extra cpu pytest -q <path>`. Each code task below runs its named tests before implementation (expect failure), reruns after implementation (expect success) and commits locally after its checks.

### T1 Pin and smoke-test the environment (who: agent, estimate: 1.5 h, runs on: laptop)

Goal. A clean checkout can load the CPU stack from the lock.

Files. Create `.python-version`, `pyproject.toml`, `uv.lock`, `.gitignore`, `inspectline/{__init__,__main__}.py`, `tests/test_env.py`.

Interfaces. `smoke(device: str) -> dict` prints Python, torch, torchvision, OpenCV, SQLite and device versions. Contract for T3's model `build_model(pretrained: bool) -> torch.nn.Module` is one float logit channel.

Tests. `test_versions_and_ops` checks CPython 3.11.14, CPU wheel suffix, torchvision NMS on one box, OpenCV PNG round trip and in-memory SQLite. Add `test_unet_shape` in T3 for shape `(1,1,256,256)` on input `(1,3,256,256)`.

- [ ] Write and run the failing environment test.
- [ ] Create the lock and implement CPU/CUDA smoke. For CUDA, require an actual convolution and backward pass and print both results.
- [ ] Run CPU setup above and `uv run --locked --extra cpu pytest -q tests/test_env.py`.
- [ ] Commit.

Check. Version JSON and green CPU test from the locked environment. If the resolver fails, inspect the conflicting requirements and stop before replacing any direct pin.

### T2 Build the dataset manifest (who: agent, estimate: 3 h, runs on: laptop)

Goal. Establish a reproducible split with complete native masks before fitting models.

Files. Create `inspectline/data.py` and `tests/test_data.py`. Modify CLI.

Interfaces. `prepare(root: Path, train_only: bool = False) -> dict` reads the pinned Hub JSON with stdlib urllib, preserving relative paths under `root/assets/`. Stream each referenced object through a temporary file before renaming. Use canonical `https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/<revision>/<path>` URLs. Reject absolute or parent-relative paths. Write `train.csv` (effective train and val) and, for full verification only, `test.csv`. Columns in order are `id,category,split,defect,image,mask,sha256`. ID is the original filepath, paths are relative to `root`, and empty mask means a normal image. Mask decode is single-channel and binarized with `>0`. Decode RGB consistently with OpenCV BGR-to-RGB. Preserve native shape in `read_sample(root: Path, row: dict) -> tuple[np.ndarray,np.ndarray]`. Split each official train category by sorting on SHA-256 hex of UTF-8 `"42:" + filepath`, with ID as tie-breaker. First `floor(n/5)` go to val. Test CSV retains the official split. Sort output rows by ID, use LF line endings and no comment header. Training reads only `train.csv`.

Tests. `test_missing_mask`, `test_mask_size_mismatch`, `test_cross_split_duplicate`, `test_split_five` (first ranked ID goes to val, four to train), `test_good_mask_is_zero`. For train-only, `test_train_only_fetch` asserts no test image or mask requests.

- [ ] Write and run the failing data tests.
- [ ] Implement the resolver, validations and deterministic manifests.
- [ ] Run data tests and `cpu prepare --root work/data`.
- [ ] Commit source only.

Check. Effective train/val/test are carpet 224/56/117, grid 212/52/78, leather 196/49/124, tile 184/46/117. Print 1,455 valid images, 322 masks and the observed payload bytes. On transient HTTP errors retry three times with waits of 1, 2 and 4 seconds. On persistent count, mask or overlap failure keep the evidence and stop before altering the split.

### T3 Train on synthetic defects (who: agent, estimate: 4 h, runs on: laptop)

Goal. Run the same training entry point on a local fixture and on Kaggle.

Files. Create `inspectline/model.py`, `inspectline/fixture.py`, `tests/test_model.py`. Modify CLI and environment tests.

Interfaces. `build_model(pretrained: bool) -> torch.nn.Module` uses SMP U-Net with the checked settings. `predict(model: torch.nn.Module, rgb: np.ndarray) -> tuple[np.ndarray,np.ndarray]` returns a 256×256 sigmoid probability map and the 512-D global average of the last encoder tensor, L2 normalized (zero vector stays zero). Run the encoder once per prediction. `train(data: Path, out: Path, device: str, epochs: int, max_minutes: float, resume: bool, fixture: bool = False) -> dict` writes `<category>/best.pt`, `<category>/last.pt`, `timing.json`, `history.csv` (category,epoch,train_loss,val_dice,seconds) and `train.json` (manifest SHA-256, resolved config and status per category). Save CPU-portable model state dict in best.pt. Store epoch, optimizer, scaler, best score and state, model, config and manifest digest in last.pt. Write checkpoints atomically, recording enough history in last.pt to recover after interruption. Check the deadline at epoch boundaries and between categories. On own-run checkpoint loads use `weights_only=True` and explicit device mapping. Derive shuffling/synthesis seeds from epoch and ID so epoch-boundary resume preserves the sample sequence. Real training initializes from the pinned SMP ImageNet revision and fails if it cannot load it. Fixture mode uses independently generated RGB checkerboards with eight pixels per cell and alternating intensities of `96 + index` and `128 + index`. Create eight train images indexed 0–7 and two val images indexed 8–9 in one carpet category. Use randomly initialized weights.

Preprocess to 256×256 with INTER_AREA, RGB float32 in [0,1] and ImageNet mean/std. Generate one clean and one altered example per effective train image per epoch. Choose a destination rectangle with integer width 12–48 and height 4–24 from a SHA-256-derived NumPy PCG64 seed using form `42:<epoch>:<id>`. Use a uniform rectangle fully in bounds, and a same-size donor patch from another same-category image in the same split (cyclic next sorted ID). Set patch to round/clip of `0.3 * dst + 0.7 * donor + sign * 35` per channel, sign sampled with equal probability. Mask the rectangle. Use the same procedure with epoch zero on the fixed val set. Train all weights with AdamW (lr 0.0003, weight decay 0.01), BCEWithLogitsLoss, batch 8, 12 epochs, two data workers, seeds 42 and CUDA FP16 AMP with GradScaler. Select earliest epoch at max mean synthetic-positive Dice at probability 0.5. Use CPU float32 in fixture mode.

Tests. `test_synthesis_is_reproducible` checks equal bytes for same seed, exactly rectangle area positives and no edited pixels outside. `test_resume_manifest_mismatch` rejects a changed digest. `test_resume_state` verifies optimizer step, restored best state/score and next epoch sample order. `test_unet_shape` checks the T1 contract.

- [ ] Write and run failing model and shape tests.
- [ ] Implement synthesis, training and the fixture mode.
- [ ] Run the tests and `cpu train --fixture --data work/fixture --out work/fixture-train --device cpu --epochs 1 --max-minutes 15`.
- [ ] Commit.

Check. Finite loss, two optimizer steps in fixture mode, best and last checkpoints, and a correctly shaped CPU prediction from best.pt. On nonfinite loss retain last.pt and stop to diagnose inputs/AMP before changing any hyperparameter.

### T4 Package the Notebook and time the loop (who: agent, estimate: 2 h, runs on: laptop)

Goal. Produce an importable notebook that measures the real GPU loop before committing to full training.

Files. Create `inspectline/kaggle.py`. Modify `inspectline/model.py`, CLI and `tests/test_model.py`.

Interfaces. `cpu notebook --out work/defect-monitor.ipynb` emits nbformat 4.5 with unique cell IDs and an embedded base64 tar of `pyproject.toml`, `uv.lock`, `.python-version` and `inspectline/` source. Build from the project tree with an explicit allowlist. Notebook cells run setup, prefetch, timing, training and final predictions. Use an initial `RUN_MODE = "timing"` and `RESUME_ARCHIVE = ""`. In timing mode run `prepare --root /kaggle/temp/defect-data --train-only`, then `timing --data /kaggle/temp/defect-data --out /kaggle/working/timing.json --device cuda` using the CUDA runner `uv run --locked --extra cu126 python -m inspectline`. Timing uses carpet data, 10 warmup and 50 measured full optimizer steps, with CUDA synchronization at sample boundaries including data waits. Record median, p95, peak allocated MiB, driver/device and preparation wall clock. Discard timing weights. Full mode first runs the same train-only preparation in its own session. Expose `EPOCHS = 12` and `TRAIN_MINUTES = 140` in the parameters cell. The default then runs `train --data /kaggle/temp/defect-data --out /kaggle/temp/run --device cuda --epochs 12 --max-minutes 140` plus `--resume` after extracting the attached checkpoint archive into `/kaggle/temp/run`. Save an archive immediately after training. If complete, run full `prepare` and T6's `assess`, allowing them 45 minutes combined, and replace the saved archive on success. Use `defect-run.tgz` with file paths relative to `/kaggle/temp/run` in both cases. Produce a checkpoint archive even when the run stops at its time cap.

Tests. `test_notebook_archive_allowlist` asserts the valid notebook JSON loads and excludes work/ and credentials. `test_timeout_checkpoints_epoch` simulates an expired deadline and checks status and atomic last.pt for the completed epoch.

- [ ] Write and run failing packaging and timing tests.
- [ ] Implement the notebook and full-mode subprocesses. Run T6's final-assessment cell only after its implementation.
- [ ] Run model tests and generate the notebook with `cpu notebook --out work/defect-monitor.ipynb`.
- [ ] Commit.

Check. Notebook has ordered cells, defaults to timing and exposes resume settings. If archive validation fails, fix the generator before giving the notebook to the candidate.

### T5 Measure and run on Kaggle (who: him, estimate: 0.5 h hands-on plus up to 4 h GPU, runs on: Kaggle)

- [ ] Import the T4 notebook privately, enable Internet and a T4, confirm remaining allocation, and run timing as a saved version. Report GPU/driver, preparation minutes, median/p95 step time, peak allocated memory, time remaining and whether `timing.json` survived.
- [ ] Wait for the measured budget review and for T6–T7's assessment command before starting full mode. Import the regenerated notebook, set `RUN_MODE = "full"`, choose Save & Run All and keep it private. When training finishes, the notebook runs T6 against the full dataset and saves `defect-run.tgz` containing the four category directories, run metadata, threshold bundle and score JSONL. It also keeps a checkpoint-only archive when the time cap stops training.
- [ ] Download saved `defect-run.tgz` to `work/defect-run.tgz`. For a capped run, show `train.json` to the coding agent and wait before attaching the checkpoint output and resuming.

Check and report back. Timing used a T4 and made it through 50 measured steps. Proceed only after the agent checks the training budget against actual prep time, timing-run GPU usage and remaining quota. Report four best checkpoints and four completed 12-epoch histories for the nominal run, or the capped-run status. Stop the interactive session once a saved run has started.

### T6 Measure clean inspection performance (who: agent, estimate: 3 h, runs on: laptop and Kaggle)

Implement against fixtures during or before T5 timing, so the regenerated notebook contains the finished assessment before the full run starts.

Files. Create `inspectline/evaluate.py` and `tests/test_evaluate.py`. Modify CLI.

Goal. Freeze the scoring rules using only train and val, then score the official test set under all five conditions defined in T7.

Interfaces. `assess(data: Path, run: Path, device: str) -> dict` writes `run/scores.jsonl`, `run/bundle.json` and the first two aggregate CSVs under `run/reports/`. Run inference in float32 on CPU and CUDA. Each JSONL row contains `id,category,split,condition,defect,image_score,baseline_score,tp,fp,fn,stats,embedding`. Stats and embedding are defined in T7. For true normals, count false-positive pixels using the native shape. Store rows for val normal (clean) and test (all conditions). Compute clean train and val stats and embeddings in memory before scoring the official test rows. Bundle stores category SHA-256 identifiers of best.pt, pixel/image thresholds and T7's reference/threshold fields, using JSON numbers and lists. Complete thresholds prior to scoring test. `cpu assess --data work/data --run work/run --device cpu` reproduces the Kaggle assessment on laptop CPU. On Kaggle use the equivalent CUDA runner from T4 with `--data /kaggle/temp/defect-data --run /kaggle/temp/run --device cuda` and call full `prepare` first. Use the T7 transformations and calibrator jointly in the notebook before packing. For local reporting unpack with `mkdir -p work/run` then `tar -xzf work/defect-run.tgz -C work/run` after inspecting `tar -tzf work/defect-run.tgz` for unexpected paths.

Scoring. Image score is mean of the largest 656 probabilities on the 256×256 grid. Fit image decision threshold to the 95th percentile of clean validation scores (`method="higher"`, positive if strictly greater). Tune pixel cutoff over 0.1, 0.2, ..., 0.9 by mean synthetic-val-positive Dice on model-grid masks, breaking ties toward the higher cutoff. On real test resize probability maps to native extent with bilinear interpolation before applying the pixel cutoff with `>=`. Use a separate simple baseline: resize RGB to 16×16 with INTER_AREA, flatten [0,1] values, then mean absolute distance to the nearest effective-training vector in the same category. Fit using normal train only. No external score target.

Tests. `test_perfect_and_missed` checks Dice/IoU 1/1 and 0/0. `test_single_native_positive` checks a one-pixel positive is counted as a false negative when missed. `test_tied_auc` checks 0.5. `test_nearest_normal` uses training vectors all zeros and all ones, and query all 0.25, expected 0.25. `test_thresholds_val_only` alters test labels and confirms unchanged thresholds.

- [ ] Write and run failing metric tests.
- [ ] Implement the score pipeline, threshold freeze and clean report.
- [ ] Run tests, then verify the Kaggle assessment produced 2,180 test rows and 203 val rows plus four bundle entries.
- [ ] Commit code. Promote aggregate files in T10.

Check. Missing scores or undefined AUROC in any category fail assessment. A poor metric goes in the report. Investigate only broken invariants without tuning against test.

### T7 Calibrate and test drift (who: agent, estimate: 3 h, runs on: laptop and Kaggle assessment)

Files. Create `inspectline/drift.py` and `tests/test_drift.py`. Modify `evaluate.py` and CLI.

Goal. Measure the false-alert rate and distinguish distribution changes from performance loss.

Interfaces. `perturb(rgb: np.ndarray, condition: str, image_id: str) -> np.ndarray`, `luminance_stats(rgb: np.ndarray) -> np.ndarray`, `fit_reference(train: list[dict], val: list[dict]) -> dict` and `score_window(reference: dict, rows: list[dict]) -> dict`. Shift conditions in order are clean, bright (+40 intensity), blur (Gaussian 9×9, sigma 2), noise (independent Gaussian sigma 12 with PCG64 seeded by first eight SHA-256 bytes big-endian of `"77:" + image_id`), and contrast (`128 + 0.6*(x−128)`). Apply to native RGB before model preprocessing. Clip and round noninteger results to uint8. Use identical masks and test IDs under every condition.

Compute OpenCV RGB-to-gray on the 256×256 resized image, divide by 255, then extract mean, population standard deviation and mean absolute horizontal first difference. For each category, use clean train means and component standard deviations floored at 0.005. For each 20-image window, compute L2 distance of the standardized window stats mean from train, and L2 distance of the 512-D mean normalized embedding from the train embedding mean. Draw 500 validation windows (uniform without replacement within each, sorted ID input, seed 43 reset per category) and divide each distance by its median across the 500 windows floored at 0.000001. The combined score is the max of the two scaled distances. The response fields for the component distances hold the scaled values. Save component scales, means, stats std and the 95th percentile of combined validation scores (`method="higher"`). Alert when strictly greater. Monitor one category and model version at a time. Return `count,stats_distance,embedding_distance,score,threshold,alert`. Below 20 rows, return count and threshold, null distances and score, and false alert.

Tests. `test_shift_bytes` checks bright [250,20] becomes [255,60], contrast [0,128] becomes [51,128], and fixed noise repeats. `test_threshold_strict_and_warmup` checks score==threshold is false and 19 rows have null score. `test_known_mean_shift` checks 20 synthetic fixture rows with luminance change exceed their calibrated threshold. `test_paired_windows` asserts all five conditions use the same IDs per draw.

- [ ] Write and run failing drift tests.
- [ ] Implement transforms, reference calibration and reporting.
- [ ] Run tests. Verify the regenerated notebook contains the implementation before T5 starts full mode.
- [ ] Run `cpu drift-report --scores work/run/scores.jsonl --bundle work/run/bundle.json --out work/run/reports` after T5 returns. Inspect all 20 rows and the shift plot.
- [ ] Commit.

Check. Every condition has scores for all four categories and alerts measured on the same IDs. If clean windows alert often or the target shift seldom alerts, report the actual rates and preserve the frozen threshold.

### T8 Serve, persist and replay (who: agent, estimate: 4 h, runs on: laptop)

Files. Create `inspectline/service.py`, `inspectline/dashboard.html`, `tests/test_service.py`, `Dockerfile`, `.dockerignore` and the CI workflow. Modify fixture and CLI.

Goal. One local container serves inference and a drift dashboard with persistent prediction logs.

Interfaces. `create_app(run_dir: Path, db_path: Path, fixture: bool = False) -> FastAPI`. Add `GET /health` (status, fixture, categories), `POST /predict/{category}` (raw PNG/JPEG body, `X-Request-ID` UUID, score, thresholded defect flag, Base64 256×256 thresholded grayscale PNG mask, UTC timestamp and model ID), `GET /drift/{category}` (T7 dict) and `GET /` (dashboard). Use a 10 MiB streamed body limit, validate decodable image and category, and keep only prediction metadata, mask response, image SHA-256 and drift vectors in SQLite. Primary key is request UUID. Repeat with same category/model/hash returns stored JSON (200). A mismatch returns 409. Unknown category returns 404, oversize 413 and invalid body/ID 422. Use one Uvicorn worker, parameterized SQLite queries, one connection per operation and a transaction for deduplication and insertion. Open SQLite in WAL mode with a five-second busy timeout. Order window rows by descending integer insertion sequence, limit 20, and filter by category and current model hash. Dashboard polls every second and displays count, scaled scores, threshold, alert and fixture mode.

The fixture uses 20 generated 256×256 grayscale-in-RGB checkerboards with alternating intensities 96/128 in 8 px cells. For fixture reference, use 40 normal generated rows (20 as train, 20 as val), using normalized embedding `[1,0,...,0]` and an all-zero probability map. Replay 20 clean then 20 bright (+40) images through the API at one per second. Fixed fixture inputs give clean score 0 and a nonzero bright shift. Demo implementation prints actual API output and uses a fresh database. Use distinct deterministic UUID5 IDs for each position. Real mode requires the four model/checkpoint pairs in the bundle and verifies hashes before readiness.

Tests. `test_prediction_retry_and_restart`, `test_mixed_category_or_version_window`, `test_warmup_and_alert` (19 rows warm up, 20 clean no alert, 20 shifted alert), `test_bad_input_leaves_no_rows` and `test_real_checkpoint_load` (fixture-generated U-Net inference in a one-category test bundle using an injected test loader). Use FastAPI TestClient.

- [ ] Write and run failing service tests.
- [ ] Build API, dashboard, fixture and Dockerfile. Base image uses the checked digest. At build install uv 0.13.15 and run locked CPU sync. Use `WORKDIR /app` and a CMD serving `0.0.0.0:8000` via `python -m inspectline serve` in the venv. Read `DEFECT_RUN_DIR` and `DEFECT_DB_PATH`. Enable fixture only with `DEFECT_FIXTURE=1`.
- [ ] Run tests and the container check below. Add the same CPU pytest and fixture Docker check in CI on push and pull request. Pin both action SHAs above, use ubuntu-24.04 and read-only contents permission.
- [ ] Commit.

```bash
mkdir -p work/service
defect_smoke_dir=$(mktemp -d "$PWD/work/service/run.XXXXXX")
docker build -t defect-monitor:local .
docker run --rm -d --name defect-monitor -p 127.0.0.1:8000:8000 \
  --mount "type=bind,src=$defect_smoke_dir,dst=/var/defect" \
  -e DEFECT_FIXTURE=1 -e DEFECT_DB_PATH=/var/defect/smoke.sqlite defect-monitor:local
cpu replay --base-url http://127.0.0.1:8000 --interval 0 --expect-fixture
docker stop defect-monitor
```

Check. Replay retries health for 30 seconds, sends 40 predictions, asserts 20 clean rows without alert followed by 20 shifted rows with alert, and reports the two final scores. For real mode mount `work/run` read-only at `/models`, set `DEFECT_RUN_DIR=/models`, use a fresh database and omit fixture mode. If Docker startup fails, check runtime imports and mounts before editing the lock. Stop the container after each check.

### T9 Validate the Azure job locally (who: agent, estimate: 1.5 h, runs on: laptop)

Files. Create `azure-job.yml`, `.amlignore`, `inspectline/azure.py`, `tests/test_azure.py`. Modify CLI.

Goal. Demonstrate the same training script can be expressed as a CPU command job.

Interfaces. Use YAML `type: command`, `code: .`, `compute: azureml:cpu-cluster`, `environment.build.path: .` (nested YAML mapping, existing Dockerfile), `inputs.data` as `type: uri_folder`, `path: azureml:mvtec-training:1`, `mode: ro_mount`. `outputs.run` is `type: uri_folder`, `mode: rw_mount`. Job command is `/app/.venv/bin/python -m inspectline train --data "${{inputs.data}}" --out "${{outputs.run}}" --device cpu --epochs 12 --max-minutes 600`. The two named resources are placeholders for a future workspace. Use the Microsoft reference's schema URL in the YAML. `cpu azure-check --job azure-job.yml --schema work/commandJob.schema.json` verifies SHA-256 and Draft 7 validation. Then print the command with fixture paths substituted, keeping the image interpreter and explicitly adding fixture flag and changing epochs and cap for the local test.

Tests. `test_schema_hash` rejects one changed byte. `test_azure_bindings` verifies exact input/output substitutions and that the local run changes only the fixture flag, epoch/cap values and the two bindings. `test_missing_output` fails before invocation.

- [ ] Write and run failing Azure tests.
- [ ] Implement YAML and schema check. Retrieve the commandJob schema via the linked Microsoft reference to the specified work path. If its SHA differs, stop and compare schema changes before updating the fingerprint.
- [ ] Run tests and `cpu azure-check --job azure-job.yml --schema work/commandJob.schema.json`.
- [ ] Run `mkdir -p work/azure-out` and the local fixture equivalent below.
- [ ] Commit.

```bash
docker run --rm --network none \
  --mount "type=bind,src=$PWD/work/azure-out,dst=/out" defect-monitor:local \
  /app/.venv/bin/python -m inspectline train --fixture --data /tmp/fixture --out /out --device cpu --epochs 1 --max-minutes 15
```

Check. Schema passes, command bindings are printed, and `work/azure-out/carpet/best.pt` exists with finite loss in history. If the schema service is unavailable, report the local training check and leave schema validation pending. Keep the Azure status in README to what ran.

### T10 Document the benchmark and verify the build (who: agent, estimate: 2 h, runs on: laptop)

Files. Create `README.md` and `docs/{clean.csv,defect_types.csv,shifts.csv,shift.png}`.

Goal. Deliver the results and record the monitor responding to a lighting change.

Interfaces. Promote only aggregate outputs from `work/run/reports`. Use the Docker check from T8 and `cpu replay --base-url http://127.0.0.1:8000 --interval 1 --expect-fixture`.

- [ ] Copy the measured aggregate reports and write the README with the outline below.
- [ ] Run `uv run --locked --extra cpu pytest -q` and the T8 container fixture check.
- [ ] Verify the README numbers against the CSVs and commit locally.

Check. Full tests and replay pass, four clean rows, 20 defect-type rows, 20 shift rows, Azure check status and reproducible commands in README. If real drift alerts are weak, describe the measured result in README.

### T11 Record the local demo (who: him, estimate: 0.5 h, runs on: laptop)

- [ ] Use T8 to start a fresh fixture database. Open `http://127.0.0.1:8000/` and start recording. At second 5 run `cpu replay --base-url http://127.0.0.1:8000 --interval 1 --expect-fixture`.
- [ ] Show the clean block, then the lighting alert, threshold and component scores. Hold the final view through second 60. Save as `docs/demo.gif`.
- [ ] Open the GIF to check visibility and duration (60 s ±2 s), then add it to the local repository and confirm the README link resolves.

Check and report back. Clean and bright windows visibly produce different alert states. Report GIF path, duration and the two final scores.

## Training budget

At batch 8, two items per effective training image yield 56/53/49/46 steps per epoch in category order. Twelve epochs total 2,448 steps, plus 406 validation items across the categories per epoch. Budget one short Kaggle timing session (target <=30 min) and one full saved session. Estimate 0.3–1.2 s/step (12–49 min optimizing), up to 35 minutes for full-run preparation, a 140-minute training cap and a 45-minute cap for final data preparation and assessment. Target under 4 hours total after measuring the pilot. At T5 estimate minutes as `pilot_minutes + prep_minutes + 1.25 * 2448 * p95_seconds / 60 + 45`, with 25% training overhead for validation and checkpoint writes. Proceed if the estimate is within the available GPU allocation and 240 minutes, and the estimated training segment fits the cap. Reduce the full-run cap further if the measured pilot and preparation leave fewer than 140 minutes after reserving 45 minutes for final assessment. If the estimate exceeds budget, repeat the budget calculation for 1,224 steps and set `EPOCHS = 6` for all categories before seeing test metrics. Document the changed budget and use a fresh output directory. If the reduced estimate still exceeds budget, stop and wait for quota. If Kaggle prevents completion, resume from committed epoch snapshots or stop until a free T4 slot returns.

## Evaluation protocol

Test 436 originals per condition, with category counts above. Image AUROC uses `roc_auc_score(y_true, score)`, positive means any real defect. Accuracy is correct image decisions divided by all test items at the frozen threshold, with false positive rate on good images. Mean Dice and IoU on defective originals use `2TP/(2TP+FP+FN)` and `TP/(TP+FP+FN)` per image, then macro-average each within category. Report test good false-positive image rate in clean table and keep aggregate type Dice with count and image misses. For each category and condition, subtract clean accuracy, AUROC and Dice from each shifted counterpart on the same IDs. Bootstrap 2,000 replicates by independently resampling within good/defective strata using seed 44 reset per category, reusing indices for paired deltas. Take percentile [2.5,97.5] bounds. These intervals describe variation over test images under one trained model.

Use 100 monitoring windows per category and condition, seed 45 reset per category. Count alerts out of 100. Uniformly choose 20 distinct IDs from each category's official test good subset per draw and reuse IDs across conditions. Report the clean false-alert fraction and shifted alert fractions as descriptive replay rates. Overlapping windows are dependent, and the rows are a fixed sample from MVTec. Draw separately from the labeled performance calculation so changes in defective prevalence do not explain this alert comparison.

README embeds the clean table (category, n, baseline AUROC with CI, U-Net AUROC with CI, native Dice/IoU with CI, image accuracy with CI and good FPR). `defect_types.csv` columns are category,type,n,misses,mean_dice. The shift table contains category,condition,n,accuracy_delta,auc_delta,dice_delta and CI pairs, median window score, alert threshold, alert count and alert fraction. Plot a four-panel figure (one per category) with accuracy and Dice change in percentage points on the left axis and alert fraction on the right, with clean and four shifts in the specified order. List the worst two real defective test IDs per category by native Dice, then ID for ties, and review their overlays locally. Discuss observed failure patterns with type and count in the README. Keep those overlays in work/.

## README and demo

Sections are Problem, Data and training, Clean results, Shift replay and failure analysis, Reproduce, and Limits. Include data attribution and model initialization, then describe synthetic training defects, clean test performance, severity settings, the monitor's reference and the clean false-alert rate. State that the lighting, blur, noise and contrast experiments are simulations from public industrial images. State that the service and Azure check ran locally and give the exact Kaggle device and timing after T5. Show the 60-second demo on synthetic fixture images with a visible fixture label. The fixture demonstrates alert wiring, and the MVTec shift table measures behavior on the benchmark.

## Risks and stop conditions

- If the mirror loses public access, the stored paths disappear, or integrity checks fail, stop before training and show the candidate the exact failing ID or request. A substitute dataset needs a new protocol.
- If the T4 smoke fails or remaining free quota cannot fit even the reduced plan, preserve checkpoint outputs and wait for quota or a compatible free T4. Record the configuration and counts that produced the results.
- If validation scores are nonfinite or a checkpoint is incompatible, diagnose with the local fixture and training/validation data. A low real-test result is a result to report.
- If deployment or publication is proposed, keep this deliverable local and ask the candidate to review dataset licensing and intended use before proceeding.

## Sources

- [Official MVTec AD dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) confirms normal-only train, annotated test anomalies and licensing.
- [Pinned FiftyOne export](https://huggingface.co/datasets/Voxel51/mvtec-ad/tree/30a183a3b96e3aef953f230784b123b719b09d97) supplies source IDs, split labels and file paths.
- [DRAEM, ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/html/Zavrtanik_DRAEM_-_A_Discriminatively_Trained_Reconstruction_Embedding_for_Surface_Anomaly_Detection_ICCV_2021_paper.html) provides precedent for synthetic localization supervision.
- [OpenCV 4.12 image codecs](https://docs.opencv.org/4.12.0/d4/da8/group__imgcodecs.html) and [scikit-learn 1.7 ROC AUC](https://scikit-learn.org/1.7/modules/generated/sklearn.metrics.roc_auc_score.html) document the decode and metric APIs.
- [FastAPI container guide](https://fastapi.tiangolo.com/deployment/docker/), [FastAPI TestClient](https://fastapi.tiangolo.com/tutorial/testing/) and [Docker run](https://docs.docker.com/reference/cli/docker/container/run/) document local serving and integration checks.
- [Azure ML command job examples](https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command#examples) document the command schema and build environment.