"""Kaggle notebook generation and run archives (spec T4)."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import tarfile
import uuid
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
ALLOW_FILES = ("pyproject.toml", "uv.lock", ".python-version")
ALLOW_SUFFIXES = (".py", ".html")


def _source_files(root: Path) -> list[str]:
    names = [n for n in ALLOW_FILES]
    for p in sorted((root / "inspectline").rglob("*")):
        if p.is_file() and p.suffix in ALLOW_SUFFIXES and "__pycache__" not in p.parts:
            names.append(p.relative_to(root).as_posix())
    return names


def source_tgz(root: Path = ROOT) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", format=tarfile.PAX_FORMAT) as t:
        for name in _source_files(root):
            data = (root / name).read_bytes()
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime, ti.mode = len(data), 0, 0o644
            t.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _commit(root: Path) -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *ALLOW_FILES, "inspectline"],
                               cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _cell(kind: str, src: str) -> dict:
    c = {"cell_type": kind, "id": uuid.uuid4().hex[:12], "metadata": {}, "source": src.splitlines(True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


INTRO = """# Production defect monitor: Kaggle training run

Trains four ResNet34 U-Nets (carpet, grid, leather, tile) on synthetic defects from the public
MVTec AD dataset (CC BY-NC-SA 4.0, https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
read from the pinned Hugging Face mirror. Code: the embedded archive below, built from commit
`{commit}`. Keep this notebook private. Needs a T4 GPU and Internet on.

`RUN_MODE = "timing"`: 50 measured optimizer steps on carpet. `RUN_MODE = "full"`: training, then
the final assessment. For a capped run, attach the previous output and set `RESUME_ARCHIVE`.
"""

PARAMS = """RUN_MODE = "timing"      # "timing" or "full"
RESUME_ARCHIVE = ""      # e.g. /kaggle/input/<previous-output>/defect-run.tgz
EPOCHS = 12
TRAIN_MINUTES = 140
SOURCE_COMMIT = "{commit}"
"""

HELPER = """import base64, io, json, os, subprocess, tarfile, time
from pathlib import Path


def run(args, cwd=None, timeout=None):
    args = [str(a) for a in args]
    print("$", " ".join(args), flush=True)
    subprocess.run(args, cwd=cwd, check=True, timeout=timeout)


# --- unpack the tracked source
SOURCE_TGZ = "{b64}"
SRC = Path("/kaggle/temp/defect-monitor")
SRC.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(SOURCE_TGZ))) as t:
    t.extractall(SRC, filter="data")
print(sorted(p.name for p in SRC.iterdir()), SOURCE_COMMIT)
"""

SETUP = """run(["bash", "-c", "set -euo pipefail; "
     "python3 -m venv .uv-bootstrap; "
     ".uv-bootstrap/bin/python -m pip install -q uv==0.13.15; "
     ".uv-bootstrap/bin/uv python install 3.11.14; "
     ".uv-bootstrap/bin/uv sync --locked --extra cu126; "
     "nvidia-smi"], cwd=SRC)
IL = [SRC / ".uv-bootstrap/bin/uv", "run", "--locked", "--extra", "cu126", "python", "-m", "inspectline"]
run(IL + ["smoke", "--device", "cuda"], cwd=SRC)
"""

MODE = """DATA, RUN, W = "/kaggle/temp/defect-data", "/kaggle/temp/run", Path("/kaggle/working")
if RUN_MODE == "timing":
    run(IL + ["prepare", "--root", DATA, "--train-only"], cwd=SRC)
    run(IL + ["timing", "--data", DATA, "--out", W / "timing.json", "--device", "cuda"], cwd=SRC)
    print(open(W / "timing.json").read())
elif RUN_MODE == "full":
    run(IL + ["prepare", "--root", DATA, "--train-only"], cwd=SRC)
    resume = []
    if RESUME_ARCHIVE:
        run(IL + ["unpack", "--archive", RESUME_ARCHIVE, "--dest", RUN], cwd=SRC)
        resume = ["--resume"]
    try:
        run(IL + ["train", "--data", DATA, "--out", RUN, "--device", "cuda", "--epochs", EPOCHS,
                  "--max-minutes", TRAIN_MINUTES] + resume, cwd=SRC)
    finally:  # checkpoint archive even when training stops at its cap
        run(IL + ["pack", "--run", RUN, "--out", W / "defect-run.tgz", "--with-last"], cwd=SRC)
    status = json.load(open(f"{RUN}/train.json"))["status"]
    print("training status:", status)
    if all(v == "complete" for v in status.values()):
        t0 = time.time()
        run(IL + ["prepare", "--root", DATA], cwd=SRC, timeout=45 * 60)
        run(IL + ["assess", "--data", DATA, "--run", RUN, "--device", "cuda"], cwd=SRC,
            timeout=max(60, 45 * 60 - (time.time() - t0)))
        run(IL + ["pack", "--run", RUN, "--out", W / "defect-run.tgz.new"], cwd=SRC)
        os.replace(W / "defect-run.tgz.new", W / "defect-run.tgz")
        print("assessment packed")
else:
    raise ValueError(f"unknown RUN_MODE {RUN_MODE!r}")
"""


def build_notebook(out: Path, root: Path = ROOT) -> None:
    commit = _commit(root)
    b64 = base64.b64encode(source_tgz(root)).decode()
    cells = [
        _cell("markdown", INTRO.format(commit=commit)),
        _cell("code", PARAMS.format(commit=commit)),
        _cell("code", HELPER.replace("{b64}", b64)),
        _cell("code", SETUP),
        _cell("code", MODE),
    ]
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(nb, indent=1) + "\n")


def _check_member(m: tarfile.TarInfo) -> None:
    p = PurePosixPath(m.name)
    if p.is_absolute() or ".." in p.parts or m.name.startswith("\\"):
        raise ValueError(f"unsafe archive member path: {m.name}")
    if not (m.isfile() or m.isdir()):
        raise ValueError(f"archive member is not a plain file or folder: {m.name}")


def safe_extract(tgz: Path, dest: Path) -> None:
    with tarfile.open(tgz) as t:
        members = t.getmembers()
        for m in members:
            _check_member(m)
        Path(dest).mkdir(parents=True, exist_ok=True)
        t.extractall(dest, members=members, filter="data")


def pack_run(run: Path, out: Path, include_last: bool = False) -> None:
    run, out = Path(run), Path(out)
    tmp = out.with_name(out.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as t:
        for p in sorted(run.rglob("*")):
            if not p.is_file() or p.name.endswith(".tmp"):
                continue
            if p.name == "last.pt" and not include_last:
                continue
            t.add(p, arcname=p.relative_to(run).as_posix(), recursive=False)
    os.replace(tmp, out)
