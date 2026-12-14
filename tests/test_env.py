import sqlite3
import sys

import cv2
import numpy as np
import torch
import torchvision


def test_versions_and_ops():
    assert sys.version.split()[0] == "3.11.14"
    # CPU build on both x86_64 (+cpu suffix) and aarch64 (may lack the suffix)
    assert torch.__version__.startswith("2.8.0") and torch.version.cuda is None
    assert torchvision.__version__.startswith("0.23.0")
    keep = torchvision.ops.nms(torch.tensor([[0.0, 0, 10, 10]]), torch.tensor([0.9]), 0.5)
    assert keep.tolist() == [0]
    img = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    assert (cv2.imdecode(buf, cv2.IMREAD_UNCHANGED) == img).all()
    con = sqlite3.connect(":memory:")
    assert con.execute("select 1").fetchone() == (1,)


def test_smoke_cpu_reports_versions():
    from inspectline.env import smoke

    out = smoke("cpu")
    assert out["python"] == "3.11.14"
    assert out["torch"].startswith("2.8.0")
    assert out["device"] == "cpu"
    assert set(out) >= {"python", "torch", "torchvision", "cv2", "sqlite", "device"}


def test_unet_shape():
    from inspectline.model import build_model

    m = build_model(pretrained=False).eval()
    with torch.no_grad():
        y = m(torch.zeros(1, 3, 256, 256))
    assert tuple(y.shape) == (1, 1, 256, 256) and y.dtype == torch.float32
