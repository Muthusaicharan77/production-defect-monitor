"""Environment smoke check: versions and a real operator on the chosen device."""

import platform
import sqlite3


def smoke(device: str) -> dict:
    import cv2
    import torch
    import torchvision

    out = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cv2": cv2.__version__,
        "sqlite": sqlite3.sqlite_version,
        "device": device,
    }
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")
        dev = torch.device("cuda:0")
        conv = torch.nn.Conv2d(3, 4, 3).to(dev)
        x = torch.randn(2, 3, 16, 16, device=dev, requires_grad=True)
        y = conv(x)
        y.sum().backward()
        torch.cuda.synchronize()
        out.update(
            gpu=torch.cuda.get_device_name(0),
            cuda_runtime=torch.version.cuda,
            cuda_check={
                "forward_shape": list(y.shape),
                "forward_sum": float(y.sum()),
                "grad_norm": float(conv.weight.grad.norm()),
            },
        )
    elif device != "cpu":
        raise ValueError(f"unknown device {device!r}")
    return out
