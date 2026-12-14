from pathlib import Path


def pytest_configure(config):
    # pyproject sets --basetemp=work/pytest-tmp (keeps big fixture checkpoints off the Pi's
    # RAM-backed /tmp); work/ is git-ignored, so create it in fresh checkouts such as CI.
    (Path(config.rootpath) / "work").mkdir(exist_ok=True)
