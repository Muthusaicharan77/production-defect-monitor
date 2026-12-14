import shlex
from pathlib import Path

import pytest
import yaml

from inspectline import azure

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "properties": {"type": {"const": "command"}, "command": {"type": "string"}},
    "required": ["type", "command"],
}


def write_schema(tmp_path, text=None):
    import json

    p = tmp_path / "schema.json"
    p.write_text(text if text is not None else json.dumps(SCHEMA))
    return p


def test_schema_hash(tmp_path, monkeypatch):
    p = write_schema(tmp_path)
    import hashlib

    monkeypatch.setattr(azure, "SCHEMA_SHA256", hashlib.sha256(p.read_bytes()).hexdigest())
    out = azure.check_job(ROOT / "azure-job.yml", p)
    assert out["valid"] is True
    p.write_bytes(p.read_bytes()[:-1] + b" ")
    with pytest.raises(ValueError, match="sha256"):
        azure.check_job(ROOT / "azure-job.yml", p)


def test_job_yaml_content():
    job = yaml.safe_load((ROOT / "azure-job.yml").read_text())
    assert job["type"] == "command" and job["code"] == "." and job["compute"] == "azureml:cpu-cluster"
    assert job["environment"] == {"build": {"path": "."}}
    assert job["inputs"]["data"] == {"type": "uri_folder", "path": "azureml:mvtec-training:1", "mode": "ro_mount"}
    assert job["outputs"]["run"] == {"type": "uri_folder", "mode": "rw_mount"}
    assert job["$schema"] == azure.SCHEMA_URL


def test_azure_bindings():
    job = yaml.safe_load((ROOT / "azure-job.yml").read_text())
    orig = shlex.split(job["command"])
    local = azure.local_command(job, "/tmp/fixture", "/out")
    assert orig[:4] == ["/app/.venv/bin/python", "-m", "inspectline", "train"]
    assert local[:4] == orig[:4]

    def opts(argv):
        d, i = {}, 4
        while i < len(argv):
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                d[argv[i]] = argv[i + 1]
                i += 2
            else:
                d[argv[i]] = True
                i += 1
        return d

    o, l = opts(orig), opts(local)
    changed = {k for k in o.keys() | l.keys() if o.get(k) != l.get(k)}
    assert changed == {"--data", "--out", "--fixture", "--epochs", "--max-minutes"}
    assert o["--data"] == "${{inputs.data}}" and o["--out"] == "${{outputs.run}}"
    assert l["--data"] == "/tmp/fixture" and l["--out"] == "/out" and l["--fixture"] is True
    assert (l["--epochs"], l["--max-minutes"]) == ("1", "15")
    assert (o["--epochs"], o["--max-minutes"], o["--device"]) == ("12", "600", "cpu")


def test_missing_output():
    job = yaml.safe_load((ROOT / "azure-job.yml").read_text())
    del job["outputs"]
    with pytest.raises(ValueError, match="outputs.run"):
        azure.local_command(job, "/tmp/fixture", "/out")
