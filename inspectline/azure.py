"""Local validation of the Azure ML command job (spec T9). Nothing here talks to Azure."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import yaml

SCHEMA_URL = "https://azuremlschemas.azureedge.net/latest/commandJob.schema.json"
SCHEMA_SHA256 = "3e6ef009c98ea4a1db5f15fa2cd711e5a3611d7a4bc978ae9113a2c4e91cea88"
BINDINGS = {"${{inputs.data}}": "data", "${{outputs.run}}": "out"}


def check_job(job: Path, schema: Path) -> dict:
    import jsonschema

    raw = Path(schema).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SCHEMA_SHA256:
        raise ValueError(f"schema sha256 {digest} differs from the checked {SCHEMA_SHA256}")
    spec = yaml.safe_load(Path(job).read_text())
    validator = jsonschema.Draft7Validator(json.loads(raw))
    errors = sorted(validator.iter_errors(spec), key=lambda e: list(e.path))
    if errors:
        raise ValueError("; ".join(f"{'/'.join(map(str, e.path))}: {e.message}" for e in errors))
    return {"valid": True, "schema_sha256": digest, "command": shlex.split(spec["command"])}


def local_command(job: dict, data: str, out: str) -> list[str]:
    """The job's command with the two bindings replaced, in fixture mode for a short local run."""
    if "run" not in (job.get("outputs") or {}):
        raise ValueError("job has no outputs.run binding")
    if "data" not in (job.get("inputs") or {}):
        raise ValueError("job has no inputs.data binding")
    values = {"data": data, "out": out}
    argv = [values[BINDINGS[a]] if a in BINDINGS else a for a in shlex.split(job["command"])]
    for flag, val in (("--epochs", "1"), ("--max-minutes", "15")):
        argv[argv.index(flag) + 1] = val
    argv.insert(argv.index("train") + 1, "--fixture")
    return argv
