"""Command line: python -m inspectline <command>."""

import argparse
import json
import sys


def _smoke(a):
    from .env import smoke

    print(json.dumps(smoke(a.device), indent=2))


def _prepare(a):
    from pathlib import Path

    from .data import prepare

    print(json.dumps(prepare(Path(a.root), train_only=a.train_only), indent=2))


def _train(a):
    from pathlib import Path

    from .model import train

    res = train(Path(a.data), Path(a.out), a.device, a.epochs, a.max_minutes, a.resume, fixture=a.fixture)
    print(json.dumps(res, indent=2))


def _timing(a):
    from pathlib import Path

    from .model import timing

    print(json.dumps(timing(Path(a.data), Path(a.out), a.device), indent=2))


def _notebook(a):
    from pathlib import Path

    from .kaggle import build_notebook

    build_notebook(Path(a.out))
    print(a.out)


def _pack(a):
    from pathlib import Path

    from .kaggle import pack_run

    pack_run(Path(a.run), Path(a.out), include_last=a.with_last)


def _unpack(a):
    from pathlib import Path

    from .kaggle import safe_extract

    safe_extract(Path(a.archive), Path(a.dest))


def _assess(a):
    from pathlib import Path

    from .evaluate import assess

    print(json.dumps(assess(Path(a.data), Path(a.run), a.device), indent=2))


def _drift_report(a):
    from pathlib import Path

    from .evaluate import clean_report, shift_report

    clean_report(Path(a.scores), Path(a.bundle), Path(a.out))
    shift_report(Path(a.scores), Path(a.bundle), Path(a.out))
    print(a.out)


def _serve(a):
    import os
    from pathlib import Path

    import uvicorn

    from .service import create_app

    app = create_app(
        Path(os.environ.get("DEFECT_RUN_DIR", "/models")),
        Path(os.environ.get("DEFECT_DB_PATH", "/var/defect/predictions.sqlite")),
        fixture=os.environ.get("DEFECT_FIXTURE") == "1",
    )
    uvicorn.run(app, host=a.host, port=a.port, workers=1)


def _replay(a):
    from .service import replay

    replay(a.base_url, a.interval, a.expect_fixture, a.pause_after_clean)


def _azure_check(a):
    import shlex
    from pathlib import Path

    import yaml

    from .azure import check_job, local_command

    res = check_job(Path(a.job), Path(a.schema))
    print(json.dumps(res, indent=2))
    job = yaml.safe_load(Path(a.job).read_text())
    print("local fixture command:", shlex.join(local_command(job, "/tmp/fixture", "/out")))


def _overlays(a):
    from pathlib import Path

    from .evaluate import write_overlays

    for path in write_overlays(Path(a.data), Path(a.run), Path(a.out), a.device):
        print(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inspectline")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke", help="print versions and run one op on the device")
    s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    s.set_defaults(func=_smoke)
    s = sub.add_parser("prepare", help="download and validate the pinned MVTec subset")
    s.add_argument("--root", required=True)
    s.add_argument("--train-only", action="store_true")
    s.set_defaults(func=_prepare)
    s = sub.add_parser("train", help="train one U-Net per category on synthetic defects")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    s.add_argument("--epochs", type=int, default=12)
    s.add_argument("--max-minutes", type=float, default=140.0)
    s.add_argument("--resume", action="store_true")
    s.add_argument("--fixture", action="store_true")
    s.set_defaults(func=_train)
    s = sub.add_parser("timing", help="time 50 optimizer steps on carpet")
    s.add_argument("--data", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    s.set_defaults(func=_timing)
    s = sub.add_parser("notebook", help="write the Kaggle notebook with the embedded source")
    s.add_argument("--out", required=True)
    s.set_defaults(func=_notebook)
    s = sub.add_parser("pack", help="archive a run directory")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--with-last", action="store_true")
    s.set_defaults(func=_pack)
    s = sub.add_parser("unpack", help="extract a run archive after checking every member")
    s.add_argument("--archive", required=True)
    s.add_argument("--dest", required=True)
    s.set_defaults(func=_unpack)
    s = sub.add_parser("assess", help="freeze thresholds on val, score the official test set")
    s.add_argument("--data", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    s.set_defaults(func=_assess)
    s = sub.add_parser("drift-report", help="clean and shift reports from scores.jsonl")
    s.add_argument("--scores", required=True)
    s.add_argument("--bundle", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(func=_drift_report)
    s = sub.add_parser("overlays", help="worst-defect overlays from reports/worst.csv (local only)")
    s.add_argument("--data", required=True)
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    s.set_defaults(func=_overlays)
    s = sub.add_parser("serve", help="run the API (env DEFECT_RUN_DIR, DEFECT_DB_PATH, DEFECT_FIXTURE)")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(func=_serve)
    s = sub.add_parser("replay", help="send 20 clean and 20 bright fixture images and check alerts")
    s.add_argument("--base-url", required=True)
    s.add_argument("--interval", type=float, default=1.0)
    s.add_argument("--expect-fixture", action="store_true")
    s.add_argument("--pause-after-clean", type=float, default=0.0, help="seconds to hold after the clean block")
    s.set_defaults(func=_replay)
    s = sub.add_parser("azure-check", help="validate azure-job.yml against the pinned schema")
    s.add_argument("--job", default="azure-job.yml")
    s.add_argument("--schema", required=True)
    s.set_defaults(func=_azure_check)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
