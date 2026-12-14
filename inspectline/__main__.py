"""Command line: python -m inspectline <command>."""

import argparse
import json
import sys


def _smoke(a):
    from .env import smoke

    print(json.dumps(smoke(a.device), indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="inspectline")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke", help="print versions and run one op on the device")
    s.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    s.set_defaults(func=_smoke)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
