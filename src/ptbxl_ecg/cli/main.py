"""Argument parser and command dispatch.

Keep this file thin: parse, build a Config, delegate to a command module.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import __version__
from ..core.config import Config
from ..core.logging import setup_logging
from . import check_data, evaluate, prepare, train


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ptbxl-ecg",
        description="PTB-XL 12-lead ECG multi-label classification (5 superclasses).",
    )
    parser.add_argument("--version", action="version", version=f"ptbxl-ecg {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    common.add_argument("--data-root", type=Path, default=None)
    common.add_argument("--log-level", default="INFO")

    check = subparsers.add_parser(
        "check-data", parents=[common], help="verify the PTB-XL folder is complete"
    )
    check.add_argument(
        "--sample", type=int, default=None, help="only check the first N records"
    )

    prep = subparsers.add_parser(
        "prepare", parents=[common], help="build labels, splits, stats and the waveform cache"
    )
    prep.add_argument(
        "--limit", type=int, default=None, help="use only N records per split (debug)"
    )
    prep.add_argument(
        "--no-cache", action="store_true", help="stop before reading waveforms"
    )

    tr = subparsers.add_parser(
        "train", parents=[common], help="train one run (writes runs/<name>/)"
    )
    tr.add_argument("--run-name", default=None, help="defaults to project.name")
    tr.add_argument("--limit", type=int, default=None, help="use N records per split")
    tr.add_argument("--epochs", type=int, default=None, help="override train.epochs")

    ev = subparsers.add_parser(
        "evaluate", parents=[common], help="metrics, thresholds and figures for a run"
    )
    ev.add_argument("--run", type=Path, required=True, help="path to runs/<name>")
    ev.add_argument("--limit", type=int, default=None, help="use N records per split")

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    try:
        cfg = Config.load(args.config)
    except FileNotFoundError:
        print(f"error: config not found: {args.config}", file=sys.stderr)
        return 2

    if args.data_root is not None:
        cfg = cfg.override("paths.data_root", str(args.data_root))

    try:
        if args.command == "check-data":
            result = check_data.run(cfg, sample=args.sample)
            print(json.dumps(result, indent=2))
            return 0 if result.get("ok") else 1

        if args.command == "prepare":
            result = prepare.run(cfg, limit=args.limit, skip_cache=args.no_cache)
            print(json.dumps(result, indent=2, default=str))
            return 0

        if args.command == "train":
            run_name = args.run_name or str(cfg.get("project.name"))
            result = train.run(cfg, run_name, limit=args.limit, epochs=args.epochs)
            print(json.dumps(result, indent=2, default=str))
            return 0

        if args.command == "evaluate":
            result = evaluate.run(args.run, limit=args.limit)
            print(json.dumps(result, indent=2, default=str))
            return 0

    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2
