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
from . import (
    analyze_errors,
    build_documents,
    check_data,
    compare,
    evaluate,
    package,
    prepare,
    report_assets,
    train,
)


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

    err = subparsers.add_parser(
        "analyze-errors", parents=[common], help="select and document error cases"
    )
    err.add_argument("--run", type=Path, required=True)
    err.add_argument("--n", type=int, default=5, help="number of cases (>=5)")

    cmp_parser = subparsers.add_parser(
        "compare", parents=[common], help="compare test metrics of evaluated runs"
    )
    cmp_parser.add_argument("--runs", type=Path, nargs="+", required=True)
    cmp_parser.add_argument("--out", type=Path, default=None)

    assets = subparsers.add_parser(
        "report-assets", parents=[common], help="collect tables and figures for the report"
    )
    assets.add_argument("--run", type=Path, required=True)
    assets.add_argument("--comparison", type=Path, nargs="*", default=None)

    doc = subparsers.add_parser(
        "build-report", parents=[common], help="generate the Word report"
    )
    doc.add_argument("--run", type=Path, required=True)
    doc.add_argument("--out", type=Path, default=Path("01_实验报告.docx"))
    doc.add_argument("--author", default="CHEN QIU ELVIS ENRIQUE (陈昌发)")
    doc.add_argument("--student-id", default="软工2401班 · Student ID: I202320150")

    ppt = subparsers.add_parser(
        "build-slides", parents=[common], help="generate the slide deck"
    )
    ppt.add_argument("--run", type=Path, required=True)
    ppt.add_argument("--out", type=Path, default=Path("02_汇报PPT.pptx"))
    ppt.add_argument("--author", default="CHEN QIU ELVIS ENRIQUE (陈昌发)")
    ppt.add_argument("--student-id", default="软工2401班 · Student ID: I202320150")

    pkg = subparsers.add_parser(
        "package", parents=[common], help="build the submission zip"
    )
    pkg.add_argument("--report", type=Path, required=True)
    pkg.add_argument("--slides", type=Path, required=True)
    pkg.add_argument("--out-dir", type=Path, default=Path("dist"))
    pkg.add_argument("--class-name", default="CLASS")
    pkg.add_argument("--student-id", "--id", dest="student_id", default="ID")
    pkg.add_argument("--name", default="NAME")
    pkg.add_argument(
        "--lean",
        action="store_true",
        help="code only: exclude runs/, reports/ and weights from the archive",
    )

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

        if args.command == "analyze-errors":
            result = analyze_errors.run(args.run, n=args.n)
            print(json.dumps(result, indent=2, default=str))
            return 0

        if args.command == "compare":
            result = compare.run(args.runs, out=args.out)
            print(json.dumps(result["delta_macro_f1"], indent=2, default=str))
            return 0

        if args.command == "report-assets":
            result = report_assets.run(args.run, comparison=args.comparison)
            print(json.dumps(result, indent=2, default=str))
            return 0

        if args.command == "build-report":
            result = build_documents.report(
                args.run, args.out, author=args.author, student_id=args.student_id
            )
            print(json.dumps(result, indent=2))
            return 0

        if args.command == "build-slides":
            result = build_documents.slides(
                args.run, args.out, author=args.author, student_id=args.student_id
            )
            print(json.dumps(result, indent=2))
            return 0

        if args.command == "package":
            result = package.run(
                report=args.report,
                slides=args.slides,
                out_dir=args.out_dir,
                class_name=args.class_name,
                student_id=args.student_id,
                name=args.name,
                lean=args.lean,
            )
            print(json.dumps(result, indent=2))
            return 0

    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 2
