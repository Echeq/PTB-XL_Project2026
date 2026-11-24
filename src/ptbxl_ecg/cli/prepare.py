"""``prepare``: metadata -> labels -> splits -> statistics -> waveform cache."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.config import Config
from ..core.constants import LEADS
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths
from ..core.seeding import seed_everything
from ..data import stats
from ..data.cache import build_cache, load_split
from ..data.metadata import load_metadata, load_scp_statements
from ..domain.labels import build_label_frame, cooccurrence
from ..domain.splits import add_split, assert_no_leakage

log = setup_logging()


def run(cfg: Config, limit: int | None = None, skip_cache: bool = False) -> dict[str, object]:
    """Execute the data preparation stage and return a summary dict."""
    seed_everything(int(cfg.get("project.seed")))
    paths = ProjectPaths.from_config(cfg).ensure()

    log.info("reading metadata from %s", paths.data_raw)
    metadata = load_metadata(paths.data_raw)
    statements = load_scp_statements(paths.data_raw)
    log.info("metadata: %d records, %d scp statements", len(metadata), len(statements))

    labels, report = build_label_frame(metadata, statements)
    labels = add_split(labels)

    log.info(
        "labels built: %d with a diagnostic superclass, %d without (%.2f%%)",
        report.n_with_diagnostic,
        report.n_without_diagnostic,
        100.0 * report.n_without_diagnostic / max(report.n_records, 1),
    )
    if report.unknown_codes:
        log.warning(
            "%d SCP codes are absent from scp_statements.csv; top: %s",
            report.n_unknown_codes,
            dict(report.unknown_codes.most_common(5)),
        )
    log.info(
        "%d non-diagnostic code occurrences ignored (rhythm/form), top: %s",
        report.n_non_diagnostic_codes,
        dict(report.non_diagnostic_codes.most_common(5)),
    )

    if bool(cfg.get("data.exclude_without_diagnostic")) and report.n_without_diagnostic:
        labels = labels.loc[labels["has_diagnostic"]].reset_index(drop=True)
        log.info("excluded %d records without diagnostic statement", report.n_without_diagnostic)

    audit = assert_no_leakage(labels)
    log.info("split audit: %s", audit.as_dict())

    processed = paths.data_processed
    processed.mkdir(parents=True, exist_ok=True)
    labels_path = processed / "labels.csv"
    labels.to_csv(labels_path, index=False)
    log.info("wrote %s (%d rows)", labels_path, len(labels))

    report_payload = report.as_dict()
    report_payload["excluded_without_diagnostic"] = bool(
        cfg.get("data.exclude_without_diagnostic")
    )
    report_payload["split_audit"] = audit.as_dict()
    (processed / "label_build_report.json").write_text(
        json.dumps(report_payload, indent=2), encoding="utf-8"
    )

    summary = stats.build_all(
        labels, metadata, statements, processed / "stats"
    )
    log.info("dataset stats: %s", summary)

    counts, _ = cooccurrence(labels)
    log.info("label co-occurrence (counts):\n%s", counts)

    if skip_cache:
        log.info("--no-cache: skipping waveform cache")
        return {"labels": str(labels_path), "stats": summary, "cache": None}

    bandpass = cfg.get("data.bandpass")
    cache = build_cache(
        labels,
        paths.data_raw,
        processed,
        bandpass=tuple(bandpass) if bandpass else None,
        filter_order=int(cfg.get("data.filter_order")),
        sampling_rate=float(cfg.get("data.sampling_rate")),
        dtype=str(cfg.get("data.cache_dtype")),
        limit=limit,
        overwrite=True,
    )

    # Guard rail: the cache must describe the same records as labels.csv.
    x_train, y_train, meta_train = load_split(processed, "train")
    if x_train.shape[0] != len(meta_train):
        raise RuntimeError("cache/records mismatch after build")
    log.info(
        "train cache: X%s Y%s, labels per record mean=%.2f",
        x_train.shape,
        y_train.shape,
        float(np.asarray(y_train).sum(axis=1).mean()),
    )

    stats.build_all(
        labels,
        metadata,
        statements,
        processed / "stats",
        x_train=x_train,
        leads=LEADS,
    )

    return {
        "labels": str(labels_path),
        "stats": summary,
        "cache": cache.n_records,
        "elapsed_s": round(cache.elapsed_s, 1),
    }
