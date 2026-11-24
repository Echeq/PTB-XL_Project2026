"""``check-data``: verify the PTB-XL tree before spending time on training."""

from __future__ import annotations

import json
from pathlib import Path

from ..core.config import Config
from ..core.logging import setup_logging
from ..core.paths import ProjectPaths
from ..data.metadata import (
    dataset_fingerprint,
    load_metadata,
    record_hea_path,
)

log = setup_logging()


def run(cfg: Config, sample: int | None = None) -> dict[str, object]:
    """Return a machine-readable report about the dataset on disk."""
    paths = ProjectPaths.from_config(cfg)
    root = paths.data_raw

    if not root.is_dir():
        return {"ok": False, "error": f"data root not found: {root}"}

    metadata = load_metadata(root)
    records_dir = root / "records100"
    n_hea_on_disk = sum(1 for _ in records_dir.rglob("*.hea")) if records_dir.is_dir() else 0

    rows = metadata if sample is None else metadata.head(sample)
    missing = [
        str(filename)
        for filename in rows["filename_lr"]
        if not record_hea_path(root, filename).is_file()
    ]

    report = {
        "ok": not missing and n_hea_on_disk > 0,
        "data_root": str(root),
        "n_records_csv": int(len(metadata)),
        "n_patients_csv": int(metadata["patient_id"].nunique()),
        "n_hea_on_disk": n_hea_on_disk,
        "checked_records": int(len(rows)),
        "missing_headers": missing[:20],
        "n_missing_headers": len(missing),
        "fingerprint": dataset_fingerprint(root),
        "records500_present": (root / "records500").is_dir(),
    }

    out = paths.data_processed / "data_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("data check written to %s", out)
    return report
