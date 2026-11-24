"""``compare``: side-by-side test metrics for two or more evaluated runs."""

from __future__ import annotations

from pathlib import Path

from ..analysis.compare import compare_runs, comparison_summary
from ..core.logging import setup_logging
from ..reporting.tables import markdown_table

log = setup_logging()


def run(run_dirs: list[str | Path], out: str | Path | None = None) -> dict[str, object]:
    table = compare_runs(run_dirs)
    summary = comparison_summary(table)
    if out is not None:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False)
        out.with_suffix(".md").write_text(
            markdown_table(summary, floatfmt=".4f"), encoding="utf-8"
        )
    delta_macro: list[float] = []
    if "delta" in summary.columns:
        delta_macro = [
            float(value)
            for value in summary.loc[
                (summary["label"] == "macro") & (summary["metric"] == "f1"), "delta"
            ].tolist()
        ]
    return {
        "runs": [str(path) for path in run_dirs],
        "delta_macro_f1": delta_macro,
        "summary": summary.to_dict(orient="records"),
    }
