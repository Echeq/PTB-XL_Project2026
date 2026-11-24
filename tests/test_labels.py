"""Label construction is the highest-risk piece of the project; test it hard."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ptbxl_ecg.domain.labels import (
    LABELS,
    LABEL_INDEX,
    LabelMappingError,
    build_label_frame,
    build_targets,
    parse_scp_codes,
    superclass_map,
)


@pytest.fixture()
def statements() -> pd.DataFrame:
    """Minimal stand-in for scp_statements.csv (index = SCP code)."""
    return pd.DataFrame(
        {
            "diagnostic": [1.0, 1.0, 1.0, 0.0, 1.0],
            "diagnostic_class": ["NORM", "MI", "MI", None, "STTC"],
            "description": ["normal", "infarction", "anterior", "rhythm", "st-t"],
        },
        index=["NORM", "IMI", "ASMI", "SR", "NST_"],
    )


@pytest.fixture()
def metadata() -> pd.DataFrame:
    rows = [
        # ecg_id, patient_id, fold, codes
        (1, 100, 1, "{'NORM': 100.0, 'SR': 0.0}"),
        (2, 101, 2, "{'IMI': 80.0, 'ASMI': 60.0, 'SR': 0.0}"),  # two codes -> one label
        (3, 102, 9, "{'NST_': 90.0, 'IMI': 50.0}"),  # multi-label
        (4, 103, 10, "{'SR': 100.0}"),  # no diagnostic superclass
        (5, 104, 1, "{'XYZ': 100.0}"),  # unknown code
        (6, 105, 2, "{'NORM': 100.0}"),
    ]
    return pd.DataFrame(
        {
            "patient_id": [r[1] for r in rows],
            "strat_fold": [r[2] for r in rows],
            "filename_lr": [f"records100/00000/{r[0]:05d}_lr" for r in rows],
            "scp_codes": [r[3] for r in rows],
            "age": [50] * len(rows),
            "sex": [0] * len(rows),
            "report": ["synthetic"] * len(rows),
        },
        index=pd.Index([r[0] for r in rows], name="ecg_id"),
    )


def test_label_order_is_canonical() -> None:
    assert LABELS == ("NORM", "MI", "STTC", "CD", "HYP")
    assert LABEL_INDEX["NORM"] == 0
    assert LABEL_INDEX["HYP"] == 4


def test_parse_scp_codes_accepts_str_and_dict() -> None:
    assert parse_scp_codes("{'NORM': 100.0, 'SR': 0.0}") == {"NORM": 100.0, "SR": 0.0}
    assert parse_scp_codes({"NORM": 100}) == {"NORM": 100.0}
    assert parse_scp_codes("") == {}


def test_two_codes_same_superclass_are_binary(statements: pd.DataFrame) -> None:
    mapping = superclass_map(statements)
    target = build_targets({"IMI": 80.0, "ASMI": 60.0}, mapping)
    assert target.shape == (5,)
    assert target[LABEL_INDEX["MI"]] == 1
    assert int(target.sum()) == 1, "two MI codes must not produce a count"


def test_non_diagnostic_and_unknown_codes_are_ignored(
    statements: pd.DataFrame,
) -> None:
    mapping = superclass_map(statements)
    assert int(build_targets({"SR": 100.0}, mapping).sum()) == 0
    assert int(build_targets({"XYZ": 100.0}, mapping).sum()) == 0


def test_superclass_map_rejects_unexpected_class() -> None:
    bad = pd.DataFrame(
        {"diagnostic": [1.0], "diagnostic_class": ["ARRHYTHMIA"]}, index=["AFIB"]
    )
    with pytest.raises(LabelMappingError):
        superclass_map(bad)


def test_build_label_frame(
    metadata: pd.DataFrame, statements: pd.DataFrame
) -> None:
    frame, report = build_label_frame(metadata, statements)

    assert list(frame.columns[:4]) == [
        "ecg_id",
        "patient_id",
        "strat_fold",
        "filename_lr",
    ]
    for label in LABELS:
        assert label in frame.columns

    by_id = frame.set_index("ecg_id")
    assert by_id.loc[1, "NORM"] == 1
    assert by_id.loc[2, "MI"] == 1
    assert by_id.loc[2, "n_labels"] == 1
    assert by_id.loc[3, ["STTC", "MI"]].tolist() == [1, 1]
    assert by_id.loc[3, "n_labels"] == 2
    assert by_id.loc[4, "has_diagnostic"] == False  # noqa: E712 - pandas bool
    assert by_id.loc[5, "has_diagnostic"] == False  # noqa: E712 - pandas bool
    assert by_id.loc[6, "NORM"] == 1

    assert report.n_records == len(metadata)
    assert report.n_with_diagnostic == 4
    assert report.n_without_diagnostic == 2
    assert report.unknown_codes["XYZ"] == 1
    assert report.unknown_codes.get("SR") is None
    assert report.non_diagnostic_codes["SR"] == 3
    assert frame[list(LABELS)].to_numpy().dtype == np.uint8
