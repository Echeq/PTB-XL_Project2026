"""Constants that describe the dataset and the task.

These are physical facts about PTB-XL v1.0.3 at 100 Hz, not tunable knobs;
anything that can change between experiments belongs in the YAML config.
"""

from __future__ import annotations

SAMPLING_RATE_HZ: int = 100
DURATION_S: int = 10
SAMPLES_PER_RECORD: int = SAMPLING_RATE_HZ * DURATION_S  # 1000
N_LEADS: int = 12

# Lead order as written in the WFDB headers of PTB-XL records.
LEADS: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "AVR",
    "AVL",
    "AVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

# Official stratified folds: 1-8 train, 9 validation, 10 test.
TRAIN_FOLDS: frozenset[int] = frozenset(range(1, 9))
VAL_FOLD: int = 9
TEST_FOLD: int = 10
