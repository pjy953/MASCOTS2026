from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import section5_data  # noqa: E402


def test_main_denominator_keeps_valid_jobs_with_runtime_above_30_days() -> None:
    records = pd.DataFrame(
        {
            "status_group": ["success"],
            "requested_runtime_sec": [31 * 24 * 60 * 60 + 600],
            "actual_runtime_sec": [31 * 24 * 60 * 60],
            "allocation_size": [1],
            "system_capacity": [10],
            "submit_time": [pd.Timestamp("2026-01-01", tz="UTC")],
        }
    )

    denominator = section5_data.main_denominator(records)

    assert len(denominator) == 1
