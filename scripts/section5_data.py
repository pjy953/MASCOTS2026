from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data" / "full-range"

MAX_RUNTIME_SEC = 30 * 24 * 60 * 60
WINDOW_LABELS = ("early", "middle", "late")

REPRESENTATIVE_QUEUE_SCOPE = {
    "alcf_intrepid": "prod-short",
    "alcf_mira": "prod-short",
    "alcf_theta": "default",
    "alcf_polaris": "small",
    "alcf_aurora": "tiny",
    "lanl_cm5": "production",
    "lanl_trinity": "standard",
}

EXCLUDED_QUEUE_SCOPE_NAMES = {
    "lanl_cm5": frozenset(
        {
            "development",
            "development~",
            "scavenge_development",
            "developer",
            "dev_long",
        }
    ),
}

DISPLAY_NAMES = {
    "alcf_intrepid": "ALCF-Intrepid",
    "alcf_mira": "ALCF-Mira",
    "alcf_theta": "ALCF-Theta",
    "alcf_polaris": "ALCF-Polaris",
    "alcf_aurora": "ALCF-Aurora",
    "lanl_cm5": "LANL-CM5",
    "lanl_o2k": "LANL-O2K",
    "lanl_mustang": "LANL-Mustang",
    "lanl_trinity": "LANL-Trinity",
}

SYSTEM_CAPACITY = {
    "alcf_intrepid": 40960,
    "alcf_mira": 49152,
    "alcf_theta": 4392,
    "alcf_polaris": 560,
    "alcf_aurora": 10624,
    "lanl_cm5": 1024,
    "lanl_o2k": 16,
    "lanl_mustang": 1600,
    "lanl_trinity": 9408,
}

CORES_PER_NODE = {
    "lanl_cm5": 1,
    "lanl_o2k": 128,
}

OVERLAP_PAIRS = [
    ("ALCF", "alcf_intrepid", "alcf_mira", "2013-04-01", "2015-01-01"),
    ("ALCF", "alcf_mira", "alcf_theta", "2017-07-01", "2021-01-01"),
    ("ALCF", "alcf_theta", "alcf_polaris", "2022-08-01", "2025-01-01"),
    ("ALCF", "alcf_polaris", "alcf_aurora", "2025-01-01", "2026-03-17"),
    ("LANL", "lanl_mustang", "lanl_trinity", "2016-02-01", "2016-05-01"),
]

CROSS_FACILITY_OVERLAP_PAIRS = [
    ("alcf_intrepid", "lanl_mustang"),
    ("alcf_mira", "lanl_mustang"),
    ("alcf_mira", "lanl_trinity"),
]


def _short_name(dataset_id: str) -> str:
    return DISPLAY_NAMES.get(dataset_id, dataset_id).replace("ALCF-", "").replace("LANL-", "")


def _facility_group(dataset_id: str) -> str:
    return "alcf" if dataset_id.startswith("alcf_") else "lanl"


def _coerce_numeric(values: Any) -> pd.Series:
    return pd.to_numeric(pd.Series(values), errors="coerce")


def _optional_series(raw: pd.DataFrame, column: str) -> pd.Series:
    return raw[column] if column in raw.columns else pd.Series(pd.NA, index=raw.index)


def _combine_first(frame: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    candidates = [_coerce_numeric(frame[column]) for column in columns if column in frame.columns]
    if not candidates:
        return pd.Series(np.nan, index=frame.index, dtype="float64")
    return pd.concat(candidates, axis=1).bfill(axis=1).iloc[:, 0]


def _manifest_datasets() -> list[dict[str, Any]]:
    manifest_path = DATA_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for dataset_id in manifest["dataset_order"]:
        item = manifest["datasets"][dataset_id]
        local_path = Path(item["local_path"])
        queue_source_path = Path(item["queue_source_path"]) if item.get("queue_source_path") else None
        rows.append(
            {
                "dataset_id": dataset_id,
                "path": local_path if local_path.is_absolute() else REPO_ROOT / local_path,
                "display_name": DISPLAY_NAMES.get(dataset_id, dataset_id),
                "facility_group": _facility_group(dataset_id),
                "system_capacity": SYSTEM_CAPACITY[dataset_id],
                "queue_source_path": (
                    queue_source_path
                    if queue_source_path is None or queue_source_path.is_absolute()
                    else REPO_ROOT / queue_source_path
                ),
            }
        )
    return rows


def _base_record_frame(
    dataset_id: str,
    display_name: str,
    row_count: int,
    *,
    facility_group: str | None = None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dataset_id": dataset_id,
            "display_name": display_name,
            "short_name": _short_name(dataset_id),
            "facility_group": facility_group or _facility_group(dataset_id),
            "system_capacity": float(SYSTEM_CAPACITY[dataset_id]),
            "queue_name": pd.Series(pd.NA, index=range(row_count), dtype="string"),
        },
        index=range(row_count),
    )


def _read_alcf_dataset(config: dict[str, Any]) -> pd.DataFrame:
    dataset_id = str(config["dataset_id"])
    usecols = {
        "QUEUED_TIMESTAMP",
        "QUEUE_NAME",
        "WALLTIME_SECONDS",
        "RUNTIME_SECONDS",
        "NODES_USED",
        "NODES_REQUESTED",
        "EXIT_CODE",
        "EXIT_STATUS",
        "USERNAME_GENID",
    }
    raw = pd.read_csv(config["path"], usecols=lambda column: column in usecols, low_memory=False)
    frame = _base_record_frame(dataset_id, str(config["display_name"]), len(raw))
    frame["submit_time"] = pd.to_datetime(_optional_series(raw, "QUEUED_TIMESTAMP"), errors="coerce", utc=True)
    frame["queue_name"] = _optional_series(raw, "QUEUE_NAME").astype("string").str.strip()
    frame["requested_runtime_sec"] = _coerce_numeric(_optional_series(raw, "WALLTIME_SECONDS"))
    frame["actual_runtime_sec"] = _coerce_numeric(_optional_series(raw, "RUNTIME_SECONDS"))
    frame["allocation_size"] = _combine_first(raw, ["NODES_USED", "NODES_REQUESTED"])
    exit_code = _coerce_numeric(_optional_series(raw, "EXIT_CODE"))
    exit_status = _coerce_numeric(_optional_series(raw, "EXIT_STATUS"))
    success = exit_code.eq(0) if exit_code.notna().any() else exit_status.eq(0)
    frame["status_group"] = np.where(success, "success", "non_success")
    frame["user_id"] = _optional_series(raw, "USERNAME_GENID").astype("string")
    return frame


def _clean_queue_series(values: Any, index: pd.Index) -> pd.Series:
    if values is None:
        return pd.Series(pd.NA, index=index, dtype="string")
    series = pd.Series(values, index=index).astype("string").str.strip()
    missing_tokens = {"", "-1", "nan", "none", "null", "<na>"}
    return series.mask(series.str.lower().isin(missing_tokens))


def _normalize_required_class(values: Any, index: pd.Index) -> pd.Series:
    series = pd.Series(values, index=index).astype("string").str.strip()
    series = series.str.removeprefix("[").str.removesuffix("]")
    series = series.str.split(":", n=1).str[0].str.strip().str.lower()
    return _clean_queue_series(series, index)


def _trinity_queue_merge_key(raw: pd.DataFrame, *, formatted: bool) -> pd.DataFrame:
    if formatted:
        return pd.DataFrame(
            {
                "user_ID": _optional_series(raw, "user_ID"),
                "group_ID": _optional_series(raw, "group_ID"),
                "submit_time": pd.to_datetime(_optional_series(raw, "submit_time"), errors="coerce", utc=True),
                "start_time": pd.to_datetime(_optional_series(raw, "start_time"), errors="coerce", utc=True),
                "end_time": pd.to_datetime(_optional_series(raw, "end_time"), errors="coerce", utc=True),
                "wallclock_sec": pd.to_timedelta(_optional_series(raw, "wallclock_limit"), errors="coerce").dt.total_seconds(),
                "node_count": _coerce_numeric(_optional_series(raw, "node_count")),
                "tasks_requested": _coerce_numeric(_optional_series(raw, "tasks_requested")),
            }
        )

    start_column = "start_date" if "start_date" in raw.columns else "start_time"
    return pd.DataFrame(
        {
            "user_ID": _optional_series(raw, "user_name"),
            "group_ID": _optional_series(raw, "group_name"),
            "submit_time": pd.to_datetime(_optional_series(raw, "submission_time"), errors="coerce", utc=True),
            "start_time": pd.to_datetime(_optional_series(raw, start_column), errors="coerce", utc=True),
            "end_time": pd.to_datetime(_optional_series(raw, "end_date"), errors="coerce", utc=True),
            "wallclock_sec": pd.to_timedelta(_optional_series(raw, "wallclock_limit"), errors="coerce").dt.total_seconds(),
            "node_count": _coerce_numeric(_optional_series(raw, "nodes_requested")),
            "tasks_requested": _coerce_numeric(_optional_series(raw, "tasks_requested")),
        }
    )


def _trinity_required_class_from_raw(formatted: pd.DataFrame, raw_path: Path | None) -> pd.Series:
    if raw_path is None or not raw_path.exists():
        return pd.Series(pd.NA, index=formatted.index, dtype="string")

    usecols = {
        "user_name",
        "group_name",
        "submission_time",
        "start_date",
        "start_time",
        "end_date",
        "wallclock_limit",
        "nodes_requested",
        "tasks_requested",
        "required_class",
    }
    raw = pd.read_csv(raw_path, usecols=lambda column: column in usecols, low_memory=False)
    raw_key = _trinity_queue_merge_key(raw, formatted=False)
    raw_key["queue_name"] = _normalize_required_class(_optional_series(raw, "required_class"), raw.index)
    key_columns = [column for column in raw_key.columns if column != "queue_name"]

    class_counts = raw_key.groupby(key_columns, dropna=False)["queue_name"].nunique()
    if class_counts.gt(1).any():
        raise ValueError("Trinity raw required_class is ambiguous for at least one formatted job key")

    queue_by_key = raw_key.drop_duplicates(key_columns)
    formatted_key = _trinity_queue_merge_key(formatted, formatted=True)
    merged = formatted_key.merge(queue_by_key, on=key_columns, how="left", validate="many_to_one")
    if len(merged) != len(formatted):
        raise ValueError("Trinity required_class merge changed the formatted job count")
    if merged["queue_name"].isna().any():
        missing = int(merged["queue_name"].isna().sum())
        raise ValueError(f"Trinity required_class merge left {missing} formatted jobs without a queue")
    return pd.Series(merged["queue_name"].to_numpy(), index=formatted.index, dtype="string")


def _read_atlas_dataset(config: dict[str, Any]) -> pd.DataFrame:
    dataset_id = str(config["dataset_id"])
    usecols = {
        "user_ID",
        "group_ID",
        "submit_time",
        "start_time",
        "end_time",
        "wallclock_limit",
        "job_status",
        "node_count",
        "tasks_requested",
    }
    raw = pd.read_csv(config["path"], usecols=lambda column: column in usecols, low_memory=False)
    frame = _base_record_frame(dataset_id, str(config["display_name"]), len(raw))
    frame["submit_time"] = pd.to_datetime(_optional_series(raw, "submit_time"), errors="coerce", utc=True)
    start_time = pd.to_datetime(_optional_series(raw, "start_time"), errors="coerce", utc=True)
    end_time = pd.to_datetime(_optional_series(raw, "end_time"), errors="coerce", utc=True)
    frame["requested_runtime_sec"] = pd.to_timedelta(_optional_series(raw, "wallclock_limit"), errors="coerce").dt.total_seconds()
    frame["actual_runtime_sec"] = (end_time - start_time).dt.total_seconds()
    frame["allocation_size"] = _coerce_numeric(_optional_series(raw, "node_count"))
    status = _optional_series(raw, "job_status").astype("string").str.upper()
    frame["status_group"] = np.where(status.eq("JOBEND" if dataset_id == "lanl_trinity" else "COMPLETED"), "success", "non_success")
    frame["user_id"] = _optional_series(raw, "user_ID").astype("string")
    if dataset_id == "lanl_trinity":
        frame["queue_name"] = _trinity_required_class_from_raw(raw, config.get("queue_source_path"))
    return frame


def _read_swf_dataset(config: dict[str, Any]) -> pd.DataFrame:
    dataset_id = str(config["dataset_id"])
    unix_start_time: int | None = None
    queue_map: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    cores_per_node = float(CORES_PER_NODE.get(dataset_id, 1))
    with gzip.open(config["path"], "rt", errors="ignore") as handle:
        for line in handle:
            if line.startswith("; UnixStartTime:"):
                unix_start_time = int(line.split(":", 1)[1].strip())
                continue
            if line.startswith("; Queue:"):
                queue_parts = line[1:].strip().split(None, 2)
                if len(queue_parts) >= 2:
                    queue_map[queue_parts[1]] = queue_parts[2].strip() if len(queue_parts) >= 3 else queue_parts[1]
                continue
            if line.startswith(";") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 18 or unix_start_time is None:
                continue
            try:
                submit_offset = int(parts[1])
                actual_runtime_sec = float(parts[3])
                allocated_processors = float(parts[4])
                requested_processors = float(parts[7])
                requested_runtime_sec = float(parts[8])
            except ValueError:
                continue
            queue_number = parts[14] if len(parts) > 14 else "-1"
            queue_name = queue_map.get(queue_number, queue_number)
            allocation_processors = requested_processors if requested_processors > 0 else allocated_processors
            allocation_size = allocation_processors / cores_per_node if cores_per_node > 0 else allocation_processors
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "display_name": str(config["display_name"]),
                    "short_name": _short_name(dataset_id),
                    "facility_group": str(config["facility_group"]),
                    "system_capacity": float(config["system_capacity"]),
                    "queue_name": pd.NA if queue_number == "-1" else queue_name,
                    "submit_time": pd.Timestamp(unix_start_time + submit_offset, unit="s", tz="UTC"),
                    "requested_runtime_sec": requested_runtime_sec,
                    "actual_runtime_sec": actual_runtime_sec,
                    "allocation_size": allocation_size,
                    "status_group": "success" if str(parts[10]) == "1" else "non_success",
                    "user_id": str(parts[11]),
                }
            )
    return pd.DataFrame(rows)


def load_dataset_records(config: dict[str, Any]) -> pd.DataFrame:
    dataset_id = str(config["dataset_id"])
    if dataset_id.startswith("alcf_"):
        return _read_alcf_dataset(config)
    if dataset_id in {"lanl_cm5", "lanl_o2k"}:
        return _read_swf_dataset(config)
    return _read_atlas_dataset(config)


def load_all_records() -> pd.DataFrame:
    frames = [load_dataset_records(config) for config in _manifest_datasets()]
    return pd.concat(frames, ignore_index=True)


def _queue_selection_candidates(dataset_id: str, queues: pd.Series) -> pd.Series:
    excluded = EXCLUDED_QUEUE_SCOPE_NAMES.get(dataset_id, frozenset())
    return queues if not excluded else queues.loc[~queues.isin(excluded)]


def apply_representative_queue_scope(records: pd.DataFrame) -> pd.DataFrame:
    working = records.copy()
    if "queue_name" not in working.columns:
        working["queue_name"] = pd.Series(pd.NA, index=working.index, dtype="string")

    scoped_groups: list[pd.DataFrame] = []
    for dataset_id, group in working.groupby("dataset_id", sort=False):
        group = group.copy()
        cleaned_queue = _clean_queue_series(group["queue_name"], group.index)
        group["queue_name"] = cleaned_queue
        candidates = _queue_selection_candidates(str(dataset_id), cleaned_queue.dropna())
        if candidates.empty:
            scoped_groups.append(group)
            continue

        counts = candidates.value_counts(sort=False).rename_axis("queue").reset_index(name="job_count")
        counts["queue_sort"] = counts["queue"].astype("string")
        counts = counts.sort_values(["job_count", "queue_sort"], ascending=[False, True], kind="mergesort")
        selected_queue = REPRESENTATIVE_QUEUE_SCOPE.get(str(dataset_id))
        if selected_queue is None or not candidates.eq(selected_queue).any():
            selected_queue = str(counts.iloc[0]["queue"])
        scoped_groups.append(group[cleaned_queue.eq(selected_queue)].copy())

    return pd.concat(scoped_groups, ignore_index=True) if scoped_groups else working.iloc[0:0].copy()


def _pre_capacity_mask(records: pd.DataFrame) -> pd.Series:
    return (
        records["status_group"].eq("success")
        & _coerce_numeric(records["requested_runtime_sec"]).gt(0)
        & _coerce_numeric(records["actual_runtime_sec"]).gt(0)
        & _coerce_numeric(records["allocation_size"]).gt(0)
        & _coerce_numeric(records["actual_runtime_sec"]).le(MAX_RUNTIME_SEC)
        & records["submit_time"].notna()
    )


def main_denominator(records: pd.DataFrame) -> pd.DataFrame:
    frame = records.copy()
    pre_capacity = _pre_capacity_mask(frame)
    over_capacity = _coerce_numeric(frame["allocation_size"]).gt(_coerce_numeric(frame["system_capacity"]))
    frame = frame.loc[pre_capacity & ~over_capacity].copy()
    frame["requested_runtime_sec"] = _coerce_numeric(frame["requested_runtime_sec"])
    frame["actual_runtime_sec"] = _coerce_numeric(frame["actual_runtime_sec"])
    frame["allocation_size"] = _coerce_numeric(frame["allocation_size"])
    frame["ratio"] = frame["requested_runtime_sec"] / frame["actual_runtime_sec"]
    return frame.reset_index(drop=True)


def _calendar_third_labels(
    submit_time: pd.Series,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.Series:
    times = pd.to_datetime(submit_time, errors="coerce", utc=True)
    result = pd.Series(pd.NA, index=times.index, dtype="string")
    valid = times.notna()
    if not valid.any():
        return result
    boundary_start = pd.Timestamp(start) if start is not None else times.loc[valid].min()
    boundary_end = pd.Timestamp(end) if end is not None else times.loc[valid].max()
    span = (boundary_end - boundary_start).total_seconds()
    if span <= 0:
        result.loc[valid] = "middle"
        return result
    position = (times.loc[valid] - boundary_start).dt.total_seconds() / span
    result.loc[valid & position.lt(1 / 3)] = "early"
    result.loc[valid & position.ge(1 / 3) & position.lt(2 / 3)] = "middle"
    result.loc[valid & position.ge(2 / 3)] = "late"
    return result


def _weighted_quantile(values: pd.Series, weights: pd.Series, quantile: float) -> float:
    value_array = _coerce_numeric(values).to_numpy(dtype=float)
    weight_array = _coerce_numeric(weights).to_numpy(dtype=float)
    valid = np.isfinite(value_array) & np.isfinite(weight_array) & (weight_array > 0)
    if not valid.any():
        return np.nan
    order = np.argsort(value_array[valid])
    sorted_values = value_array[valid][order]
    sorted_weights = weight_array[valid][order]
    cumulative = np.cumsum(sorted_weights)
    cutoff = quantile * cumulative[-1]
    return float(sorted_values[np.searchsorted(cumulative, cutoff, side="left")])


def _weighted_share(values: pd.Series, weights: pd.Series, threshold: float) -> float:
    value_array = _coerce_numeric(values).to_numpy(dtype=float)
    weight_array = _coerce_numeric(weights).to_numpy(dtype=float)
    valid = np.isfinite(value_array) & np.isfinite(weight_array) & (weight_array > 0)
    if not valid.any():
        return np.nan
    return float(weight_array[valid & (value_array >= threshold)].sum() / weight_array[valid].sum())


def _ratio_distribution_metrics(frame: pd.DataFrame, weight_column: str | None = None) -> dict[str, float]:
    if frame.empty:
        return {
            "median_ratio": np.nan,
            "p95_ratio": np.nan,
            "severe_tail_share": np.nan,
        }
    ratio = _coerce_numeric(frame["ratio"])
    if weight_column is not None and weight_column in frame.columns:
        weights = _coerce_numeric(frame[weight_column])
        return {
            "median_ratio": _weighted_quantile(ratio, weights, 0.50),
            "p95_ratio": _weighted_quantile(ratio, weights, 0.95),
            "severe_tail_share": _weighted_share(ratio, weights, 10),
        }
    return {
        "median_ratio": float(ratio.median()),
        "p95_ratio": float(ratio.quantile(0.95)),
        "severe_tail_share": float(ratio.ge(10).mean()),
    }
