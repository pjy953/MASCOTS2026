#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import section5_data


PAPER_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = PAPER_ROOT / "data" / "section5-transfer-inputs"
DEFAULT_RAW_OUTPUT_ROOT = PAPER_ROOT / "runs" / "section5-transfer"
RAW_OUTPUT_RUN_LABEL_FORMAT = "%Y%m%d-%H%M%S"

WARMUP_JOBS = 1000
MEASURED_JOBS = 5000
BLOCK_JOBS = WARMUP_JOBS + MEASURED_JOBS
MAX_BLOCKS_PER_SCOPE = 3
UNDERFULL_TEMPORAL_WARMUP_FRACTION = 0.20

TARGET_DATASET_IDS = ("alcf_theta", "alcf_polaris", "alcf_aurora", "lanl_cm5", "lanl_mustang", "lanl_trinity")
CAPACITY_FRACTIONS = {"100pct": 1.0, "50pct": 0.5, "25pct": 0.25}
WITHIN_DIRECTIONS = (
    ("early", "middle"),
    ("middle", "early"),
    ("middle", "late"),
    ("late", "middle"),
)
EXPERIMENT_SCOPE_FULL = "full"
EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP = "cross-facility-overlap"
EXPERIMENT_SCOPES = (EXPERIMENT_SCOPE_FULL, EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP)

WORKLOAD_COLUMNS = [
    "system",
    "system_display",
    "scenario",
    "run_id",
    "treatment",
    "target_block_id",
    "source_pattern_id",
    "job_id",
    "submit_ts",
    "run_seconds",
    "req_nodes",
    "trace_start_ts",
    "trace_wait_seconds",
    "requested_wall_seconds",
    "queue",
    "source_rm",
    "source_trace",
    "actual_runtime_sec",
    "time_limit_sec",
    "allocation_size",
    "sample_role",
    "sample_rank",
    "full_system_rank",
    "original_submit_time_sec",
    "native_ratio",
    "native_quantile",
    "transferred_ratio",
]


@dataclass(frozen=True)
class SourcePattern:
    source_pattern_id: str
    treatment: str
    source_dataset_id: str
    source_system: str
    source_scope: str
    frame: pd.DataFrame
    weight_column: str | None = None


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    treatment: str
    scenario: str
    target_block_id: str
    source_pattern_id: str
    capacity_label: str
    capacity_fraction: float
    effective_total_nodes: int
    baseline_run_id: str


def dataset_slug(dataset_id: str) -> str:
    return str(dataset_id).replace("alcf_", "").replace("lanl_", "")


def parse_target_dataset_ids(value: str) -> tuple[str, ...]:
    ids = tuple(item.strip() for item in str(value).split(",") if item.strip())
    if not ids:
        raise ValueError("target dataset id list must not be empty")
    return ids


def block_slices(total_jobs: int, *, block_jobs: int = BLOCK_JOBS, max_blocks: int = MAX_BLOCKS_PER_SCOPE) -> list[tuple[int, int]]:
    block_count = min(max_blocks, int(total_jobs) // block_jobs)
    if block_count <= 0:
        return []
    boundaries = np.rint(np.linspace(0, int(total_jobs), block_count + 1)).astype(int)
    slices: list[tuple[int, int]] = []
    for left, right in zip(boundaries[:-1], boundaries[1:]):
        segment_size = int(right - left)
        if segment_size < block_jobs:
            continue
        start = int(left + (segment_size - block_jobs) // 2)
        slices.append((start, start + block_jobs))
    return slices


def target_block_slices(total_jobs: int, *, block_family: str, target_dataset_id: str) -> list[tuple[int, int]]:
    if _uses_underfull_temporal_block(block_family=block_family, total_jobs=total_jobs):
        return [(0, int(total_jobs))] if int(total_jobs) > 0 else []
    return block_slices(total_jobs)


def _uses_underfull_temporal_block(*, block_family: str, total_jobs: int) -> bool:
    return block_family == "temporal" and 0 < int(total_jobs) < BLOCK_JOBS


def _warmup_jobs_for_target_block(block_jobs: int, *, block_family: str, target_dataset_id: str) -> int:
    if _uses_underfull_temporal_block(block_family=block_family, total_jobs=block_jobs):
        return min(max(0, int(round(block_jobs * UNDERFULL_TEMPORAL_WARMUP_FRACTION))), max(0, block_jobs - 1))
    return min(WARMUP_JOBS, block_jobs)


def select_target_blocks(
    scope: pd.DataFrame,
    *,
    block_family: str,
    target_dataset_id: str,
    target_system: str,
    scope_label: str,
    source_dataset_id: str = "",
    source_system: str = "",
) -> tuple[list[pd.DataFrame], pd.DataFrame]:
    ordered = scope.sort_values(["submit_time", "full_system_rank", "job_id"], kind="mergesort").reset_index(drop=True)
    slices = target_block_slices(len(ordered), block_family=block_family, target_dataset_id=target_dataset_id)
    blocks: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, object]] = []
    for index, (start, end) in enumerate(slices, start=1):
        block = ordered.iloc[start:end].copy().reset_index(drop=True)
        warmup_jobs = _warmup_jobs_for_target_block(
            len(block),
            block_family=block_family,
            target_dataset_id=target_dataset_id,
        )
        block_id = _target_block_id(block_family, target_system, scope_label, index, source_system=source_system)
        block["target_block_id"] = block_id
        block["block_family"] = block_family
        block["target_scope_label"] = scope_label
        block["source_dataset_id"] = source_dataset_id
        block["source_system"] = source_system
        block["sample_rank"] = np.arange(len(block), dtype=int)
        block["sample_role"] = np.where(block["sample_rank"].lt(warmup_jobs), "warmup", "measured")
        block["target_scope_rank"] = np.arange(start, end, dtype=int)
        original_submit_time = pd.to_datetime(block["submit_time"], errors="coerce", utc=True)
        if "submit_time_sec" in block.columns:
            original_submit_time_sec = pd.to_numeric(block["submit_time_sec"], errors="coerce").round().astype("int64")
        else:
            original_submit_time_sec = (
                original_submit_time - original_submit_time.min()
            ).dt.total_seconds().round().astype("int64")
        origin_sec = int(original_submit_time_sec.iloc[0])
        block["original_submit_time"] = original_submit_time
        block["original_submit_time_sec"] = original_submit_time_sec
        block["submit_time_sec"] = original_submit_time_sec - origin_sec
        manifest_rows.append(
            {
                "target_block_id": block_id,
                "block_family": block_family,
                "target_dataset_id": target_dataset_id,
                "target_system": target_system,
                "source_dataset_id": source_dataset_id,
                "source_system": source_system,
                "scope_label": scope_label,
                "scope_jobs": int(len(ordered)),
                "block_index": index,
                "block_count": len(slices),
                "scope_start_rank": int(start),
                "scope_end_rank": int(end - 1),
                "warmup_jobs": int(block["sample_role"].eq("warmup").sum()),
                "measured_jobs": int(block["sample_role"].eq("measured").sum()),
                "submit_start": str(original_submit_time.min()),
                "submit_end": str(original_submit_time.max()),
            }
        )
        blocks.append(block)
    return blocks, pd.DataFrame(manifest_rows)


def source_ratios_at_quantiles(source: pd.DataFrame, quantiles: Iterable[float], *, weight_column: str | None = None) -> np.ndarray:
    quantile_array = np.clip(np.asarray(list(quantiles), dtype=float), 0.0, 1.0)
    ratios = pd.to_numeric(source["ratio"], errors="coerce").to_numpy(dtype=float)
    if weight_column is None or weight_column not in source.columns:
        sorted_values = np.sort(ratios[np.isfinite(ratios)])
        if len(sorted_values) == 0:
            raise ValueError("source ratio population is empty")
        indexes = np.ceil(quantile_array * len(sorted_values)).astype(int) - 1
        indexes = np.clip(indexes, 0, len(sorted_values) - 1)
        return sorted_values[indexes]

    weights = pd.to_numeric(source[weight_column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(ratios) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        raise ValueError("weighted source ratio population is empty")
    order = np.argsort(ratios[valid], kind="mergesort")
    sorted_values = ratios[valid][order]
    sorted_weights = weights[valid][order]
    cumulative = np.cumsum(sorted_weights)
    cutoffs = quantile_array * cumulative[-1]
    indexes = np.searchsorted(cumulative, cutoffs, side="left")
    indexes = np.clip(indexes, 0, len(sorted_values) - 1)
    return sorted_values[indexes]


def within_directional_block_counts(temporal_counts: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for system, counts in temporal_counts.items():
        row = {
            "early<-middle": int(counts.get("early", 0)),
            "middle<-early": int(counts.get("middle", 0)),
            "middle<-late": int(counts.get("middle", 0)),
            "late<-middle": int(counts.get("late", 0)),
        }
        row["total"] = sum(row.values())
        result[system] = row
    return result


def default_raw_output_run_label() -> str:
    return datetime.now().strftime(RAW_OUTPUT_RUN_LABEL_FORMAT)


def resolve_raw_output_root(
    *,
    raw_output_root: Path | str | None,
    raw_output_base: Path | str,
    raw_output_run_label: str | None = None,
) -> Path:
    if raw_output_root:
        return Path(raw_output_root).resolve()

    label = str(raw_output_run_label or default_raw_output_run_label()).strip()
    label_path = Path(label)
    if not label or label_path.is_absolute() or len(label_path.parts) != 1 or label in {".", ".."}:
        raise ValueError("raw output run label must be a single directory name")
    return (Path(raw_output_base) / label).resolve()


def write_artifacts(
    *,
    output_root: Path,
    raw_output_root: Path,
    target_blocks_by_id: dict[str, pd.DataFrame],
    source_patterns: dict[str, SourcePattern],
    run_specs: list[RunSpec],
    source_trace_label: str = DEFAULT_OUTPUT_ROOT.name,
    overwrite_raw_output_root: bool = False,
) -> pd.DataFrame:
    _remove_existing_generated_artifacts(output_root, raw_output_root, overwrite_raw_output_root=overwrite_raw_output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    for directory in [
        "manifests",
        "blocks/temporal",
        "blocks/overlap",
        "sources/temporal",
        "sources/overlap",
        "sources/cross_facility_overlap",
        "workloads",
    ]:
        (output_root / directory).mkdir(parents=True, exist_ok=True)

    _write_target_blocks(output_root, target_blocks_by_id)
    _write_source_patterns(output_root, source_patterns)

    rows: list[dict[str, object]] = []
    for spec in run_specs:
        target_block = target_blocks_by_id[spec.target_block_id]
        source_pattern = source_patterns.get(spec.source_pattern_id)
        workload = build_workload_for_run(target_block, source_pattern, spec, source_trace_label=source_trace_label)
        workload_dir = output_root / "workloads" / f"capacity-{spec.capacity_label}"
        workload_dir.mkdir(parents=True, exist_ok=True)
        workload_path = workload_dir / f"{spec.run_id}.csv.gz"
        workload.to_csv(workload_path, index=False, compression="gzip")
        output_dir = raw_output_root / f"capacity-{spec.capacity_label}" / spec.run_id
        rows.append(
            {
                "run_id": spec.run_id,
                "treatment": spec.treatment,
                "scenario": spec.scenario,
                "target_block_id": spec.target_block_id,
                "source_pattern_id": spec.source_pattern_id,
                "capacity_label": spec.capacity_label,
                "capacity_fraction": spec.capacity_fraction,
                "effective_total_nodes": spec.effective_total_nodes,
                "baseline_run_id": spec.baseline_run_id,
                "workload_file": str(workload_path),
                "output_dir": str(output_dir),
                "submitted_jobs": int(len(workload)),
                "submitted_warmup_jobs": int(workload["sample_role"].eq("warmup").sum()) if not workload.empty else 0,
                "submitted_measured_jobs": int(workload["sample_role"].eq("measured").sum()) if not workload.empty else 0,
            }
        )
    run_matrix = pd.DataFrame(rows)
    run_matrix.to_csv(output_root / "manifests" / "run_matrix.csv", index=False)
    return run_matrix


def _remove_existing_generated_artifacts(
    output_root: Path,
    raw_output_root: Path,
    *,
    overwrite_raw_output_root: bool = False,
) -> None:
    if raw_output_root.exists():
        capacity_paths = sorted(raw_output_root.glob("capacity-*"))
        if capacity_paths and not overwrite_raw_output_root:
            sample = ", ".join(str(path) for path in capacity_paths[:3])
            suffix = " ..." if len(capacity_paths) > 3 else ""
            raise FileExistsError(
                "raw output root already contains per-capacity output directories: "
                f"{sample}{suffix}. Use a new --raw-output-root or pass --overwrite-raw-output-root."
            )
        for path in capacity_paths:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    for directory in ["manifests", "blocks", "sources", "workloads"]:
        shutil.rmtree(output_root / directory, ignore_errors=True)


def build_workload_for_run(
    target_block: pd.DataFrame,
    source_pattern: SourcePattern | None,
    spec: RunSpec,
    *,
    source_trace_label: str = DEFAULT_OUTPUT_ROOT.name,
) -> pd.DataFrame:
    block = target_block.copy()
    block["allocation_size"] = pd.to_numeric(block["allocation_size"], errors="coerce")
    block = block[block["allocation_size"].le(spec.effective_total_nodes)].copy().reset_index(drop=True)
    block = block.sort_values(["submit_time_sec", "sample_rank", "job_id"], kind="mergesort").reset_index(drop=True)
    if block.empty:
        return pd.DataFrame(columns=WORKLOAD_COLUMNS)

    native_ratio = pd.to_numeric(block["ratio"], errors="coerce").to_numpy(dtype=float)
    native_quantile = _native_quantiles(native_ratio)
    actual = np.ceil(pd.to_numeric(block["actual_runtime_sec"], errors="coerce").to_numpy(dtype=float)).astype(int)
    if spec.scenario == "original":
        transferred_ratio = native_ratio
        released = np.ceil(pd.to_numeric(block["requested_runtime_sec"], errors="coerce").to_numpy(dtype=float)).astype(int)
        requested = np.maximum(actual, released)
    else:
        if source_pattern is None:
            raise ValueError(f"missing source pattern for replacement run {spec.run_id}")
        transferred_ratio = source_ratios_at_quantiles(
            source_pattern.frame,
            native_quantile,
            weight_column=source_pattern.weight_column,
        )
        requested = np.maximum(actual, np.ceil(actual * transferred_ratio).astype(int))

    workload = pd.DataFrame(
        {
            "system": block["system"].astype(str).to_numpy(),
            "system_display": block["system_display"].astype(str).to_numpy(),
            "scenario": spec.scenario,
            "run_id": spec.run_id,
            "treatment": spec.treatment,
            "target_block_id": spec.target_block_id,
            "source_pattern_id": spec.source_pattern_id,
            "job_id": block["job_id"].astype(str).to_numpy(),
            "submit_ts": pd.to_numeric(block["submit_time_sec"], errors="coerce").fillna(0).astype(int).to_numpy(),
            "run_seconds": actual,
            "req_nodes": np.ceil(block["allocation_size"]).astype(int).to_numpy(),
            "trace_start_ts": "",
            "trace_wait_seconds": "",
            "requested_wall_seconds": requested,
            "queue": "",
            "source_rm": "slurm",
            "source_trace": source_trace_label,
            "actual_runtime_sec": actual,
            "time_limit_sec": requested,
            "allocation_size": np.ceil(block["allocation_size"]).astype(int).to_numpy(),
            "sample_role": block["sample_role"].astype(str).to_numpy(),
            "sample_rank": pd.to_numeric(block["sample_rank"], errors="coerce").astype(int).to_numpy(),
            "full_system_rank": pd.to_numeric(block["full_system_rank"], errors="coerce").astype(int).to_numpy(),
            "original_submit_time_sec": pd.to_numeric(block["original_submit_time_sec"], errors="coerce").fillna(0).astype(int).to_numpy(),
            "native_ratio": native_ratio,
            "native_quantile": native_quantile,
            "transferred_ratio": transferred_ratio,
        }
    )
    return workload.loc[:, WORKLOAD_COLUMNS]


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    output_root = Path(args.output_root).resolve()
    raw_output_root = resolve_raw_output_root(
        raw_output_root=args.raw_output_root,
        raw_output_base=args.raw_output_base,
        raw_output_run_label=args.raw_output_run_label,
    )
    target_dataset_ids = parse_target_dataset_ids(args.target_dataset_ids)

    records, denominator = load_section5_denominator()
    population_check = build_population_check(denominator, target_dataset_ids=target_dataset_ids)

    target_blocks_by_id, target_manifest, temporal_block_ids, overlap_block_ids = build_target_blocks(
        denominator,
        target_dataset_ids=target_dataset_ids,
        experiment_scope=args.experiment_scope,
    )
    source_patterns, source_manifest = build_source_patterns(
        denominator,
        target_dataset_ids=target_dataset_ids,
        experiment_scope=args.experiment_scope,
    )
    run_specs = build_run_specs(
        target_blocks_by_id,
        temporal_block_ids,
        overlap_block_ids,
        source_patterns,
        target_dataset_ids=target_dataset_ids,
    )
    run_matrix = write_artifacts(
        output_root=output_root,
        raw_output_root=raw_output_root,
        target_blocks_by_id=target_blocks_by_id,
        source_patterns=source_patterns,
        run_specs=run_specs,
        source_trace_label=output_root.name,
        overwrite_raw_output_root=args.overwrite_raw_output_root,
    )

    manifest_dir = output_root / "manifests"
    population_check.to_csv(manifest_dir / "population_check.csv", index=False)
    build_scope_manifest(
        denominator,
        target_dataset_ids=target_dataset_ids,
        experiment_scope=args.experiment_scope,
    ).to_csv(
        manifest_dir / "scope_manifest.csv",
        index=False,
    )
    target_manifest.to_csv(manifest_dir / "target_block_manifest.csv", index=False)
    source_manifest.to_csv(manifest_dir / "source_pool_manifest.csv", index=False)
    build_request_ratio_pattern_summary(source_patterns).to_csv(manifest_dir / "request_ratio_pattern_summary.csv", index=False)
    write_config(output_root, raw_output_root, len(target_blocks_by_id), len(source_patterns), len(run_matrix), args.experiment_scope)
    print(f"wrote Section 5 transfer input artifacts to {output_root}", flush=True)
    print(f"raw Slurm output root: {raw_output_root}", flush=True)
    print(f"run matrix rows: {len(run_matrix)}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Section 5 requested-walltime transfer block and input artifacts.")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument(
        "--raw-output-root",
        default=None,
        help="Exact raw Slurm output root. If omitted, use --raw-output-base/--raw-output-run-label.",
    )
    parser.add_argument(
        "--raw-output-base",
        default=str(DEFAULT_RAW_OUTPUT_ROOT),
        help="Base directory for timestamped raw Slurm output roots when --raw-output-root is omitted.",
    )
    parser.add_argument(
        "--raw-output-run-label",
        default=None,
        help="Directory name under --raw-output-base. Defaults to the current timestamp.",
    )
    parser.add_argument(
        "--overwrite-raw-output-root",
        action="store_true",
        help="Delete existing capacity-* raw output directories under the selected raw output root before writing manifests.",
    )
    parser.add_argument("--target-dataset-ids", default=",".join(TARGET_DATASET_IDS))
    parser.add_argument(
        "--experiment-scope",
        choices=EXPERIMENT_SCOPES,
        default=EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP,
    )
    return parser


def load_section5_denominator() -> tuple[pd.DataFrame, pd.DataFrame]:
    records = section5_data.load_all_records()
    scoped = section5_data.apply_representative_queue_scope(records)
    scoped = scoped.copy()
    scoped["scope_record_rank"] = scoped.groupby("dataset_id", sort=False).cumcount()
    denominator = section5_data.main_denominator(scoped)
    denominator = denominator.sort_values(["dataset_id", "submit_time", "scope_record_rank"], kind="mergesort").reset_index(drop=True)
    denominator["system"] = denominator["dataset_id"].map(dataset_slug)
    denominator["system_display"] = denominator["short_name"].astype(str)
    denominator["full_system_rank"] = denominator.groupby("dataset_id", sort=False).cumcount()
    denominator["job_id"] = denominator["dataset_id"].astype(str) + "::" + denominator["full_system_rank"].astype(str)
    denominator["submit_time"] = pd.to_datetime(denominator["submit_time"], errors="coerce", utc=True)
    first_submit = denominator.groupby("dataset_id", sort=False)["submit_time"].transform("min")
    denominator["submit_time_sec"] = (denominator["submit_time"] - first_submit).dt.total_seconds().round().astype("int64")
    denominator["actual_runtime_sec"] = np.ceil(pd.to_numeric(denominator["actual_runtime_sec"], errors="coerce")).astype("int64")
    denominator["requested_runtime_sec"] = np.ceil(pd.to_numeric(denominator["requested_runtime_sec"], errors="coerce")).astype("int64")
    denominator["allocation_size"] = np.ceil(pd.to_numeric(denominator["allocation_size"], errors="coerce")).astype("int64")
    denominator["ratio"] = denominator["requested_runtime_sec"] / denominator["actual_runtime_sec"]
    trace_bounds = scoped.groupby("dataset_id", sort=False)["submit_time"].agg(["min", "max"])
    denominator["window_label"] = pd.NA
    for dataset_id, group_index in denominator.groupby("dataset_id", sort=False).groups.items():
        bounds = trace_bounds.loc[dataset_id]
        denominator.loc[group_index, "window_label"] = section5_data._calendar_third_labels(  # noqa: SLF001
            denominator.loc[group_index, "submit_time"],
            start=bounds["min"],
            end=bounds["max"],
        )
    return scoped, denominator


def build_population_check(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
) -> pd.DataFrame:
    actual_counts = denominator.groupby("dataset_id", sort=False).size().rename("actual_filtered_jobs")
    names = denominator.groupby("dataset_id", sort=False)["short_name"].first().rename("short_name")
    result = actual_counts.reset_index().merge(names.reset_index(), on="dataset_id", how="left")
    result["expected_filtered_jobs"] = result["actual_filtered_jobs"]
    result = result.loc[:, ["dataset_id", "short_name", "expected_filtered_jobs", "actual_filtered_jobs"]]
    result["matches_input_denominator"] = True
    result["section5_role"] = np.where(result["dataset_id"].isin(target_dataset_ids), "replay target + source", "source only")
    result.loc[result["dataset_id"].eq("lanl_o2k"), "section5_role"] = "excluded"
    return result


def build_target_blocks(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
    experiment_scope: str = EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[str, str], list[str]], dict[tuple[str, str], list[str]]]:
    if experiment_scope == EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP:
        return build_cross_facility_overlap_target_blocks(denominator, target_dataset_ids=target_dataset_ids)

    target_blocks: dict[str, pd.DataFrame] = {}
    manifest_frames: list[pd.DataFrame] = []
    temporal_block_ids: dict[tuple[str, str], list[str]] = {}
    overlap_block_ids: dict[tuple[str, str], list[str]] = {}

    for dataset_id in target_dataset_ids:
        system = dataset_slug(dataset_id)
        for window in section5_data.WINDOW_LABELS:
            scope = denominator[denominator["dataset_id"].eq(dataset_id) & denominator["window_label"].eq(window)].copy()
            blocks, manifest = select_target_blocks(
                scope,
                block_family="temporal",
                target_dataset_id=dataset_id,
                target_system=system,
                scope_label=window,
            )
            temporal_block_ids[(system, window)] = [str(block["target_block_id"].iloc[0]) for block in blocks]
            for block in blocks:
                target_blocks[str(block["target_block_id"].iloc[0])] = block
            if not manifest.empty:
                manifest_frames.append(manifest)

    for _facility, left_id, right_id, _start, _end in section5_data.OVERLAP_PAIRS:
        left, right, _overlap_start, _overlap_end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            if target_id not in target_dataset_ids:
                continue
            target_system = dataset_slug(target_id)
            source_system = dataset_slug(source_id)
            blocks, manifest = select_target_blocks(
                frames[target_id],
                block_family="overlap",
                target_dataset_id=target_id,
                target_system=target_system,
                scope_label=f"{source_system}_overlap",
                source_dataset_id=source_id,
                source_system=source_system,
            )
            overlap_block_ids[(target_system, source_system)] = [str(block["target_block_id"].iloc[0]) for block in blocks]
            for block in blocks:
                target_blocks[str(block["target_block_id"].iloc[0])] = block
            if not manifest.empty:
                manifest_frames.append(manifest)

    manifest = pd.concat(manifest_frames, ignore_index=True) if manifest_frames else pd.DataFrame()
    if not manifest.empty:
        manifest["block_file"] = manifest.apply(lambda row: _block_file_for_id(str(row["target_block_id"])), axis=1)
    return target_blocks, manifest, temporal_block_ids, overlap_block_ids


def build_cross_facility_overlap_target_blocks(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict[tuple[str, str], list[str]], dict[tuple[str, str], list[str]]]:
    target_blocks: dict[str, pd.DataFrame] = {}
    manifest_frames: list[pd.DataFrame] = []
    overlap_block_ids: dict[tuple[str, str], list[str]] = {}

    for left_id, right_id in section5_data.CROSS_FACILITY_OVERLAP_PAIRS:
        left, right, _start, _end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            if target_id not in target_dataset_ids:
                continue
            target_system = dataset_slug(target_id)
            source_system = dataset_slug(source_id)
            blocks, manifest = select_target_blocks(
                frames[target_id],
                block_family="overlap",
                target_dataset_id=target_id,
                target_system=target_system,
                scope_label=f"{source_system}_overlap",
                source_dataset_id=source_id,
                source_system=source_system,
            )
            overlap_block_ids[(target_system, source_system)] = [str(block["target_block_id"].iloc[0]) for block in blocks]
            for block in blocks:
                target_blocks[str(block["target_block_id"].iloc[0])] = block
            if not manifest.empty:
                manifest_frames.append(manifest)

    manifest = pd.concat(manifest_frames, ignore_index=True) if manifest_frames else pd.DataFrame()
    if not manifest.empty:
        manifest["block_file"] = manifest.apply(lambda row: _block_file_for_id(str(row["target_block_id"])), axis=1)
    return target_blocks, manifest, {}, overlap_block_ids


def build_source_patterns(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
    experiment_scope: str = EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP,
) -> tuple[dict[str, SourcePattern], pd.DataFrame]:
    if experiment_scope == EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP:
        return build_cross_facility_overlap_source_patterns(denominator, target_dataset_ids=target_dataset_ids)

    patterns: dict[str, SourcePattern] = {}

    for dataset_id in target_dataset_ids:
        system = dataset_slug(dataset_id)
        for window in section5_data.WINDOW_LABELS:
            frame = denominator[denominator["dataset_id"].eq(dataset_id) & denominator["window_label"].eq(window)].copy()
            if frame.empty:
                continue
            pattern_id = f"temporal__{system}__{window}"
            patterns[pattern_id] = SourcePattern(
                source_pattern_id=pattern_id,
                treatment="within_system",
                source_dataset_id=dataset_id,
                source_system=system,
                source_scope=window,
                frame=frame,
            )

    for _facility, left_id, right_id, _start, _end in section5_data.OVERLAP_PAIRS:
        left, right, start, end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            if target_id not in target_dataset_ids:
                continue
            target_system = dataset_slug(target_id)
            source_system = dataset_slug(source_id)
            frame = frames[source_id]
            if frame.empty:
                continue
            pattern_id = f"overlap__{target_system}_from_{source_system}"
            patterns[pattern_id] = SourcePattern(
                source_pattern_id=pattern_id,
                treatment="same_facility",
                source_dataset_id=source_id,
                source_system=source_system,
                source_scope=f"{start}_to_{end}",
                frame=frame,
            )

    manifest = pd.DataFrame([_source_manifest_row(pattern) for pattern in patterns.values()])
    return patterns, manifest


def build_cross_facility_overlap_source_patterns(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
) -> tuple[dict[str, SourcePattern], pd.DataFrame]:
    patterns: dict[str, SourcePattern] = {}

    for left_id, right_id in section5_data.CROSS_FACILITY_OVERLAP_PAIRS:
        left, right, start, end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            if target_id not in target_dataset_ids:
                continue
            target_frame = frames[target_id]
            source_frame = frames[source_id]
            if not block_slices(len(target_frame)) or source_frame.empty:
                continue
            target_system = dataset_slug(target_id)
            source_system = dataset_slug(source_id)
            pattern_id = f"overlap__{target_system}_from_{source_system}"
            patterns[pattern_id] = SourcePattern(
                source_pattern_id=pattern_id,
                treatment="cross_facility_overlap",
                source_dataset_id=source_id,
                source_system=source_system,
                source_scope=_format_overlap_scope(start, end),
                frame=source_frame,
            )

    manifest = pd.DataFrame([_source_manifest_row(pattern) for pattern in patterns.values()])
    return patterns, manifest


def build_run_specs(
    target_blocks_by_id: dict[str, pd.DataFrame],
    temporal_block_ids: dict[tuple[str, str], list[str]],
    overlap_block_ids: dict[tuple[str, str], list[str]],
    source_patterns: dict[str, SourcePattern],
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
) -> list[RunSpec]:
    specs: list[RunSpec] = []

    for target_block_id, block in target_blocks_by_id.items():
        for capacity_label, fraction in CAPACITY_FRACTIONS.items():
            specs.append(
                _run_spec(
                    treatment="original",
                    scenario="original",
                    target_block_id=target_block_id,
                    source_pattern_id="",
                    capacity_label=capacity_label,
                    capacity_fraction=fraction,
                    block=block,
                    baseline_run_id="",
                )
            )

    for system in [dataset_slug(dataset_id) for dataset_id in target_dataset_ids]:
        for target_period, source_period in WITHIN_DIRECTIONS:
            source_pattern_id = f"temporal__{system}__{source_period}"
            if source_pattern_id not in source_patterns:
                continue
            if source_patterns[source_pattern_id].frame.empty:
                continue
            for target_block_id in temporal_block_ids.get((system, target_period), []):
                block = target_blocks_by_id[target_block_id]
                for capacity_label, fraction in CAPACITY_FRACTIONS.items():
                    specs.append(
                        _run_spec(
                            treatment="within_system",
                            scenario="replacement",
                            target_block_id=target_block_id,
                            source_pattern_id=source_pattern_id,
                            capacity_label=capacity_label,
                            capacity_fraction=fraction,
                            block=block,
                            baseline_run_id=_original_run_id(target_block_id, capacity_label),
                        )
                    )

    for (target_system, source_system), block_ids in overlap_block_ids.items():
        source_pattern_id = f"overlap__{target_system}_from_{source_system}"
        source_pattern = source_patterns.get(source_pattern_id)
        if source_pattern is None:
            continue
        for target_block_id in block_ids:
            block = target_blocks_by_id[target_block_id]
            for capacity_label, fraction in CAPACITY_FRACTIONS.items():
                specs.append(
                    _run_spec(
                        treatment=source_pattern.treatment,
                        scenario="replacement",
                        target_block_id=target_block_id,
                        source_pattern_id=source_pattern_id,
                        capacity_label=capacity_label,
                        capacity_fraction=fraction,
                        block=block,
                        baseline_run_id=_original_run_id(target_block_id, capacity_label),
                    )
                )

    return specs


def build_scope_manifest(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
    experiment_scope: str = EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP,
) -> pd.DataFrame:
    if experiment_scope == EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP:
        return build_cross_facility_overlap_scope_manifest(denominator, target_dataset_ids=target_dataset_ids)

    rows: list[dict[str, object]] = []
    for dataset_id, system_group in denominator.groupby("dataset_id", sort=False):
        for window in section5_data.WINDOW_LABELS:
            eligible_jobs = int(system_group["window_label"].eq(window).sum()) if "window_label" in system_group else 0
            rows.append(
                {
                    "scope_type": "temporal",
                    "dataset_id": dataset_id,
                    "system": dataset_slug(str(dataset_id)),
                    "scope_label": window,
                    "eligible_jobs": eligible_jobs,
                    "target_blocks": len(
                        target_block_slices(
                            eligible_jobs,
                            block_family="temporal",
                            target_dataset_id=str(dataset_id),
                        )
                    )
                    if dataset_id in target_dataset_ids
                    else 0,
                }
            )
    for _facility, left_id, right_id, _start, _end in section5_data.OVERLAP_PAIRS:
        left, right, start, end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            target_jobs = int(len(frames[target_id]))
            source_jobs = int(len(frames[source_id]))
            rows.append(
                {
                    "scope_type": "overlap_direction",
                    "dataset_id": target_id,
                    "system": dataset_slug(target_id),
                    "source_dataset_id": source_id,
                    "source_system": dataset_slug(source_id),
                    "scope_label": _format_overlap_scope(start, end),
                    "eligible_jobs": target_jobs,
                    "source_eligible_jobs": source_jobs,
                    "target_blocks": len(block_slices(target_jobs)) if target_id in target_dataset_ids else 0,
                }
            )
    return pd.DataFrame(rows)


def build_cross_facility_overlap_scope_manifest(
    denominator: pd.DataFrame,
    *,
    target_dataset_ids: tuple[str, ...] = TARGET_DATASET_IDS,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for left_id, right_id in section5_data.CROSS_FACILITY_OVERLAP_PAIRS:
        left, right, start, end = overlap_frames(denominator, left_id, right_id)
        frames = {left_id: left, right_id: right}
        for target_id, source_id in ((left_id, right_id), (right_id, left_id)):
            target_jobs = int(len(frames[target_id]))
            source_jobs = int(len(frames[source_id]))
            rows.append(
                {
                    "scope_type": "cross_facility_overlap_direction",
                    "dataset_id": target_id,
                    "system": dataset_slug(target_id),
                    "source_dataset_id": source_id,
                    "source_system": dataset_slug(source_id),
                    "scope_label": _format_overlap_scope(start, end),
                    "eligible_jobs": target_jobs,
                    "source_eligible_jobs": source_jobs,
                    "target_blocks": len(block_slices(target_jobs)) if target_id in target_dataset_ids else 0,
                }
            )
    return pd.DataFrame(rows)


def build_request_ratio_pattern_summary(source_patterns: dict[str, SourcePattern]) -> pd.DataFrame:
    return pd.DataFrame([_ratio_summary_row(pattern) for pattern in source_patterns.values()])


def overlap_frames(
    denominator: pd.DataFrame,
    left_id: str,
    right_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    left_all = denominator[denominator["dataset_id"].eq(left_id)].copy()
    right_all = denominator[denominator["dataset_id"].eq(right_id)].copy()
    if left_all.empty or right_all.empty:
        empty = denominator.iloc[0:0].copy()
        return empty, empty, pd.NaT, pd.NaT
    start = max(left_all["submit_time"].min(), right_all["submit_time"].min())
    end = min(left_all["submit_time"].max(), right_all["submit_time"].max())
    if pd.isna(start) or pd.isna(end) or start >= end:
        empty = denominator.iloc[0:0].copy()
        return empty, empty, pd.Timestamp(start), pd.Timestamp(end)
    left = subset_timestamp_interval(denominator, left_id, start, end)
    right = subset_timestamp_interval(denominator, right_id, start, end)
    return left, right, pd.Timestamp(start), pd.Timestamp(end)


def cross_facility_overlap_frames(
    denominator: pd.DataFrame,
    left_id: str,
    right_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    return overlap_frames(denominator, left_id, right_id)


def subset_timestamp_interval(frame: pd.DataFrame, dataset_id: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return frame[
        frame["dataset_id"].eq(dataset_id)
        & frame["submit_time"].ge(start)
        & frame["submit_time"].lt(end)
    ].copy()


def subset_interval(frame: pd.DataFrame, dataset_id: str, start: str, end: str) -> pd.DataFrame:
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC")
    return frame[
        frame["dataset_id"].eq(dataset_id)
        & frame["submit_time"].ge(start_ts)
        & frame["submit_time"].lt(end_ts)
    ].copy()


def _format_overlap_scope(start: pd.Timestamp, end: pd.Timestamp) -> str:
    if pd.isna(start) or pd.isna(end):
        return "empty"
    return f"{start.isoformat()}_to_{end.isoformat()}"


def write_config(
    output_root: Path,
    raw_output_root: Path,
    target_block_count: int,
    source_pattern_count: int,
    run_count: int,
    experiment_scope: str = EXPERIMENT_SCOPE_CROSS_FACILITY_OVERLAP,
) -> None:
    config = pd.DataFrame(
        [
            {
                "output_root": str(output_root),
                "raw_output_root": str(raw_output_root),
                "experiment_scope": experiment_scope,
                "warmup_jobs": WARMUP_JOBS,
                "measured_jobs": MEASURED_JOBS,
                "block_jobs": BLOCK_JOBS,
                "max_blocks_per_scope": MAX_BLOCKS_PER_SCOPE,
                "target_blocks": target_block_count,
                "source_patterns": source_pattern_count,
                "run_matrix_rows": run_count,
            }
        ]
    )
    config.to_csv(output_root / "manifests" / "config.csv", index=False)


def _target_block_id(block_family: str, target_system: str, scope_label: str, index: int, *, source_system: str = "") -> str:
    if block_family == "overlap":
        return f"overlap__{target_system}_from_{source_system}__b{index:02d}"
    return f"temporal__{target_system}__{scope_label}__b{index:02d}"


def _block_file_for_id(target_block_id: str) -> str:
    family = "overlap" if target_block_id.startswith("overlap__") else "temporal"
    return f"blocks/{family}/{target_block_id}.csv.gz"


def _write_target_blocks(output_root: Path, target_blocks_by_id: dict[str, pd.DataFrame]) -> None:
    for target_block_id, block in target_blocks_by_id.items():
        path = output_root / _block_file_for_id(target_block_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        block.to_csv(path, index=False, compression="gzip")


def _write_source_patterns(output_root: Path, source_patterns: dict[str, SourcePattern]) -> None:
    for pattern in source_patterns.values():
        if pattern.treatment == "within_system":
            directory = "sources/temporal"
        elif pattern.treatment == "same_facility":
            directory = "sources/overlap"
        elif pattern.treatment == "cross_facility_overlap":
            directory = "sources/cross_facility_overlap"
        else:
            raise ValueError(f"unsupported source pattern treatment: {pattern.treatment}")
        path = output_root / directory / f"{pattern.source_pattern_id}.csv.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        pattern.frame.to_csv(path, index=False, compression="gzip")


def _source_manifest_row(pattern: SourcePattern) -> dict[str, object]:
    return {
        "source_pattern_id": pattern.source_pattern_id,
        "treatment": pattern.treatment,
        "source_dataset_id": pattern.source_dataset_id,
        "source_system": pattern.source_system,
        "source_scope": pattern.source_scope,
        "eligible_jobs": int(len(pattern.frame)),
        "weighting": "system-balanced" if pattern.weight_column else "unweighted",
        "weight_column": pattern.weight_column or "",
        "source_file": _source_file_for_pattern(pattern),
    }


def _source_file_for_pattern(pattern: SourcePattern) -> str:
    if pattern.treatment == "within_system":
        directory = "sources/temporal"
    elif pattern.treatment == "same_facility":
        directory = "sources/overlap"
    elif pattern.treatment == "cross_facility_overlap":
        directory = "sources/cross_facility_overlap"
    else:
        raise ValueError(f"unsupported source pattern treatment: {pattern.treatment}")
    return f"{directory}/{pattern.source_pattern_id}.csv.gz"


def _ratio_summary_row(pattern: SourcePattern) -> dict[str, object]:
    metrics = section5_data._ratio_distribution_metrics(pattern.frame, weight_column=pattern.weight_column)  # noqa: SLF001
    return {
        "source_pattern_id": pattern.source_pattern_id,
        "treatment": pattern.treatment,
        "source_dataset_id": pattern.source_dataset_id,
        "source_system": pattern.source_system,
        "source_scope": pattern.source_scope,
        "eligible_jobs": int(len(pattern.frame)),
        "weighting": "system-balanced" if pattern.weight_column else "unweighted",
        "median_ratio": metrics["median_ratio"],
        "p95_ratio": metrics["p95_ratio"],
        "severe_tail_share": metrics["severe_tail_share"],
    }


def _native_quantiles(ratios: np.ndarray) -> np.ndarray:
    valid_ratios = ratios[np.isfinite(ratios)]
    if len(valid_ratios) == 0:
        raise ValueError("target ratio population is empty")
    sorted_ratios = np.sort(valid_ratios)
    return np.searchsorted(sorted_ratios, ratios, side="right") / len(sorted_ratios)


def _run_spec(
    *,
    treatment: str,
    scenario: str,
    target_block_id: str,
    source_pattern_id: str,
    capacity_label: str,
    capacity_fraction: float,
    block: pd.DataFrame,
    baseline_run_id: str,
) -> RunSpec:
    run_id = _run_id(treatment, scenario, target_block_id, source_pattern_id, capacity_label)
    total_nodes = int(block["system_capacity"].iloc[0])
    return RunSpec(
        run_id=run_id,
        treatment=treatment,
        scenario=scenario,
        target_block_id=target_block_id,
        source_pattern_id=source_pattern_id,
        capacity_label=capacity_label,
        capacity_fraction=capacity_fraction,
        effective_total_nodes=max(1, int(round(total_nodes * capacity_fraction))),
        baseline_run_id=baseline_run_id,
    )


def _run_id(treatment: str, scenario: str, target_block_id: str, source_pattern_id: str, capacity_label: str) -> str:
    if scenario == "original":
        return _original_run_id(target_block_id, capacity_label)
    source_suffix = source_pattern_id.replace("temporal__", "source-").replace("overlap__", "source-")
    return f"{treatment}__{target_block_id}__{source_suffix}__capacity-{capacity_label}"


def _original_run_id(target_block_id: str, capacity_label: str) -> str:
    return f"original__{target_block_id}__capacity-{capacity_label}"


if __name__ == "__main__":
    raise SystemExit(main())
