from __future__ import annotations

import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path

import pandas as pd


def run_or_prepare_slurm_case(
    *,
    workload_path: Path,
    output_dir: Path,
    total_nodes: int,
    decision_cadency_root: Path,
    prepare_only: bool = False,
    build_root: Path | None = None,
    binary_path: Path | None = None,
    executor: str = "auto",
    bf_max_job_test: int | None = None,
    default_queue_depth: int | None = None,
    partition_job_depth: int | None = None,
    batch_sched_delay_seconds: int | None = None,
    coalesce_idle_ticks: bool = False,
) -> pd.DataFrame:
    _add_decision_cadency_to_path(decision_cadency_root)
    from decision_cadency.slurm_replay import SlurmReplayKnobs, parse_replay_outputs, prepare_replay_jobs, run_replay, write_replay_case
    from decision_cadency.traces import load_normalized_workload

    resolved_executor = _resolve_executor(executor)
    host_build_root = build_root or _default_slurm_build_root(decision_cadency_root)
    case_build_root = _docker_slurm_build_root() if resolved_executor == "docker" else host_build_root
    resolved_binary_path = binary_path or (host_build_root / "testsuite/slurm_unit/backfill/.libs/backfill-test-repro")
    rows = load_normalized_workload(workload_path)
    jobs = prepare_replay_jobs(rows, limit=None)
    knobs = SlurmReplayKnobs(
        bf_max_job_test=bf_max_job_test,
        default_queue_depth=default_queue_depth,
        partition_job_depth=partition_job_depth,
        batch_sched_delay_seconds=batch_sched_delay_seconds,
        coalesce_idle_ticks=coalesce_idle_ticks,
    )
    layout = write_replay_case(
        jobs=jobs,
        output_dir=output_dir,
        build_root=case_build_root,
        total_nodes=total_nodes,
        knobs=knobs,
    )
    if prepare_only:
        return pd.DataFrame()

    if resolved_executor == "docker":
        _run_replay_in_docker(
            decision_cadency_root=decision_cadency_root,
            output_dir=output_dir,
            knobs=knobs,
        )
    else:
        completed = run_replay(layout=layout, binary_path=resolved_binary_path, capture_stderr=True)
        if completed.returncode != 0:
            stderr_tail = layout.stderr_log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"Slurm replay failed for {workload_path} with code {completed.returncode}:\n{stderr_tail}")

    parsed = parse_replay_outputs(layout.output_dir, total_nodes=total_nodes)
    timeline = pd.DataFrame(
        [
            {
                "job_id": item.job_id,
                "submit_ts": item.submit_ts,
                "start_ts": item.start_ts,
                "end_ts": item.end_ts,
                "wait_seconds": item.wait_seconds,
                "run_seconds": item.run_seconds,
                "req_nodes": item.req_nodes,
            }
            for item in parsed.timeline
        ]
    )
    if timeline.empty:
        timeline = _timeline_from_reservation_trace(output_dir)
    timeline_path = output_dir / "timeline.csv"
    timeline.to_csv(timeline_path, index=False)
    (output_dir / "summary.json").write_text(json.dumps(parsed.summary, indent=2, sort_keys=True), encoding="utf-8")
    return timeline


def _add_decision_cadency_to_path(decision_cadency_root: Path) -> None:
    src_path = str((decision_cadency_root / "src").resolve())
    if src_path not in sys.path:
        sys.path.insert(0, src_path)


def _default_slurm_build_root(decision_cadency_root: Path) -> Path:
    return decision_cadency_root / "data/slurm_replay/build-root/slurm-24.11.0"


def _docker_slurm_build_root() -> Path:
    return Path("/workspace/data/slurm_replay/build-root/slurm-24.11.0")


def _resolve_executor(executor: str) -> str:
    if executor not in {"auto", "host", "docker"}:
        raise ValueError("executor must be 'auto', 'host', or 'docker'")
    if executor != "auto":
        return executor
    return "docker" if platform.system().lower() == "darwin" else "host"


def _run_replay_in_docker(*, decision_cadency_root: Path, output_dir: Path, knobs: object) -> None:
    compose_path = decision_cadency_root / "docker-compose.yml"
    if not compose_path.exists():
        raise FileNotFoundError(f"decision-cadency docker-compose.yml not found: {compose_path}")

    shell_command = _docker_replay_shell_command(build_root=_docker_slurm_build_root(), knobs=knobs)
    command = [
        "docker",
        "compose",
        "-f",
        str(compose_path),
        "run",
        "--rm",
        "-v",
        f"{output_dir.resolve()}:/case",
        "slurm-build",
        "bash",
        "-lc",
        shell_command,
    ]
    completed = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if completed.returncode != 0:
        stderr_path = output_dir / "backfill_stderr.log"
        stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace")[-4000:] if stderr_path.exists() else ""
        daemon_hint = ""
        if "failed to connect to the docker API" in completed.stderr:
            daemon_hint = "\nDocker daemon is not reachable. Start Docker Desktop or OrbStack, then rerun the command."
        raise RuntimeError(
            "Docker Slurm replay failed with code "
            f"{completed.returncode}\ncompose stdout:\n{completed.stdout[-2000:]}\n"
            f"compose stderr:\n{completed.stderr[-2000:]}\nbackfill stderr:\n{stderr_tail}{daemon_hint}"
        )


def _docker_replay_shell_command(*, build_root: Path, knobs: object) -> str:
    library_dirs = [build_root / "src/api/.libs"]
    library_dirs.extend(
        build_root / suffix
        for suffix in [
            "src/plugins/select/cons_tres/.libs",
            "src/plugins/topology/default/.libs",
            "src/plugins/hash/k12/.libs",
            "src/plugins/tls/none/.libs",
            "src/plugins/cred/none/.libs",
            "src/plugins/auth/none/.libs",
            "src/plugins/certmgr/script/.libs",
            "src/plugins/sched/backfill/.libs",
            "src/plugins/priority/basic/.libs",
        ]
    )
    binary = build_root / "testsuite/slurm_unit/backfill/.libs/backfill-test-repro"
    ld_library_path = ":".join(str(path) for path in library_dirs)
    replay_args: list[str] = []
    bf_interval_seconds = getattr(knobs, "bf_interval_seconds", None)
    sched_interval_seconds = getattr(knobs, "sched_interval_seconds", None)
    batch_sched_delay_seconds = getattr(knobs, "batch_sched_delay_seconds", None)
    default_queue_depth = getattr(knobs, "default_queue_depth", None)
    partition_job_depth = getattr(knobs, "partition_job_depth", None)
    coalesce_idle_ticks = bool(getattr(knobs, "coalesce_idle_ticks", False))
    if bf_interval_seconds is not None and bf_interval_seconds > 0:
        replay_args.extend(["-i", str(bf_interval_seconds)])
    if batch_sched_delay_seconds is not None:
        replay_args.extend(["-B", str(batch_sched_delay_seconds)])
    if default_queue_depth is not None:
        replay_args.extend(["-Q", str(default_queue_depth)])
    if partition_job_depth is not None:
        replay_args.extend(["-P", str(partition_job_depth)])
    if sched_interval_seconds is not None:
        replay_args.extend(["-S", str(sched_interval_seconds)])
    if coalesce_idle_ticks:
        replay_args.append("-E")
    replay_args.extend(["-m", "main_backfill", "-c", "/case/conf", "-t", "/case/workload_backfill.txt"])
    replay_args_text = " ".join(shlex.quote(arg) for arg in replay_args)
    shell_command = " ".join(
        [
            "set -euo pipefail;",
            "export BACKFILL_REPRO_TRACE=/case/backfill_reservation_trace.tsv;",
            "export BACKFILL_REPRO_TRACE_MODE=completed;",
            f"export LD_LIBRARY_PATH={shlex.quote(ld_library_path)};",
            shlex.quote(str(binary)),
            replay_args_text,
            "> /case/backfill_raw.log",
            "2> /case/backfill_stderr.log",
        ]
    )
    return shell_command


def _timeline_from_reservation_trace(output_dir: Path) -> pd.DataFrame:
    trace_path = output_dir / "backfill_reservation_trace.tsv"
    prepared_path = output_dir / "workload_prepared.csv"
    columns = ["job_id", "submit_ts", "start_ts", "end_ts", "wait_seconds", "run_seconds", "req_nodes"]
    if not trace_path.exists() or not prepared_path.exists() or trace_path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)

    prepared = pd.read_csv(prepared_path, dtype={"job_id": str, "original_job_id": str})
    trace = pd.read_csv(trace_path, sep="\t", dtype={"job_id": str})
    if prepared.empty or trace.empty or "state" not in trace.columns:
        return pd.DataFrame(columns=columns)

    completed = trace[trace["state"].astype(str).str.upper().eq("COMPLETED")].copy()
    if completed.empty:
        return pd.DataFrame(columns=columns)
    completed = completed.drop_duplicates(subset=["job_id"], keep="last")
    prepared_subset = prepared.loc[:, ["job_id", "original_job_id", "submit_offset_sec", "run_seconds", "req_nodes"]].rename(
        columns={"submit_offset_sec": "prepared_submit_offset_sec"}
    )
    merged = completed.merge(
        prepared_subset,
        on="job_id",
        how="inner",
    )
    if merged.empty:
        return pd.DataFrame(columns=columns)

    merged["submit_ts"] = pd.to_numeric(merged["prepared_submit_offset_sec"], errors="coerce")
    merged["start_ts"] = pd.to_numeric(merged["start_offset_sec"], errors="coerce")
    merged["end_ts"] = pd.to_numeric(merged["end_offset_sec"], errors="coerce")
    merged["run_seconds"] = pd.to_numeric(merged["run_seconds"], errors="coerce")
    merged["req_nodes"] = pd.to_numeric(merged["req_nodes"], errors="coerce")
    merged = merged.dropna(subset=["submit_ts", "start_ts", "end_ts", "run_seconds", "req_nodes"])
    if merged.empty:
        return pd.DataFrame(columns=columns)

    timeline = pd.DataFrame(
        {
            "job_id": merged["original_job_id"].astype(str),
            "submit_ts": merged["submit_ts"].astype(int),
            "start_ts": merged["start_ts"].astype(int),
            "end_ts": merged["end_ts"].astype(int),
            "wait_seconds": (merged["start_ts"] - merged["submit_ts"]).clip(lower=0).astype(int),
            "run_seconds": merged["run_seconds"].astype(int),
            "req_nodes": merged["req_nodes"].astype(int),
        }
    )
    return timeline.loc[:, columns].sort_values(["submit_ts", "job_id"]).reset_index(drop=True)
