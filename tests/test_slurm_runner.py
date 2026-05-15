from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from slurm_walltime_transfer.slurm_runner import _docker_replay_shell_command, _timeline_from_reservation_trace


def test_docker_replay_shell_command_includes_fixed_scheduler_knobs() -> None:
    command = _docker_replay_shell_command(
        build_root=Path("/workspace/slurm"),
        knobs=SimpleNamespace(
            bf_interval_seconds=15,
            sched_interval_seconds=45,
            batch_sched_delay_seconds=3,
            default_queue_depth=1000,
            partition_job_depth=500,
        ),
    )

    assert "BACKFILL_REPRO_TRACE=/case/backfill_reservation_trace.tsv" in command
    assert "BACKFILL_REPRO_TRACE_MODE=completed" in command
    assert "-i 15" in command
    assert "-S 45" in command
    assert "-B 3" in command
    assert "-Q 1000" in command
    assert "-P 500" in command


def test_docker_replay_shell_command_includes_idle_tick_coalescing_when_enabled() -> None:
    command = _docker_replay_shell_command(
        build_root=Path("/workspace/slurm"),
        knobs=SimpleNamespace(
            bf_interval_seconds=15,
            sched_interval_seconds=45,
            batch_sched_delay_seconds=3,
            default_queue_depth=1000,
            partition_job_depth=500,
            coalesce_idle_ticks=True,
        ),
    )

    assert "-E" in command


def test_docker_replay_shell_command_omits_idle_tick_coalescing_by_default() -> None:
    command = _docker_replay_shell_command(
        build_root=Path("/workspace/slurm"),
        knobs=SimpleNamespace(
            bf_interval_seconds=15,
            sched_interval_seconds=45,
            batch_sched_delay_seconds=3,
            default_queue_depth=1000,
            partition_job_depth=500,
        ),
    )

    assert "-E" not in command


def test_timeline_from_reservation_trace_uses_completed_rows(tmp_path: Path) -> None:
    (tmp_path / "workload_prepared.csv").write_text(
        "\n".join(
            [
                "job_id,original_job_id,submit_ts,submit_offset_sec,run_seconds,actual_runtime_sec,req_nodes,requested_wall_seconds,time_limit_minutes,priority,trace_start_ts,trace_wait_seconds",
                "1,orig-a,100,0,50,50,2,100,2,1000,,",
                "2,orig-b,120,20,80,80,4,120,2,900,,",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "backfill_reservation_trace.tsv").write_text(
        "\n".join(
            [
                "cycle_id\tphase\tnow_offset_sec\tjob_id\tstate\tis_pending\tis_running\thas_sched_nodes\tsubmit_offset_sec\tstart_offset_sec\tend_offset_sec\tpriority\ttime_limit_min\tnodes\tsched_nodes",
                "1\tafter_attempt\t0\t1\tRUNNING\t0\t1\t0\t0\t0\t50\t1000\t2\t2\t",
                "2\tafter_attempt\t30\t1\tCOMPLETED\t0\t0\t0\t0\t0\t50\t1000\t2\t2\t",
                "2\tafter_attempt\t30\t2\tPENDING\t1\t0\t1\t20\t40\t0\t900\t2\t4\tnode[1-4]",
                "3\tafter_attempt\t120\t2\tCOMPLETED\t0\t0\t0\t20\t40\t120\t900\t2\t4\t",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    timeline = _timeline_from_reservation_trace(tmp_path)

    assert timeline.to_dict("records") == [
        {"job_id": "orig-a", "submit_ts": 0, "start_ts": 0, "end_ts": 50, "wait_seconds": 0, "run_seconds": 50, "req_nodes": 2},
        {"job_id": "orig-b", "submit_ts": 20, "start_ts": 40, "end_ts": 120, "wait_seconds": 20, "run_seconds": 80, "req_nodes": 4},
    ]
