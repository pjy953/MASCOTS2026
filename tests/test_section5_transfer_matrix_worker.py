from __future__ import annotations

import gzip
from pathlib import Path

from scripts import section5_transfer_matrix_worker as worker


def test_default_paths_use_cross_facility_overlap_ssot() -> None:
    assert str(worker.DEFAULT_RUN_MATRIX).endswith("data/section5-transfer-inputs/manifests/run_matrix.csv")
    assert str(worker.DEFAULT_RUN_ROOT).endswith("runs/section5-transfer")


def _write_matrix(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["run_id", "treatment", "scenario", "capacity_label", "workload_file", "output_dir", "effective_total_nodes"]
    path.write_text(
        ",".join(fieldnames)
        + "\n"
        + "\n".join(",".join(row[name] for name in fieldnames) for row in rows)
        + "\n",
        encoding="utf-8",
    )


def _write_gzip_workload(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        handle.write(
            "job_id,submit_ts,run_seconds,req_nodes,trace_start_ts,trace_wait_seconds,requested_wall_seconds,queue,source_rm,source_trace\n"
            "j1,0,10,1,,,20,,slurm,test\n"
        )


def test_load_cases_reads_run_matrix_paths_and_nodes(tmp_path: Path) -> None:
    workload = tmp_path / "workload.csv.gz"
    output_dir = tmp_path / "run"
    matrix = tmp_path / "run_matrix.csv"
    _write_matrix(
        matrix,
        [
            {
                "run_id": "case-a",
                "treatment": "original",
                "scenario": "original",
                "capacity_label": "50pct",
                "workload_file": str(workload),
                "output_dir": str(output_dir),
                "effective_total_nodes": "2196",
            }
        ],
    )

    cases = worker.load_cases(matrix)

    assert cases == [
        worker.Case(
            run_id="case-a",
            treatment="original",
            scenario="original",
            capacity_label="50pct",
            workload_path=workload.resolve(),
            output_dir=output_dir.resolve(),
            total_nodes=2196,
        )
    ]


def test_runnable_cases_skip_completed_active_partial_and_missing(tmp_path: Path, monkeypatch) -> None:
    matrix = tmp_path / "run_matrix.csv"
    workload = tmp_path / "workload.csv.gz"
    missing = tmp_path / "missing.csv.gz"
    _write_gzip_workload(workload)
    rows = []
    for name in ["queued", "completed", "active", "partial", "missing"]:
        rows.append(
            {
                "run_id": name,
                "treatment": "original",
                "scenario": "original",
                "capacity_label": "100pct",
                "workload_file": str(missing if name == "missing" else workload),
                "output_dir": str(tmp_path / name),
                "effective_total_nodes": "10",
            }
        )
    _write_matrix(matrix, rows)
    (tmp_path / "completed").mkdir()
    (tmp_path / "completed" / "timeline.csv").write_text("job_id\n", encoding="utf-8")
    (tmp_path / "partial").mkdir()
    (tmp_path / "partial" / "case_fill_stderr.log").write_text("failed\n", encoding="utf-8")
    monkeypatch.setattr(worker, "active_or_pending_case_dirs", lambda: {(tmp_path / "active").resolve()})

    cases = worker.runnable_cases(matrix)

    assert [case.run_id for case in cases] == ["queued"]


def test_start_case_materializes_gzip_workload_and_calls_existing_replay(tmp_path: Path, monkeypatch) -> None:
    workload = tmp_path / "workload.csv.gz"
    _write_gzip_workload(workload)
    case = worker.Case(
        run_id="case-a",
        treatment="original",
        scenario="original",
        capacity_label="25pct",
        workload_path=workload,
        output_dir=tmp_path / "run",
        total_nodes=32,
    )
    calls = []

    class FakeProcess:
        pid = 4242

    def fake_popen(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return FakeProcess()

    monkeypatch.setattr(worker.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(worker, "log", lambda message: None)

    pid = worker.start_case(case)

    input_workload = case.output_dir / "input_workload.csv"
    assert pid == 4242
    assert input_workload.exists()
    assert input_workload.read_text(encoding="utf-8").startswith("job_id,submit_ts")
    cmd, kwargs = calls[0]
    assert str(worker.RUN_SINGLE) in cmd
    assert cmd[cmd.index("--workload-path") + 1] == str(input_workload)
    assert cmd[cmd.index("--output-dir") + 1] == str(case.output_dir)
    assert cmd[cmd.index("--total-nodes") + 1] == "32"
    assert kwargs["cwd"] == worker.ROOT
    assert kwargs["start_new_session"] is True


def test_tick_once_respects_target_active_slots(tmp_path: Path, monkeypatch) -> None:
    matrix = tmp_path / "run_matrix.csv"
    workload = tmp_path / "workload.csv.gz"
    _write_gzip_workload(workload)
    rows = []
    for name in ["one", "two", "three"]:
        rows.append(
            {
                "run_id": name,
                "treatment": "original",
                "scenario": "original",
                "capacity_label": "100pct",
                "workload_file": str(workload),
                "output_dir": str(tmp_path / name),
                "effective_total_nodes": "10",
            }
        )
    _write_matrix(matrix, rows)
    monkeypatch.setattr(worker, "active_or_pending_case_dirs", lambda: {tmp_path / "external-active"})
    started = []
    monkeypatch.setattr(worker, "start_case", lambda case: started.append(case.run_id) or 1)

    result = worker.tick_once(matrix, target_active=2)

    assert started == ["one"]
    assert result["active"] == 1
    assert result["free"] == 1
    assert result["started"] == 1
