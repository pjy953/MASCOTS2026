#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_MATRIX = Path(
    os.environ.get(
        "SECTION5_RUN_MATRIX",
        ROOT / "data" / "section5-transfer-inputs" / "manifests" / "run_matrix.csv",
    )
)
DEFAULT_RUN_ROOT = Path(
    os.environ.get(
        "SECTION5_TRANSFER_RUN_ROOT",
        ROOT / "runs" / "section5-transfer",
    )
)
LOG_DIR = DEFAULT_RUN_ROOT / "logs"
LOG_FILE = LOG_DIR / "section5_transfer_matrix_worker.log"
TARGET_ACTIVE_RUNS = int(os.environ.get("TARGET_ACTIVE_RUNS", "12"))
POLL_SECONDS = int(os.environ.get("SECTION5_TRANSFER_POLL_SECONDS", "60"))
COALESCE_IDLE_TICKS = os.environ.get("SLURM_COALESCE_IDLE_TICKS", "0") in {"1", "true", "TRUE", "yes", "YES"}
RUN_SINGLE = ROOT / "scripts/run_single_slurm_case.py"


@dataclass(frozen=True, slots=True)
class Case:
    run_id: str
    treatment: str
    scenario: str
    capacity_label: str
    workload_path: Path
    output_dir: Path
    total_nodes: int


def log(message: str) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    with LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path)


def load_cases(matrix_path: Path = DEFAULT_RUN_MATRIX) -> list[Case]:
    with matrix_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"run_id", "treatment", "scenario", "capacity_label", "workload_file", "output_dir", "effective_total_nodes"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"run matrix is missing required columns: {', '.join(sorted(missing))}")
        return [
            Case(
                run_id=row["run_id"],
                treatment=row["treatment"],
                scenario=row["scenario"],
                capacity_label=row["capacity_label"],
                workload_path=resolve_path(row["workload_file"]).resolve(),
                output_dir=resolve_path(row["output_dir"]).resolve(),
                total_nodes=int(float(row["effective_total_nodes"])),
            )
            for row in reader
        ]


def docker_case_dirs() -> set[Path]:
    result = subprocess.run(
        ["docker", "ps", "--filter", "ancestor=decision-cadency-slurm-build", "--format", "{{.Names}}"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    case_dirs: set[Path] = set()
    for name in result.stdout.splitlines():
        inspect = subprocess.run(
            ["docker", "inspect", name, "--format", "{{range .Mounts}}{{if eq .Destination \"/case\"}}{{.Source}}{{end}}{{end}}"],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        source = inspect.stdout.strip()
        if source:
            case_dirs.add(Path(source).resolve())
    return case_dirs


def _extract_output_dir_from_command(line: str) -> Path | None:
    if "run_single_slurm_case.py" not in line or "--output-dir" not in line:
        return None
    try:
        tokens = line.split()
        index = tokens.index("--output-dir")
    except ValueError:
        return None
    if index + 1 >= len(tokens):
        return None
    return resolve_path(tokens[index + 1]).resolve()


def active_or_pending_case_dirs() -> set[Path]:
    dirs = set(docker_case_dirs())
    result = subprocess.run(
        ["ps", "-axo", "command"],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    for line in result.stdout.splitlines():
        output_dir = _extract_output_dir_from_command(line)
        if output_dir is not None:
            dirs.add(output_dir)
    return dirs


def case_completed(case: Case) -> bool:
    return (case.output_dir / "timeline.csv").exists()


def case_has_partial_output(case: Case) -> bool:
    return case.output_dir.exists() and any(case.output_dir.iterdir())


def classify_cases(cases: list[Case], active_dirs: set[Path]) -> dict[str, int]:
    counts = {"completed": 0, "active": 0, "partial": 0, "missing_workload": 0, "queued": 0}
    for case in cases:
        if case_completed(case):
            counts["completed"] += 1
        elif case.output_dir in active_dirs:
            counts["active"] += 1
        elif not case.workload_path.exists():
            counts["missing_workload"] += 1
        elif case_has_partial_output(case):
            counts["partial"] += 1
        else:
            counts["queued"] += 1
    return counts


def runnable_cases(matrix_path: Path = DEFAULT_RUN_MATRIX) -> list[Case]:
    active_dirs = active_or_pending_case_dirs()
    cases: list[Case] = []
    for case in load_cases(matrix_path):
        if case_completed(case):
            continue
        if case.output_dir in active_dirs:
            continue
        if not case.workload_path.exists():
            continue
        if case_has_partial_output(case):
            # A nonempty output directory without timeline.csv is a claimed,
            # failed, or postprocessable case. Avoid duplicate writes.
            continue
        cases.append(case)
    return cases


def materialize_workload_for_replay(case: Case) -> Path:
    if case.workload_path.suffix != ".gz":
        return case.workload_path

    case.output_dir.mkdir(parents=True, exist_ok=True)
    target = case.output_dir / "input_workload.csv"
    if target.exists():
        return target

    tmp = target.with_suffix(".csv.tmp")
    with gzip.open(case.workload_path, "rt", encoding="utf-8", newline="") as source, tmp.open("w", encoding="utf-8", newline="") as dest:
        shutil.copyfileobj(source, dest)
    tmp.replace(target)
    return target


def start_case(case: Case) -> int:
    case.output_dir.mkdir(parents=True, exist_ok=True)
    workload_path = materialize_workload_for_replay(case)
    python_bin = Path(sys.executable)
    cmd = [
        str(python_bin),
        str(RUN_SINGLE),
        "--workload-path",
        str(workload_path),
        "--output-dir",
        str(case.output_dir),
        "--total-nodes",
        str(case.total_nodes),
        "--executor",
        "docker",
        "--bf-max-job-test",
        "1000",
        "--default-queue-depth",
        "1000",
    ]
    if COALESCE_IDLE_TICKS:
        cmd.append("--slurm-coalesce-idle-ticks")

    stdout = case.output_dir / "case_fill_stdout.log"
    stderr = case.output_dir / "case_fill_stderr.log"
    with stdout.open("a", encoding="utf-8") as out, stderr.open("a", encoding="utf-8") as err:
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=err, start_new_session=True)
    log(f"started {case.run_id} capacity={case.capacity_label} total_nodes={case.total_nodes} pid={process.pid}")
    return process.pid


def tick_once(matrix_path: Path = DEFAULT_RUN_MATRIX, target_active: int = TARGET_ACTIVE_RUNS, dry_run: bool = False) -> dict[str, int]:
    active_dirs = active_or_pending_case_dirs()
    cases = load_cases(matrix_path)
    counts = classify_cases(cases, active_dirs)
    active_total = len(active_dirs)
    free = max(0, target_active - active_total)
    started = 0
    if free:
        queue = runnable_cases(matrix_path)
        for case in queue[:free]:
            if dry_run:
                log(f"dry-run would start {case.run_id} capacity={case.capacity_label} total_nodes={case.total_nodes}")
            else:
                start_case(case)
            started += 1
    return {**counts, "active": active_total, "matrix_active": counts["active"], "free": free, "started": started}


def print_status(matrix_path: Path = DEFAULT_RUN_MATRIX) -> None:
    cases = load_cases(matrix_path)
    counts = classify_cases(cases, active_or_pending_case_dirs())
    print(
        " ".join(
            [
                f"total={len(cases)}",
                f"completed={counts['completed']}",
                f"active={counts['active']}",
                f"partial={counts['partial']}",
                f"missing_workload={counts['missing_workload']}",
                f"queued={counts['queued']}",
            ]
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, default=DEFAULT_RUN_MATRIX)
    parser.add_argument("--target-active", type=int, default=TARGET_ACTIVE_RUNS)
    parser.add_argument("--poll-seconds", type=int, default=POLL_SECONDS)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.status:
        print_status(args.matrix)
        return 0

    log(f"Section 5 transfer matrix worker started: matrix={args.matrix} target_active={args.target_active}")
    while True:
        result = tick_once(args.matrix, target_active=args.target_active, dry_run=args.dry_run)
        log(
            "tick "
            f"completed={result['completed']} active={result['active']} matrix_active={result['matrix_active']} partial={result['partial']} "
            f"missing_workload={result['missing_workload']} queued={result['queued']} "
            f"free={result['free']} started={result['started']}"
        )
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
