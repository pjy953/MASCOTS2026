#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

from slurm_walltime_transfer.slurm_runner import run_or_prepare_slurm_case


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--total-nodes", type=int, required=True)
    parser.add_argument(
        "--decision-cadency-root",
        default=os.environ.get("DECISION_CADENCY_ROOT", "../decision-cadency"),
    )
    parser.add_argument("--executor", default="docker")
    parser.add_argument("--bf-max-job-test", type=int, default=1000)
    parser.add_argument("--default-queue-depth", type=int, default=1000)
    parser.add_argument("--slurm-coalesce-idle-ticks", action="store_true")
    args = parser.parse_args()

    run_or_prepare_slurm_case(
        workload_path=Path(args.workload_path),
        output_dir=Path(args.output_dir),
        total_nodes=args.total_nodes,
        decision_cadency_root=Path(args.decision_cadency_root),
        executor=args.executor,
        bf_max_job_test=args.bf_max_job_test,
        default_queue_depth=args.default_queue_depth,
        coalesce_idle_ticks=args.slurm_coalesce_idle_ticks,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
