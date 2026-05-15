# Slurm Walltime Transfer Experiment Artifact

This repository contains the minimal code used for the requested-walltime transfer experiment. It does not include raw traces, generated workloads, Slurm outputs, or result tables.

The code has two layers:

- `scripts/section5_data.py` and `scripts/prepare_section5_transfer_inputs.py` build the final Section 5 input artifacts from public trace files.
- `scripts/section5_transfer_matrix_worker.py`, `scripts/run_single_slurm_case.py`, and `src/slurm_walltime_transfer/slurm_runner.py` run each Slurm replay case and recover the per-job timeline from the replay trace.

## Repository Layout

```text
scripts/section5_data.py
scripts/prepare_section5_transfer_inputs.py
scripts/section5_transfer_matrix_worker.py
scripts/run_single_slurm_case.py
src/slurm_walltime_transfer/slurm_runner.py
tests/                         Unit tests for the matrix worker and replay command/timeline parsing.
pyproject.toml                 Python package metadata and dependencies.
```

`data/` and `runs/` are ignored by git. Put local trace files there, or point commands at another location.

## Data Collection

The experiment used public HPC workload traces. The raw data are not redistributed here.

For ALCF systems, the input files were public `DIM_JOB_COMPOSITE` CSV traces. Annual or partial files for each system were concatenated into one gzip CSV per system, retaining only one header row.

For LANL systems, the input files were the public LANL workload releases. CM5 and O2K used SWF files. Mustang and Trinity used Atlas-style CSV files. Trinity queue labels were recovered from the raw `required_class` field where available.

Expected full-range local filenames:

| dataset id | system | expected file under `data/full-range/` | analysis window used |
| --- | --- | --- | --- |
| `alcf_intrepid` | Intrepid | `alcf_intrepid_full_public_trace.csv.gz` | 2008-03-04 to 2015-01-01 |
| `alcf_mira` | Mira | `alcf_mira_full_public_trace.csv.gz` | 2013-04-09 to 2021-01-01 |
| `alcf_theta` | Theta | `alcf_theta_full_public_trace.csv.gz` | 2017-07-01 to 2025-01-01 |
| `alcf_polaris` | Polaris | `alcf_polaris_full_public_trace.csv.gz` | 2022-08-09 to 2026-03-17 |
| `alcf_aurora` | Aurora | `alcf_aurora_full_public_trace.csv.gz` | 2025-01-27 to 2026-03-17 |
| `lanl_cm5` | CM5 | `lanl_cm5_full_public_trace.swf.gz` | 1994-10-04 to 1996-09-24 |
| `lanl_o2k` | O2K | `lanl_o2k_full_public_trace.swf.gz` | 1999-11-20 to 2000-04-06 |
| `lanl_mustang` | Mustang | `lanl_mustang_full_public_trace.csv.gz` | 2011-10-27 to 2016-11-08 |
| `lanl_trinity` | Trinity | `lanl_trinity_full_public_trace.csv.gz` | 2016-02-02 to 2016-04-22 |

Create `data/full-range/manifest.json` with `dataset_order` and a `datasets` object. The full manifest should include the systems above that are used as targets or sources. Each dataset entry needs at least `local_path`, `analysis_start`, and `analysis_end`. If Trinity raw queue metadata is available, include `queue_source_path`.

Shortened manifest shape:

```json
{
  "dataset_order": ["alcf_theta", "alcf_polaris", "alcf_aurora", "lanl_cm5", "lanl_mustang", "lanl_trinity"],
  "datasets": {
    "alcf_theta": {
      "local_path": "data/full-range/alcf_theta_full_public_trace.csv.gz",
      "analysis_start": "2017-07-01 00:00:00",
      "analysis_end": "2025-01-01 00:00:00"
    }
  }
}
```

## Filtering and Sampling

The Section 5 denominator applies these input-only filters:

- keep the representative regular queue where queue labels are available;
- keep successful jobs only;
- require positive submit time, actual runtime, requested walltime, and allocation size;
- drop jobs with actual runtime above 30 days;
- drop jobs whose allocation exceeds the public nominal system capacity.

The final Section 5 transfer input protocol used:

- target systems: Theta, Polaris, Aurora, CM5, Mustang, Trinity;
- temporal thirds: early, middle, late;
- same-facility overlap windows from exact submit-time intersections;
- cross-facility overlap windows for Intrepid-Mustang, Mira-Mustang, and Mira-Trinity;
- 1,000 warm-up jobs plus 5,000 measured jobs where enough jobs exist;
- 20% warm-up for temporal blocks with fewer than 6,000 jobs;
- capacity regimes: 100%, 50%, and 25%;
- Slurm knobs: `bf_max_job_test=1000`, `default_queue_depth=1000`;
- 12 active Slurm replay cases for the final matrix run.

## Setup

Use Python 3.12 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Run the unit tests:

```bash
pytest -q
```

## Build Final Section 5 Inputs

Generate the full Section 5 input set. This reads `data/full-range/manifest.json` and the public trace files referenced there.

```bash
python scripts/prepare_section5_transfer_inputs.py \
  --experiment-scope full \
  --output-root data/section5-transfer-inputs/full \
  --raw-output-root runs/section5-transfer-full
```

Generate the cross-facility overlap input set:

```bash
python scripts/prepare_section5_transfer_inputs.py \
  --experiment-scope cross-facility-overlap \
  --output-root data/section5-transfer-inputs/cross-facility-overlap \
  --raw-output-root runs/section5-transfer-cross-facility-overlap
```

Combine the two run matrices:

```bash
python - <<'PY'
from pathlib import Path
import pandas as pd

root = Path("data/section5-transfer-inputs")
full = pd.read_csv(root / "full/manifests/run_matrix.csv")
full.insert(0, "ssot_scope", "full")
cross = pd.read_csv(root / "cross-facility-overlap/manifests/run_matrix.csv")
cross.insert(0, "ssot_scope", "cross-facility-overlap")
out = root / "manifests/run_matrix.csv"
out.parent.mkdir(parents=True, exist_ok=True)
pd.concat([full, cross], ignore_index=True).to_csv(out, index=False)
print(f"wrote {out}")
PY
```

## Run Slurm Replay

The replay step depends on the separate `decision-cadency` Slurm replay environment. On macOS, the default path uses Docker through that repository's `docker-compose.yml`. On Linux, you can use a host Slurm replay binary if available.

Set the dependency path:

```bash
export DECISION_CADENCY_ROOT=/path/to/decision-cadency
```

Check matrix status:

```bash
python scripts/section5_transfer_matrix_worker.py \
  --matrix data/section5-transfer-inputs/manifests/run_matrix.csv \
  --status
```

Start one scheduling tick as a dry run:

```bash
python scripts/section5_transfer_matrix_worker.py \
  --matrix data/section5-transfer-inputs/manifests/run_matrix.csv \
  --target-active 12 \
  --once \
  --dry-run
```

Run the matrix:

```bash
python scripts/section5_transfer_matrix_worker.py \
  --matrix data/section5-transfer-inputs/manifests/run_matrix.csv \
  --target-active 12
```

Each case writes Slurm replay files under the `output_dir` column in the run matrix, including `workload_prepared.csv`, `backfill_raw.log`, `backfill_reservation_trace.tsv`, `timeline.csv`, and `summary.json`.

## Notes

- No raw trace file is required to run tests.
- No data or result file should be committed.
- The generated Section 5 workload CSV files are derived data and are intentionally ignored.
- The Slurm replay is a controlled counterfactual over requested walltime. It is not intended to reproduce production scheduler state.
