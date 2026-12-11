# Example Data Generation

This folder contains a reproducible generator for a simple 1-month synthetic dataset:
- non-white colored noise from a PSD model
- one constant offset
- five sine waves at distinct frequencies

All parameters are configured in `example_generation_config.yaml`.

## Run

From repository root:

```bash
python examples/generate_example_data.py
```

Or with a custom config:

```bash
python examples/generate_example_data.py --config path/to/config.yaml
```

## Outputs

By default files are written to `examples/example_data/`:
- `example_data.h5` with dataset `data` and attrs `epoch`, `delta_t`
- `example_truth.yaml` containing injected offset/sine parameters and metadata

Use `example_data.h5` as workflow input and estimate PSD during the workflow.

## Build Workflow Scripts

After generating `example_data.h5`, create workflow scripts with:

```bash
gwaith_build_workflow --config examples/workflow_config.yaml
```

This creates per-round bash files for:
- noise estimation
- offset fit
- sine fit
- residual combination/subtraction

It also creates final scripts for parameter consolidation and final noise
estimation, plus a master runner script (`run_workflow.sh`) in the generated
workflow directory.

## Universal Workflow Generator

Use the template-based workflow generator to emit scheduler-specific artifacts
from a split YAML definition. The top-level workflow topology is in
`workflow.yaml`; per-stream configs live under `streams/`:

```bash
gwaith_generate_universal_workflow \
  --config examples/workflow.yaml \
  --exporter slurm \
  --output-dir examples/generated_workflow
```

Replace `--exporter slurm` with `--exporter snakemake`, `--exporter pegasus`,
or `--exporter all` to target a different scheduler.

This generates:
- Slurm job scripts (`.sh` with `#SBATCH` headers)
- a Snakemake `Snakefile`
- HTCondor submit files (`.sub`)

## Noise Estimation Schedule

When a `noise` executable is configured, each round's noise estimate runs
alongside that round's signal fits rather than after them:

- `noise_round_000` fits the input data; `noise_round_<r>` fits
  `combined_residual_round_<r-1>`, the residual after the previous round's
  signal fits.
- With `noise.signal-arg` set, the round-`r` signal fits receive
  `noise_round_<r-1>`. Round-0 fits receive no noise file unless
  `noise.initial: true`. That adds an initial round before round 0, whose
  `noise_initial` (script `initial/scripts/noise_initial.sh`, output
  `initial/noise.hdf`) fits the input data in place of `noise_round_000`;
  round-0 fits wait for and use it, and `gwaith_status` reports it as round
  `initial`.
- `noise_final` (written to `final/noise.hdf`) fits the residual after the
  last round and is the workflow's final noise estimate.

For three rounds:

```text
noise_round_000  <- input data
mbhb_fit_round_000  (<- noise_round_000 with noise.initial)
combined_residual_round_000  <- mbhb_fit_round_000
noise_round_001  <- combined_residual_round_000
mbhb_fit_round_001  <- mbhb_fit_round_000, noise_round_000
combined_residual_round_001  <- mbhb_fit_round_001
noise_round_002  <- combined_residual_round_001
mbhb_fit_round_002  <- mbhb_fit_round_001, noise_round_001
combined_residual_round_002  <- mbhb_fit_round_002
noise_final  <- combined_residual_round_002
```

## Sub-workflow Nodes

A node can hand its work to a tool that submits its own jobs, such as
`lisa-noise-pipe submit --scheduler slurm --submit`, which queues a Slurm
array (one task per segment) and a collect job. Enable this for the noise
stage with a `subworkflow` entry; the noise executable is then the
submission command:

```yaml
noise:
  subworkflow:
    # File whose existence marks the sub-workflow finished. May use
    # {output} (the node's output file) and {output_dir}; default {output}.
    completion: "{output_dir}/noise/combined_results.h5"
    # Regex matching job IDs in the command output; the last match is the
    # sub-workflow's final job. Default: [0-9]+
    job-id-pattern: "[0-9]+"
    # Seconds between completion checks when waiting in-job (bash exporter).
    poll-interval: 60
  resources: {cpus: 1, walltime: "00:10:00"}  # the submission step only
```

The node script runs the command and records every job ID it printed in
`<script>.submitted` (the last is the final job).

- **Slurm exporter**: `submit_slurm.sh` queues a held launcher job (after
  the node's parents) and a `<script>_finish` job, then releases the
  launcher. The launcher submits the sub-workflow and points the finish job
  at its final job (`afterany`); the finish job writes `<script>.done` if the
  completion file exists, else `<script>.failed`. Downstream nodes depend on
  the finish job, so no allocation sits idle waiting. Re-running
  `submit_slurm.sh` skips finished nodes, reuses a queued finish job, and
  otherwise launches the sub-workflow again (lisa-noise refits only missing
  segments).
- **Bash exporter**: the node script waits until the completion file exists,
  failing if the final job leaves the queue without writing it.
- **`gwaith_status`**: a sub-workflow node is running from submission until
  its finish job ends. Each job it submitted gets an indented row beneath it.
  With `--slurm` the row shows the job's Slurm name, state and elapsed time
  (from `squeue` while queued, `sacct` afterwards); an array job is one row
  with its task counts by state and percentage done.
