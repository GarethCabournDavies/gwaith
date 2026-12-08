"""Exporter that writes bash node scripts plus a Slurm submission script.

Each node becomes one Slurm job named after its script, chained to the jobs
that produce its inputs with ``afterok`` dependencies. The generated
``submit_slurm.sh`` skips nodes whose ``.done`` marker exists and reuses the
job IDs of nodes already queued from the same workflow directory, so it can
be run again to resume or to resubmit failed nodes.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
from pathlib import Path
from typing import Any

from ..types import GwaithWorkflow
from .bash_exporter import (
    GwaithBashExporter,
    _file_lookup,
    _safe_name,
    _write_executable,
)
from .exporter import GwaithExportResult

logger = logging.getLogger("gwaith.workflow.exporters.slurm")

_ROUND_SUFFIX = re.compile(r"_round_\d+$")

# Node resource keys mapped to sbatch options.
_RESOURCE_OPTIONS = {
    "cpus": "--cpus-per-task",
    "memory": "--mem",
    "walltime": "--time",
    "partition": "--partition",
    "gpus": "--gpus",
}

_SUBMIT_HEADER = r"""#!/usr/bin/env bash
# Submit this GWAITH workflow to Slurm. Safe to re-run: finished nodes are
# skipped and nodes already queued from this directory are not resubmitted.
# Job IDs are kept in JOB_<key> and QUEUED_<name> variables.
set -euo pipefail
cd "$(dirname "$0")"
WORKFLOW_DIR="$PWD"
read -r -a SBATCH_EXTRA <<< "${SBATCH_EXTRA:-}"

# Jobs from this workflow already in the queue, by name.
while read -r id name workdir; do
    [[ "$workdir" == "$WORKFLOW_DIR" ]] && printf -v "QUEUED_$name" %s "$id"
done < <(squeue -u "$USER" -h -o "%i %j %Z" 2>/dev/null || true)

submit() {  # key, script, log directory, parent keys, sbatch options...
    local key=$1 script=$2 logs=$3 parents=$4 name dep="" parent id queued
    shift 4
    name=$(basename "$script" .sh)
    queued="QUEUED_$name"
    if [[ -e "$script.done" ]]; then
        printf -v "JOB_$key" %s ""
        return
    fi
    if [[ -n "${!queued:-}" ]]; then
        printf -v "JOB_$key" %s "${!queued}"
        echo "queued    $name (${!queued})"
        return
    fi
    for parent in $parents; do
        parent="JOB_$parent"
        [[ -n "${!parent:-}" ]] && dep+=":${!parent}"
    done
    mkdir -p "$logs"
    id=$(sbatch --parsable --chdir="$WORKFLOW_DIR" --job-name="$name" \
        --output="$logs/%x_%j.out" \
        ${dep:+--dependency=afterok$dep --kill-on-invalid-dep=yes} \
        ${SBATCH_EXTRA[@]+"${SBATCH_EXTRA[@]}"} "$@" \
        --wrap "$SETUP bash $(printf %q "$script")")
    id=${id%%;*}
    printf -v "JOB_$key" %s "$id"
    echo "submitted $name ($id)"
}

"""


class GwaithSlurmExporter(GwaithBashExporter):
    """Write bash node scripts and a Slurm submission script.

    Options (the ``slurm`` section of the workflow configuration):

    ``setup``
        Shell commands run in each job before its node script, for example
        module loads. Defaults to activating the virtual environment active
        when the workflow was built, if any.
    ``sbatch_args``
        Extra ``sbatch`` arguments for every job.
    ``exclude``
        Node script names (without ``.sh``) not to submit, such as final
        scripts that do not apply to the data.
    ``default_resources``
        Resources for nodes that define none (the finalize scripts).
    """

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        options = dict(options or {})
        setup = options.get("setup")
        if setup is None:
            venv = os.environ.get("VIRTUAL_ENV")
            setup = [f"source {shlex.quote(venv)}/bin/activate"] if venv else []
        elif isinstance(setup, str):
            setup = [setup]
        self.setup: list[str] = [str(line) for line in setup]
        self.sbatch_args: list[str] = [str(arg) for arg in options.get("sbatch_args") or []]
        self.exclude: set[str] = {str(name) for name in options.get("exclude") or []}
        self.default_resources: dict[str, Any] = dict(options.get("default_resources") or {})

    def export(self, workflow: GwaithWorkflow, workflow_dir: Path) -> GwaithExportResult:
        result = super().export(workflow, workflow_dir)
        submit_script = self._write_submit_script(
            workflow, workflow_dir, result.node_scripts, result.finalize_scripts
        )
        return GwaithExportResult(
            manifest=result.manifest,
            master_script=submit_script,
            node_scripts=result.node_scripts,
            finalize_scripts=result.finalize_scripts,
        )

    def _jobs(
        self,
        workflow: GwaithWorkflow,
        node_scripts: dict[str, str],
        finalize_scripts: dict[str, str],
    ) -> list[tuple[str, Path, list[str], dict[str, Any]]]:
        """Return ``(key, script, parent keys, resources)`` in dependency order."""
        file_by_uid = _file_lookup(workflow)
        jobs: dict[str, tuple[Path, list[str], dict[str, Any]]] = {}
        for node in workflow.nodes:
            parents = sorted({
                file_by_uid[uid].produced_by
                for uid in node.uses
                if uid in file_by_uid and file_by_uid[uid].produced_by in node_scripts
            })
            jobs[node.uid] = (Path(node_scripts[node.uid]), parents, dict(node.resources))

        final_inputs = {
            "consolidate": [uid for uid in workflow.final_params.values() if uid],
            "final_noise": [workflow.final_residual_file],
        }
        for key, script in finalize_scripts.items():
            parents = sorted({
                file_by_uid[uid].produced_by
                for uid in final_inputs.get(key, [])
                if uid in file_by_uid and file_by_uid[uid].produced_by in jobs
            })
            jobs[f"final_{key}"] = (Path(script), parents, {})

        # Topological order, keeping the workflow's own order where possible.
        ordered: list[tuple[str, Path, list[str], dict[str, Any]]] = []
        placed: set[str] = set()
        remaining = list(jobs)
        while remaining:
            ready = [key for key in remaining if set(jobs[key][1]) <= placed]
            if not ready:
                raise ValueError(f"Dependency cycle among nodes: {remaining}")
            for key in ready:
                script, parents, resources = jobs[key]
                ordered.append((key, script, parents, resources))
                placed.add(key)
                remaining.remove(key)
        return ordered

    def _write_submit_script(
        self,
        workflow: GwaithWorkflow,
        workflow_dir: Path,
        node_scripts: dict[str, str],
        finalize_scripts: dict[str, str],
    ) -> str:
        setup = "".join(f"{line} && " for line in self.setup)
        lines = [_SUBMIT_HEADER, f"SETUP={shlex.quote(setup)}\n\n"]
        excluded: set[str] = set()
        for key, script, parents, resources in self._jobs(
            workflow, node_scripts, finalize_scripts
        ):
            if script.stem in self.exclude:
                excluded.add(key)
                # The marker tells gwaith_status the node is intentionally not run.
                Path(f"{script}.skipped").touch()
                logger.info("Not submitting excluded node %s", script.stem)
                continue
            skipped_parents = [p for p in parents if p in excluded]
            if skipped_parents:
                logger.warning("%s depends on excluded nodes %s", script.stem, skipped_parents)
            options = self._sbatch_options(resources or self.default_resources)
            relative = script.relative_to(workflow_dir)
            args = [_safe_name(key), str(relative), str(_log_dir(relative)),
                    " ".join(_safe_name(parent) for parent in parents),
                    *self.sbatch_args, *options]
            lines.append("submit " + shlex.join(args) + "\n")
        lines.append('\nsqueue -u "$USER" 2>/dev/null || true\n')
        path = workflow_dir / "submit_slurm.sh"
        _write_executable(path, "".join(lines))
        logger.debug("Wrote Slurm submission script %s", path)
        return str(path)

    @staticmethod
    def _sbatch_options(resources: dict[str, Any]) -> list[str]:
        options = []
        for key, flag in _RESOURCE_OPTIONS.items():
            if resources.get(key) not in (None, ""):
                options.append(f"{flag}={resources[key]}")
        if "memory" not in resources and resources.get("memory_mb"):
            options.append(f"--mem={resources['memory_mb']}M")
        return options


def _log_dir(script: Path) -> Path:
    """Return the log directory for a node script relative to the workflow.

    ``round_NNN/scripts/<node>_round_NNN.sh`` logs to ``round_NNN/<stream>``
    for stream fits and input preparation, otherwise ``round_NNN/<stage>``;
    final scripts log to ``final/<name>``.
    """
    name = _ROUND_SUFFIX.sub("", script.stem)
    name = re.sub(r"_fit$", "", name)
    match = re.fullmatch(r"prepare_(.+)_input", name)
    if match:
        name = match.group(1)
    return script.parent.parent / name
