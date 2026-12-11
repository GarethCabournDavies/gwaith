"""Status of an exported GWAITH workflow.

Node scripts record their own state with markers next to the script:
``<script>.running`` while running, then ``<script>.done`` or
``<script>.failed``; nodes an exporter chose not to run have
``<script>.skipped`` and are left out. These give the state whichever runner executed the node.
With Slurm queries enabled, ``squeue`` adds pending and running jobs (matched by
job name, which is the script name, and by workflow directory) and ``sacct``
identifies jobs that ended without writing a marker, for example when killed
at their time limit.

Sub-workflow nodes (whose command submits its own jobs) list the job IDs
they submitted in ``<script>.submitted``; the node runs until its finish job
(``<script>_finish``) records ``.done`` or ``.failed``. The table lists each
sub-workflow job on an indented row beneath its node; with Slurm queries
enabled each row gives the job's name, state and elapsed time, and array
jobs their task counts.
"""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

from .helpers import INITIAL_ROUND

logger = logging.getLogger("gwaith.workflow.status")

UNSUBMITTED = "UNSUB"
PENDING = "PEND"
RUNNING = "RUN"
DONE = "DONE"
FAILED = "FAIL"
STATES = (UNSUBMITTED, PENDING, RUNNING, DONE, FAILED)

# Slurm job states grouped into workflow node states.
_SLURM_STATES = {
    "PENDING": PENDING,
    "CONFIGURING": PENDING,
    "REQUEUED": PENDING,
    "RESV_DEL_HOLD": PENDING,
    "REQUEUE_HOLD": PENDING,
    "REQUEUE_FED": PENDING,
    "SUSPENDED": PENDING,
    "RUNNING": RUNNING,
    "COMPLETING": RUNNING,
    "STAGE_OUT": RUNNING,
    "SIGNALING": RUNNING,
    "COMPLETED": DONE,
}


@dataclass
class SlurmJob:
    """One Slurm job record."""

    job_id: str
    name: str
    state: str
    elapsed: str
    workdir: str = ""
    reason: str = ""


@dataclass
class SubworkflowJob:
    """One job a sub-workflow submitted; an array job counts its tasks."""

    job_id: str
    name: str
    state: str
    slurm_state: str
    elapsed: str
    # Task counts by node state for array jobs, else None.
    tasks: dict[str, int] | None = None


@dataclass
class NodeStatus:
    """Current state of one workflow node."""

    name: str
    round_index: int | None
    script: Path
    state: str
    job: SlurmJob | None = None
    # Job IDs a sub-workflow node submitted, the last being its final job.
    subjobs: list[str] | None = None
    # One entry per submitted sub-workflow job, when Slurm was queried.
    subworkflow: list[SubworkflowJob] | None = None

    @property
    def round_label(self) -> str:
        if self.round_index is None:
            return "final"
        if self.round_index == INITIAL_ROUND:
            return "initial"
        return f"{self.round_index:03d}"


def workflow_nodes(workflow_dir: Path) -> tuple[list[tuple[str, int | None, Path]], int]:
    """Return ``(name, round, script)`` for every node and the number of rounds."""
    manifest_path = workflow_dir / "workflow_manifest.yaml"
    nodes: list[tuple[str, int | None, Path]] = []
    rounds = 0
    if manifest_path.is_file():
        manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        rounds = int(manifest.get("workflow", {}).get("rounds") or 0)
        for node in manifest.get("nodes", {}).values():
            if node.get("script"):
                nodes.append((Path(node["script"]).stem, node.get("round"), Path(node["script"])))
        for script in (manifest.get("final", {}).get("scripts") or {}).values():
            nodes.append((Path(script).stem, None, Path(script)))
        logger.debug("Read %d nodes from %s", len(nodes), manifest_path)
    else:
        logger.debug("No manifest in %s; scanning node scripts", workflow_dir)
        for script in sorted(workflow_dir.glob("round_*/scripts/*.sh")):
            if script.stem.endswith("_finish"):
                continue
            round_index = int(script.parent.parent.name.split("_")[-1])
            rounds = max(rounds, round_index + 1)
            nodes.append((script.stem, round_index, script))
        for script in sorted(workflow_dir.glob("initial/scripts/*.sh")):
            if not script.stem.endswith("_finish"):
                nodes.append((script.stem, INITIAL_ROUND, script))
        for script in sorted(workflow_dir.glob("final/scripts/*.sh")):
            nodes.append((script.stem, None, script))
    return nodes, rounds


def slurm_available() -> bool:
    """Return True if the Slurm query commands are on PATH."""
    return shutil.which("squeue") is not None


def _run(command: list[str]) -> str:
    """Run a Slurm query command and return its output, or '' if it fails."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        logger.warning("Could not run %s: %s", command[0], error)
        return ""
    return result.stdout


def query_squeue(user: str) -> list[SlurmJob]:
    """Return the user's queued and running jobs."""
    output = _run(["squeue", "-u", user, "-h", "-o", "%i|%j|%T|%M|%Z|%r"])
    jobs = []
    for line in output.splitlines():
        parts = line.split("|")
        if len(parts) == 6:
            jobs.append(SlurmJob(*parts))
    return jobs


def query_sacct(user: str, since: str) -> list[SlurmJob]:
    """Return the user's job records since *since*, oldest first."""
    output = _run([
        "sacct", "-u", user, "-X", "-n", "-P", "-S", since,
        "--format=JobID,JobName%200,State,Elapsed,WorkDir",
    ])
    jobs = []
    for line in output.splitlines():
        parts = line.split("|")
        if len(parts) == 5:
            # sacct reports e.g. "CANCELLED by 123"; keep the state word.
            parts[2] = parts[2].split()[0] if parts[2] else ""
            jobs.append(SlurmJob(*parts))
    return jobs


def _array_size(job_id: str) -> int:
    """Return how many tasks a job ID stands for, e.g. 3 for ``12_[1-2,5]``."""
    match = re.search(r"_\[([^]]*)\]$", job_id)
    if not match:
        return 1
    count = 0
    for part in match.group(1).split("%")[0].split(","):
        low, _, high = part.partition("-")
        count += int(high) - int(low) + 1 if high else 1
    return count


def _job_state(records: list[SlurmJob]) -> str:
    """Combine the records of one job (or its array tasks) into a node state."""
    states = {_SLURM_STATES.get(job.state, FAILED) for job in records}
    for state in (FAILED, RUNNING, PENDING):
        if state in states:
            return state if state != PENDING or states == {PENDING} else RUNNING
    return DONE


def query_subworkflow(job_ids: list[str]) -> list[SubworkflowJob]:
    """Return the state of each job a sub-workflow submitted.

    ``squeue`` gives queued and running jobs; ``sacct`` gives those that
    have left the queue. Array tasks are counted individually.
    """
    if not job_ids:
        return []
    ids = ",".join(job_ids)
    records: dict[str, SlurmJob] = {}
    for line in _run(["sacct", "-X", "-n", "-P", "-j", ids,
                      "--format=JobID,JobName%200,State,Elapsed"]).splitlines():
        parts = line.split("|")
        if len(parts) == 4:
            parts[2] = parts[2].split()[0] if parts[2] else ""
            records[parts[0]] = SlurmJob(*parts)
    queued = [SlurmJob(*parts) for parts in (
        line.split("|") for line in
        _run(["squeue", "-h", "-j", ids, "-o", "%i|%j|%T|%M"]).splitlines()
    ) if len(parts) == 4]
    # squeue is current for queued jobs: drop sacct's pending task ranges for
    # arrays still in the queue, which may overlap squeue's.
    in_queue = {job.job_id.split("_")[0] for job in queued}
    records = {key: job for key, job in records.items()
               if not ("[" in key and key.split("_")[0] in in_queue)}
    records.update({job.job_id: job for job in queued})
    jobs = []
    for job_id in job_ids:
        group = [job for key, job in records.items()
                 if key == job_id or key.startswith(f"{job_id}_")]
        if not group:
            jobs.append(SubworkflowJob(job_id, "-", UNSUBMITTED, "-", "-"))
            continue
        is_array = any(job.job_id != job_id for job in group)
        tasks = None
        if is_array:
            tasks = dict.fromkeys(STATES[1:], 0)
            for job in group:
                if job.job_id == job_id:
                    continue
                tasks[_SLURM_STATES.get(job.state, FAILED)] += _array_size(job.job_id)
        jobs.append(SubworkflowJob(
            job_id, group[0].name, _job_state(group),
            "-" if is_array else group[0].state,
            "-" if is_array else group[0].elapsed, tasks,
        ))
    logger.debug("Sub-workflow jobs %s: %s", job_ids, jobs)
    return jobs


def _same_dir(job: SlurmJob, workflow_dir: Path) -> bool:
    if not job.workdir:
        return True
    try:
        return Path(job.workdir).resolve() == workflow_dir.resolve()
    except OSError:
        return False


def node_statuses(
    workflow_dir: Path,
    queued: list[SlurmJob] | None = None,
    history: list[SlurmJob] | None = None,
) -> tuple[list[NodeStatus], int]:
    """Combine node markers and, if given, Slurm records into node states.

    ``queued`` and ``history`` are ``None`` when Slurm is not in use; markers
    alone then decide each state.
    """
    nodes, rounds = workflow_nodes(workflow_dir)
    use_slurm = queued is not None
    # Later records replace earlier ones, so each name maps to its latest job.
    latest_history = {
        job.name: job for job in history or [] if _same_dir(job, workflow_dir)
    }
    in_queue = {job.name: job for job in queued or [] if _same_dir(job, workflow_dir)}
    statuses = []
    for name, round_index, script in nodes:
        if Path(f"{script}.skipped").exists():
            logger.debug("Node %s is excluded from this run", name)
            continue
        submitted = Path(f"{script}.submitted")
        subjobs = submitted.read_text().split() if submitted.exists() else None
        # A sub-workflow node waits on its finish job once launched.
        queued_job = in_queue.get(name) or in_queue.get(f"{name}_finish")
        past_job = latest_history.get(name)
        job = queued_job or past_job
        if Path(f"{script}.done").exists():
            state = DONE
        elif Path(f"{script}.failed").exists():
            state = FAILED
        elif queued_job is not None:
            state = _SLURM_STATES.get(queued_job.state, PENDING)
        elif Path(f"{script}.running").exists():
            # Under Slurm, a running marker with no queued job means the job
            # was killed before it could record its result.
            ended = use_slurm and past_job is not None
            state = FAILED if ended and _SLURM_STATES.get(past_job.state) != DONE else RUNNING
        elif subjobs is not None:
            state = RUNNING
        elif past_job is not None:
            state = _SLURM_STATES.get(past_job.state, FAILED)
        else:
            state = UNSUBMITTED
        if queued_job is not None and queued_job.name.endswith("_finish") and subjobs is not None:
            # The finish job waits on the sub-workflow, which is running.
            state = RUNNING
        subworkflow = query_subworkflow(subjobs) if use_slurm and subjobs else None
        logger.debug("Node %s: %s", name, state)
        statuses.append(NodeStatus(name, round_index, script, state, job, subjobs, subworkflow))
    return statuses, rounds


def current_round(statuses: list[NodeStatus], rounds: int) -> int:
    """Return the 1-based round in progress (the first round not finished).

    0 means the initial round is in progress.
    """
    for round_index in (INITIAL_ROUND, *range(rounds)):
        if any(s.state != DONE for s in statuses if s.round_index == round_index):
            return round_index + 1
    return rounds


def active_round(statuses: list[NodeStatus], rounds: int) -> int | None:
    """Return the 0-based index of the first unfinished round.

    ``None`` means every round is finished, so the final nodes are active;
    ``INITIAL_ROUND`` that the initial round is.
    """
    for round_index in (INITIAL_ROUND, *range(rounds)):
        if any(s.state != DONE for s in statuses if s.round_index == round_index):
            return round_index
    return None


def workflow_state(statuses: list[NodeStatus]) -> str:
    """Summarise the whole workflow in one word."""
    states = {status.state for status in statuses}
    if states <= {DONE}:
        return "Success"
    if states & {PENDING, RUNNING}:
        return "Running"
    if FAILED in states:
        return "Failure"
    if states <= {UNSUBMITTED}:
        return "Not submitted"
    return "Stalled"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(str(cell).ljust(width) for cell, width in zip(row, widths)).rstrip()
             for row in [header, *rows]]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return lines


def _subworkflow_rows(status: NodeStatus) -> list[list[str]]:
    """Return one indented table row per job of a sub-workflow node."""
    if status.subworkflow is None:
        return [[job_id, "-", "-", "-", "", "  \u2514 sub-workflow job"]
                for job_id in status.subjobs or []]
    rows = []
    for job in status.subworkflow:
        label = f"  \u2514 {job.name}"
        if job.tasks is not None:
            total = sum(job.tasks.values())
            counts = " ".join(f"{state} {job.tasks[state]}" for state in STATES[1:])
            percent = 100 * job.tasks[DONE] / total if total else 0.0
            label += f"  [{total} tasks: {counts}, {percent:.1f}% done]"
        rows.append([job.job_id, job.state, job.slurm_state, job.elapsed, "", label])
    return rows


def render(
    statuses: list[NodeStatus],
    rounds: int,
    long: bool = False,
    hide_pending: bool = False,
    all_rounds: bool = False,
    summary_only: bool = False,
    checked_at: str | None = None,
) -> str:
    """Render the job table and per-round summary as text.

    The table lists the active round only (see :func:`active_round`) unless
    ``all_rounds``, and is left out with ``summary_only``; the summary always
    covers every round. ``checked_at`` (the time the state was read) is
    appended to the final "Round X of Y" line.
    """
    shown = statuses if long else [
        s for s in statuses if s.state in (PENDING, RUNNING, FAILED)
    ]
    if not all_rounds:
        active = active_round(statuses, rounds)
        shown = [s for s in shown if s.round_index == active]
    # Pending nodes still count in the summary when left out of the table.
    if hide_pending:
        shown = [s for s in shown if s.state != PENDING]
    lines: list[str] = []
    if shown and not summary_only:
        rows = []
        for s in shown:
            rows.append([
                s.job.job_id if s.job else "-",
                s.state,
                s.job.state if s.job else "-",
                s.job.elapsed if s.job else "-",
                s.round_label,
                s.name + (f"  ({s.job.reason})" if s.job and s.job.reason
                          and s.state == PENDING and s.job.reason != "None" else ""),
            ])
            if s.subjobs:
                rows.extend(_subworkflow_rows(s))
        lines += _table(["JOBID", "NODE", "SLURM", "ELAPSED", "ROUND", "NAME"], rows)
        lines.append("")

    labels = ["initial"] + [f"{i:03d}" for i in range(rounds)] + ["final"]
    summary = []
    for label in labels:
        group = [s for s in statuses if s.round_label == label]
        if not group:
            continue
        counts = [sum(s.state == state for s in group) for state in STATES]
        summary.append([label, *map(str, counts), f"{100 * counts[3] / len(group):.1f}"])
    totals = [sum(s.state == state for s in statuses) for state in STATES]
    percent = 100 * totals[3] / len(statuses) if statuses else 0.0
    summary.append(["TOTAL", *map(str, totals), f"{percent:.1f}"])
    lines += _table(["ROUND", *STATES, "%DONE"], summary)
    lines.append("")
    round_now = current_round(statuses, rounds)
    round_text = "Initial round" if round_now == 0 else f"Round {round_now} of {rounds}"
    lines.append(f"{round_text}  |  "
                 f"{totals[3]} of {len(statuses)} nodes done ({percent:.1f}%)  |  "
                 f"Workflow: {workflow_state(statuses)}"
                 + (f"  |  {checked_at}" if checked_at else ""))
    return "\n".join(lines)
