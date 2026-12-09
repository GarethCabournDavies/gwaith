"""Tests for sub-workflow nodes: generation, exporters and status."""

import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

from gwaith.workflow import status
from gwaith.workflow.exporters.bash_exporter import GwaithBashExporter
from gwaith.workflow.exporters.slurm_exporter import GwaithSlurmExporter
from gwaith.workflow.generator import build_workflow_graph

SUBMIT_OUTPUT = "Submitted segment array 11 and collect job 12"


def _fake_tool(tmp_path, writes_completion):
    """Write a noise executable that prints job IDs like a scheduler tool."""
    tool = tmp_path / "bin" / "noise_submit"
    tool.parent.mkdir(exist_ok=True)
    touch = 'mkdir -p "$(dirname "$out")"; touch "$out.combined"' if writes_completion else ""
    tool.write_text(
        "#!/usr/bin/env bash\n"
        'while [[ $# -gt 0 ]]; do [[ $1 == --output ]] && out=$2; shift; done\n'
        f"{touch}\necho {shlex.quote(SUBMIT_OUTPUT)}\n"
    )
    tool.chmod(0o755)
    return tool


def _workflow(tmp_path, tool="fit_noise", rounds=2):
    config = SimpleNamespace(data={
        "workflow": {"rounds": rounds, "data": "/data/input.hdf"},
        "executables": {"mbhb_0": "fit", "noise": str(tool)},
        "mbhb_0": {"options": {}},
        "noise": {
            "signal-arg": "noise-file",
            "subworkflow": {"completion": "{output}.combined", "poll-interval": 1},
        },
    })
    return build_workflow_graph(config, workflow_dir=str(tmp_path / "wf"))


def _noise_node(workflow, round_index=0):
    return next(n for n in workflow.nodes
                if n.stream == "noise" and n.round_index == round_index)


def _run(script, env=None):
    return subprocess.run(["bash", str(script)], capture_output=True, text=True,
                          env={**os.environ, **(env or {})})


def test_generator_resolves_completion(tmp_path):
    node = _noise_node(_workflow(tmp_path))
    output = node.command[node.command.index("--output") + 1]
    assert node.subworkflow["completion"] == f"{output}.combined"
    assert node.subworkflow["poll_interval"] == 1


def test_noise_without_subworkflow_runs_in_job(tmp_path):
    config = SimpleNamespace(data={
        "workflow": {"rounds": 1, "data": "/data/input.hdf"},
        "executables": {"mbhb_0": "fit", "noise": "fit_noise"},
        "mbhb_0": {"options": {}},
    })
    workflow = build_workflow_graph(config, workflow_dir=str(tmp_path))
    assert _noise_node(workflow).subworkflow is None


def test_slurm_exporter_submits_subworkflow_with_finish_job(tmp_path):
    workflow = _workflow(tmp_path)
    result = GwaithSlurmExporter({"setup": []}).export(workflow, tmp_path / "wf")
    submit = Path(result.master_script).read_text()
    noise_script = Path(result.node_scripts[_noise_node(workflow).uid])
    noise_line = next(line for line in submit.splitlines()
                      if line.startswith("submit_subworkflow "))
    assert shlex.split(noise_line)[2].endswith(noise_script.name)
    assert "scontrol release" in submit
    # Nodes that use the noise estimate still list the noise node as parent.
    fit1 = next(line for line in submit.splitlines()
                if line.startswith("submit ") and "mbhb_0_fit_round_001" in line)
    assert any("noise" in key for key in shlex.split(fit1)[4].split())
    finish = noise_script.with_name(f"{noise_script.stem}_finish.sh")
    assert finish.exists()

    completion = Path(_noise_node(workflow).subworkflow["completion"])
    completion.parent.mkdir(parents=True, exist_ok=True)
    assert _run(finish).returncode == 1
    assert Path(f"{noise_script}.failed").exists()
    completion.touch()
    assert _run(finish).returncode == 0
    assert Path(f"{noise_script}.done").exists()


def test_bash_node_waits_for_completion(tmp_path):
    workflow = _workflow(tmp_path, _fake_tool(tmp_path, writes_completion=True))
    result = GwaithBashExporter().export(workflow, tmp_path / "wf")
    script = Path(result.node_scripts[_noise_node(workflow).uid])
    run = _run(script)
    assert run.returncode == 0, run.stderr
    assert Path(f"{script}.submitted").read_text().split() == ["11", "12"]
    assert Path(f"{script}.done").exists()


def test_bash_node_fails_when_subworkflow_ends_without_output(tmp_path):
    workflow = _workflow(tmp_path, _fake_tool(tmp_path, writes_completion=False))
    result = GwaithBashExporter().export(workflow, tmp_path / "wf")
    script = Path(result.node_scripts[_noise_node(workflow).uid])
    # squeue reports no jobs, so the sub-workflow has left the queue.
    bin_dir = tmp_path / "bin"
    (bin_dir / "squeue").write_text("#!/bin/sh\nexit 0\n")
    (bin_dir / "squeue").chmod(0o755)
    run = _run(script, {"PATH": f"{bin_dir}:{os.environ['PATH']}"})
    assert run.returncode != 0
    assert Path(f"{script}.failed").exists()


def test_slurm_launcher_points_finish_job_at_final_job(tmp_path):
    workflow = _workflow(tmp_path, _fake_tool(tmp_path, writes_completion=False))
    result = GwaithSlurmExporter({"setup": []}).export(workflow, tmp_path / "wf")
    script = Path(result.node_scripts[_noise_node(workflow).uid])
    bin_dir = tmp_path / "bin"
    log = tmp_path / "scontrol.log"
    (bin_dir / "scontrol").write_text(f'#!/bin/sh\necho "$@" > {log}\n')
    (bin_dir / "scontrol").chmod(0o755)
    finish_file = tmp_path / "finish_job"
    finish_file.write_text("99\n")
    run = _run(script, {"PATH": f"{bin_dir}:{os.environ['PATH']}",
                        "GWAITH_FINISH_JOB_FILE": str(finish_file)})
    assert run.returncode == 0, run.stderr
    assert log.read_text().split() == ["update", "JobId=99", "Dependency=afterany:12"]
    # The finish job, not the launcher, records the result.
    assert not Path(f"{script}.done").exists()
    assert not Path(f"{script}.running").exists()


def test_array_size():
    assert status._array_size("12") == 1
    assert status._array_size("12_3") == 1
    assert status._array_size("12_[1-2,5]") == 3
    assert status._array_size("12_[0-39%8]") == 40


def test_status_lists_each_subworkflow_job(tmp_path, monkeypatch):
    workflow = _workflow(tmp_path, rounds=1)
    result = GwaithBashExporter().export(workflow, tmp_path / "wf")
    script = Path(result.node_scripts[_noise_node(workflow).uid])
    Path(f"{script}.submitted").write_text("11\n12\n13\n")
    sacct = ("11_0|lisa-noise-run|COMPLETED|00:10:00\n"
             "11_[1-4]|lisa-noise-run|PENDING|00:00:00\n"
             "12|lisa-noise-collect|PENDING|00:00:00\n")
    # squeue's pending range overlaps sacct's; squeue wins for queued arrays.
    squeue = ("11_1|lisa-noise-run|RUNNING|00:01:00\n"
              "11_[2-4]|lisa-noise-run|PENDING|0:00\n"
              "12|lisa-noise-collect|PENDING|0:00\n")
    monkeypatch.setattr(status, "_run",
                        lambda command: sacct if command[0] == "sacct" else squeue)

    statuses, rounds = status.node_statuses(tmp_path / "wf", queued=[], history=[])
    noise = next(s for s in statuses if s.name == script.stem)
    assert noise.state == status.RUNNING
    run, collect, missing = noise.subworkflow
    assert run.name == "lisa-noise-run" and run.state == status.RUNNING
    assert run.tasks == {"PEND": 3, "RUN": 1, "DONE": 1, "FAIL": 0}
    assert (collect.name, collect.state, collect.tasks) == (
        "lisa-noise-collect", status.PENDING, None)
    assert missing.state == status.UNSUBMITTED
    text = status.render(statuses, rounds)
    assert "\u2514 lisa-noise-run  [5 tasks: PEND 3 RUN 1 DONE 1 FAIL 0, 20.0% done]" in text
    assert "\u2514 lisa-noise-collect" in text

    # Without Slurm queries each job ID still has its own row.
    statuses, rounds = status.node_statuses(tmp_path / "wf")
    text = status.render(statuses, rounds)
    assert all(f"{job_id}  " in text for job_id in ("11", "12", "13"))
