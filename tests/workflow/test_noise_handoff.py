"""Tests for passing noise estimates from the noise stream to signal fits."""

from types import SimpleNamespace

from gwaith.workflow.generator import build_workflow_graph


def _config(noise_cfg):
    return SimpleNamespace(
        data={
            "workflow": {"rounds": 3, "data": "/data/input.hdf"},
            "executables": {"mbhb": "fit_mbhb", "noise": "fit_noise"},
            "mbhb": {"options": {}},
            "noise": noise_cfg,
        }
    )


def _fit_commands(workflow):
    nodes = {node.uid: node for node in workflow.nodes}
    return {
        node.round_index: (node.command, node.uses)
        for node in nodes.values()
        if node.stream == "mbhb"
    }


def _noise_paths(workflow):
    return {
        node.round_index: node.command[node.command.index("--output") + 1]
        for node in workflow.nodes
        if node.stream == "noise"
    }


def test_signal_fit_receives_previous_round_noise(tmp_path):
    workflow = build_workflow_graph(
        _config({"signal-arg": "--noise-file"}), workflow_dir=str(tmp_path)
    )
    fits = _fit_commands(workflow)
    noise_paths = _noise_paths(workflow)

    assert "--noise-file" not in fits[0][0]
    for round_index in (1, 2):
        command, _ = fits[round_index]
        flag_index = command.index("--noise-file")
        assert command[flag_index + 1] == noise_paths[round_index - 1]

    noise_uids = {
        file.round_index: file.uid for file in workflow.files if file.kind == "psd"
    }
    assert noise_uids[0] in fits[1][1]
    assert noise_uids[1] in fits[2][1]


def test_no_handoff_without_signal_arg(tmp_path):
    workflow = build_workflow_graph(_config({}), workflow_dir=str(tmp_path))
    for command, _ in _fit_commands(workflow).values():
        assert not any(part.startswith("--noise") for part in command)


def test_initial_noise_estimate_feeds_round_zero_fits(tmp_path):
    workflow = build_workflow_graph(
        _config({"signal-arg": "--noise-file", "initial": True}),
        workflow_dir=str(tmp_path),
    )
    nodes = {node.name: node for node in workflow.nodes}
    initial = nodes["initial_noise_round_000"]
    assert initial.command[:3] == ["fit_noise", "--data", "/data/input.hdf"]
    initial_path = initial.command[initial.command.index("--output") + 1]
    assert initial_path == str(tmp_path / "round_000" / "initial_noise.hdf")

    fits = _fit_commands(workflow)
    command, uses = fits[0]
    assert command[command.index("--noise-file") + 1] == initial_path
    assert initial.produces[0] in uses
    # Later rounds still use the previous round's estimate.
    noise_paths = _noise_paths(workflow)
    for round_index in (1, 2):
        command, _ = fits[round_index]
        assert command[command.index("--noise-file") + 1] == noise_paths[round_index - 1]


def test_initial_noise_runs_first_in_exports(tmp_path):
    import shlex
    from pathlib import Path

    from gwaith.workflow.exporters.bash_exporter import GwaithBashExporter
    from gwaith.workflow.exporters.slurm_exporter import GwaithSlurmExporter

    config = _config({"signal-arg": "--noise-file", "initial": True})
    workflow = build_workflow_graph(config, workflow_dir=str(tmp_path))
    GwaithBashExporter().export(workflow, tmp_path)
    first = (tmp_path / "job_state.tsv").read_text().splitlines()[0].split("\t")
    assert first[3] == "round_000/scripts/initial_noise_round_000.sh"

    result = GwaithSlurmExporter({}).export(workflow, tmp_path)
    calls = {}
    for line in Path(result.master_script).read_text().splitlines():
        if line.startswith("submit "):
            key, script, logs, parents, *_ = shlex.split(line)[1:]
            calls[Path(script).stem] = (key, logs, parents.split())
    initial_key, initial_logs, initial_parents = calls["initial_noise_round_000"]
    assert initial_parents == []
    assert initial_logs == "round_000/initial_noise"
    assert initial_key in calls["mbhb_fit_round_000"][2]


def test_no_initial_noise_by_default(tmp_path):
    workflow = build_workflow_graph(
        _config({"signal-arg": "--noise-file"}), workflow_dir=str(tmp_path)
    )
    assert not any(node.name.startswith("initial_noise") for node in workflow.nodes)
