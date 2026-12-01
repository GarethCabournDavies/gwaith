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
