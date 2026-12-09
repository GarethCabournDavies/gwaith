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


def _nodes(workflow):
    return {node.name: node for node in workflow.nodes}


def _parents(workflow, node):
    produced_by = {file.uid: file.produced_by for file in workflow.files}
    by_uid = {n.uid: n.name for n in workflow.nodes}
    return {by_uid[produced_by[uid]] for uid in node.uses
            if produced_by.get(uid) in by_uid}


def test_noise_runs_alongside_round_fits(tmp_path):
    workflow = build_workflow_graph(
        _config({"signal-arg": "--noise-file"}), workflow_dir=str(tmp_path)
    )
    nodes = _nodes(workflow)
    # Round 0's noise fits the input data; round r's the residual of round r-1.
    assert nodes["noise_round_000"].command[:3] == ["fit_noise", "--data", "/data/input.hdf"]
    assert _parents(workflow, nodes["noise_round_000"]) == set()
    for r in (1, 2):
        assert _parents(workflow, nodes[f"noise_round_{r:03d}"]) == {
            f"combined_residual_round_{r - 1:03d}"}
        fit_parents = _parents(workflow, nodes[f"mbhb_fit_round_{r:03d}"])
        assert f"noise_round_{r - 1:03d}" in fit_parents
        assert f"noise_round_{r:03d}" not in fit_parents
    assert not any(p.startswith("noise") for p in _parents(workflow, nodes["mbhb_fit_round_000"]))
    # The final estimate fits the last round's residual.
    final = nodes["noise_final"]
    assert _parents(workflow, final) == {"combined_residual_round_002"}
    assert final.round_index is None
    assert workflow.final_noise_file == final.produces[0]
    assert final.command[-1] == str(tmp_path / "final" / "noise.hdf")


def test_initial_noise_feeds_round_zero_fits(tmp_path):
    workflow = build_workflow_graph(
        _config({"signal-arg": "--noise-file", "initial": True}),
        workflow_dir=str(tmp_path),
    )
    nodes = _nodes(workflow)
    # Round 0's noise keeps the initial-noise script and output names.
    assert "noise_round_000" not in nodes
    noise0 = nodes["initial_noise_round_000"]
    assert noise0.command[:3] == ["fit_noise", "--data", "/data/input.hdf"]
    assert noise0.command[-1] == str(tmp_path / "round_000" / "initial_noise.hdf")
    fits = _fit_commands(workflow)
    noise_paths = _noise_paths(workflow)
    # Rounds 0 and 1 both use round 0's estimate; round 2 uses round 1's.
    for round_index, source in ((0, 0), (1, 0), (2, 1)):
        command, _ = fits[round_index]
        assert command[command.index("--noise-file") + 1] == noise_paths[source]


def test_noise_runs_first_in_exports(tmp_path):
    import shlex
    from pathlib import Path

    from gwaith.workflow.exporters.bash_exporter import GwaithBashExporter
    from gwaith.workflow.exporters.slurm_exporter import GwaithSlurmExporter

    config = _config({"signal-arg": "--noise-file", "initial": True})
    workflow = build_workflow_graph(config, workflow_dir=str(tmp_path))
    GwaithBashExporter().export(workflow, tmp_path)
    order = [line.split("\t")[3] for line in
             (tmp_path / "job_state.tsv").read_text().splitlines()]
    assert order[0] == "round_000/scripts/initial_noise_round_000.sh"
    assert order[-2:] == ["final/scripts/noise_final.sh",
                          "final/scripts/finalize_consolidate_params.sh"]

    result = GwaithSlurmExporter({}).export(workflow, tmp_path)
    calls = {}
    for line in Path(result.master_script).read_text().splitlines():
        if line.startswith("submit "):
            key, script, logs, parents, *_ = shlex.split(line)[1:]
            calls[Path(script).stem] = (key, logs, parents.split())
    key0, logs0, parents0 = calls["initial_noise_round_000"]
    assert parents0 == []
    assert logs0 == "round_000/initial_noise"
    assert key0 in calls["mbhb_fit_round_000"][2]
    assert calls["noise_round_001"][2] == [calls["combined_residual_round_000"][0]]
    assert calls["noise_final"][1] == "final/noise_final"
