"""Tests for per-round and final plotting nodes."""

from types import SimpleNamespace

import pytest

import shlex

from gwaith.workflow.exporters.slurm_exporter import GwaithSlurmExporter
from gwaith.workflow.generator import build_workflow_graph


def _config(mbhb_plotting=None, noise_plotting=None):
    noise = {"signal-arg": "noise-file"}
    if noise_plotting:
        noise["plotting"] = noise_plotting
    mbhb = {"options": {}}
    if mbhb_plotting:
        mbhb["plotting"] = mbhb_plotting
    return SimpleNamespace(data={
        "workflow": {"rounds": 3, "data": "/data/input.hdf"},
        "executables": {"mbhb": "fit_mbhb", "noise": "fit_noise"},
        "mbhb": mbhb,
        "noise": noise,
    })


def _plotting(workflow):
    return {node.uid: node for node in workflow.nodes if "plotting" in node.uid}


def _arg(command, flag):
    return [command[i + 1] for i, value in enumerate(command) if value == flag]


def test_round_and_final_plotting(tmp_path):
    workflow = build_workflow_graph(_config(
        mbhb_plotting={"round": {"executable": "mbhb_plot", "options": {"dpi": 80}},
                          "final": {"executable": "mbhb_plot_all"}},
        noise_plotting={"round": {"executable": "noise_plot"},
                           "final": {"executable": "noise_plot_all"}},
    ), workflow_dir=str(tmp_path))
    nodes = _plotting(workflow)
    files = {f.uid: f for f in workflow.files}
    by_uid = {n.uid: n for n in workflow.nodes}

    round_1 = nodes["node_mbhb_r001_plotting_round"]
    fit = by_uid["node_mbhb_r001_fit"]
    assert round_1.command[0] == "mbhb_plot"
    assert set(round_1.uses) == set(fit.produces)
    assert _arg(round_1.command, "--params") == [str(tmp_path / "round_001/mbhb/likelihood.yaml")]
    assert _arg(round_1.command, "--dpi") == ["80"]
    assert _arg(round_1.command, "--output-dir") == [str(tmp_path / "round_001/mbhb/plots")]
    # Each round's plotting depend only on that round's fit.
    assert {files[u].produced_by for u in round_1.uses} == {fit.uid}

    final = nodes["node_mbhb_final_plotting_final"]
    assert _arg(final.command, "--params") == [
        str(tmp_path / f"round_{r:03d}/mbhb/likelihood.yaml") for r in range(3)]

    assert _arg(final.command, "--output-dir") == [str(tmp_path / "final/mbhb/all_rounds_plots")]
    noise_0 = nodes["node_noise_r000_plotting_round"]
    assert _arg(noise_0.command, "--output-dir") == [str(tmp_path / "round_000/noise/plots")]
    # Script names, and so log and script files, are unique.
    names = [n.name for n in workflow.nodes]
    assert len(names) == len(set(names))
    assert _arg(noise_0.command, "--data") == ["/data/input.hdf"]
    assert "node_noise_final_plotting_round" in nodes
    noise_final = nodes["node_noise_final_plotting_final"]
    assert len(_arg(noise_final.command, "--noise-file")) == 4  # rounds 0-2 and final

    # Nothing consumes plotting.
    used = {u for n in workflow.nodes for u in n.uses}
    assert not any(f.produced_by in nodes for f in workflow.files if f.uid in used)
    assert all(
        set(e["plotting_nodes"]) <= set(nodes) for e in workflow.round_entries)


def test_no_plotting_by_default(tmp_path):
    workflow = build_workflow_graph(_config(), workflow_dir=str(tmp_path))
    assert not _plotting(workflow)


def test_plotting_need_an_executable(tmp_path):
    with pytest.raises(ValueError, match="needs an executable"):
        build_workflow_graph(_config(mbhb_plotting={"round": {}}), workflow_dir=str(tmp_path))


def test_slurm_plotting_depend_on_their_fit_only(tmp_path):
    workflow = build_workflow_graph(_config(
        mbhb_plotting={"round": {"executable": "mbhb_plot"}}), workflow_dir=str(tmp_path))
    result = GwaithSlurmExporter().export(workflow, tmp_path)
    calls = {}
    for line in open(result.master_script).read().splitlines():
        if line.startswith("submit "):
            key, script, _logs, parents, *_ = shlex.split(line)[1:]
            calls[script.rsplit("/", 1)[-1].removesuffix(".sh")] = (key, parents.split())
    assert calls["mbhb_plotting_round_000"][1] == [calls["mbhb_fit_round_000"][0]]
    # The next round's jobs do not wait for plotting.
    diag_key = calls["mbhb_plotting_round_000"][0]
    assert not any(diag_key in parents for _, parents in calls.values())


def test_initial_noise_plotting_lives_in_initial(tmp_path):
    config = _config(noise_plotting={"round": {"executable": "noise_plot"}})
    config.data["noise"]["initial"] = True
    workflow = build_workflow_graph(config, workflow_dir=str(tmp_path))
    initial = _plotting(workflow)["node_noise_initial_plotting_round"]
    assert initial.name == "noise_plotting_initial"
    assert _arg(initial.command, "--noise-file") == [str(tmp_path / "initial/noise.hdf")]
    assert _arg(initial.command, "--output-dir") == [str(tmp_path / "initial/noise/plots")]
    result = GwaithSlurmExporter().export(workflow, tmp_path)
    logs = {shlex.split(line)[2].rsplit("/", 1)[-1]: shlex.split(line)[3]
            for line in open(result.master_script).read().splitlines()
            if line.startswith("submit ")}
    assert logs["noise_plotting_initial.sh"] == "initial/noise"
    assert logs["noise_initial.sh"] == "initial/noise"
