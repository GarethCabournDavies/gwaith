"""Tests for the on-disk layout of workflow outputs."""

from pathlib import Path
from types import SimpleNamespace

from gwaith.workflow.exporters.bash_exporter import GwaithBashExporter
from gwaith.workflow.generator import build_workflow_graph


def _workflow(tmp_path):
    config = SimpleNamespace(
        data={
            "workflow": {"rounds": 2, "data": "/data/input.hdf"},
            "executables": {"mbhb": "fit_mbhb", "noise": "fit_noise"},
            "mbhb": {"options": {}},
            "noise": {},
        }
    )
    return build_workflow_graph(config, workflow_dir=str(tmp_path))


def test_stream_outputs_live_in_round_stream_directories(tmp_path):
    workflow = _workflow(tmp_path)
    paths = {
        (file.kind, file.stream, file.round_index): Path(file.local_path)
        for file in workflow.files
        if file.round_index is not None
    }
    for (kind, stream, round_index), path in paths.items():
        round_dir = tmp_path / f"round_{round_index:03d}"
        assert not path.name.startswith("round_"), path
        if stream in ("central", "noise"):
            assert path.parent == round_dir, path
        else:
            assert path.parent == round_dir / stream, path
    assert paths[("likelihood", "mbhb", 0)] == tmp_path / "round_000/mbhb/likelihood.yaml"
    assert paths[("combined_residual", "central", 1)] == (
        tmp_path / "round_001/combined_residual.hdf"
    )


def test_node_scripts_create_output_directories(tmp_path):
    workflow = _workflow(tmp_path)
    result = GwaithBashExporter().export(workflow, tmp_path)
    fit_scripts = [
        Path(path) for path in result.node_scripts.values() if "mbhb_fit" in path
    ]
    assert fit_scripts
    for script in fit_scripts:
        text = script.read_text()
        round_dir = script.parent.parent
        assert f"mkdir -p {round_dir / 'mbhb'}" in text
        assert text.index("mkdir -p") < text.index("fit_mbhb")
