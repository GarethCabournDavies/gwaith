"""Tests for the Slurm workflow exporter."""

import shlex
from pathlib import Path
from types import SimpleNamespace

from gwaith.workflow.exporters import get_exporter
from gwaith.workflow.exporters.slurm_exporter import GwaithSlurmExporter, _log_dir
from gwaith.workflow.generator import build_workflow_graph


def _workflow(tmp_path, rounds=2):
    config = SimpleNamespace(
        data={
            "workflow": {"rounds": rounds, "data": "/data/input.hdf"},
            "executables": {"mbhb_0": "fit", "mbhb_3": "fit", "noise": "fit_noise"},
            "mbhb_0": {"options": {}, "resources": {"cpus": 8, "memory": "32G",
                                                   "walltime": "24:00:00"}},
            "mbhb_3": {"options": {}},
            "noise": {"signal-arg": "noise-file",
                      "resources": {"cpus": 4, "memory_mb": 16384}},
        }
    )
    return build_workflow_graph(config, workflow_dir=str(tmp_path))


def _submit_calls(path):
    calls = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("submit "):
            key, script, logs, parents, *options = shlex.split(line)[1:]
            calls[Path(script).stem] = (key, logs, parents.split(), options)
    return calls


def test_get_exporter_returns_slurm_exporter():
    exporter = get_exporter("slurm", {"setup": "module load gsl"})
    assert isinstance(exporter, GwaithSlurmExporter)
    assert exporter.setup == ["module load gsl"]


def test_submit_script_dependencies_resources_and_logs(tmp_path):
    exporter = GwaithSlurmExporter({
        "setup": ["module load gsl/2.8"],
        "sbatch_args": ["--account=lisa"],
        "exclude": ["noise_final"],
        "default_resources": {"cpus": 1, "walltime": "00:30:00"},
    })
    result = exporter.export(_workflow(tmp_path), tmp_path)
    assert result.master_script == str(tmp_path / "submit_slurm.sh")
    calls = _submit_calls(result.master_script)
    keys = {name: call[0] for name, call in calls.items()}

    fit0 = calls["mbhb_0_fit_round_000"]
    assert fit0[1] == "round_000/mbhb_0"
    assert fit0[2] == []
    assert {"--account=lisa", "--cpus-per-task=8", "--mem=32G",
            "--time=24:00:00"} <= set(fit0[3])
    assert "--mem=16384M" in calls["noise_round_000"][3]
    assert calls["noise_round_000"][1] == "round_000/noise"

    residual = calls["combined_residual_round_000"]
    assert set(residual[2]) == {keys["mbhb_0_fit_round_000"], keys["mbhb_3_fit_round_000"]}
    prep = calls["prepare_mbhb_0_input_round_000"]
    assert prep[1] == "round_000/mbhb_0"
    assert keys["mbhb_3_fit_round_000"] in prep[2]
    fit1 = calls["mbhb_0_fit_round_001"]
    assert keys["prepare_mbhb_0_input_round_000"] in fit1[2]
    assert keys["noise_round_000"] in fit1[2]

    final = calls["finalize_consolidate_params"]
    assert final[1] == "final/finalize_consolidate_params"
    assert "--time=00:30:00" in final[3]
    assert "noise_final" not in calls
    assert (tmp_path / "final/scripts/noise_final.sh.skipped").exists()
    from gwaith.workflow.status import node_statuses

    names = {s.name for s in node_statuses(tmp_path)[0]}
    assert "noise_final" not in names
    assert "finalize_consolidate_params" in names

    # Every job is submitted after the jobs it depends on.
    order = list(calls)
    for name, (_, _, parents, _) in calls.items():
        for parent in parents:
            parent_name = next(n for n, c in calls.items() if c[0] == parent)
            assert order.index(parent_name) < order.index(name)
    assert "module load gsl/2.8 && " in Path(result.master_script).read_text()


def test_default_setup_activates_build_virtualenv(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/opt/venv")
    assert GwaithSlurmExporter().setup == ["source /opt/venv/bin/activate"]
    monkeypatch.delenv("VIRTUAL_ENV")
    assert GwaithSlurmExporter().setup == []


def test_log_dir_names():
    assert _log_dir(Path("round_002/scripts/mbhb_17_fit_round_002.sh")) == Path(
        "round_002/mbhb_17")
    assert _log_dir(Path("round_000/scripts/prepare_mbhb_1_input_round_000.sh")) == Path(
        "round_000/mbhb_1")
    assert _log_dir(Path("round_000/scripts/noise_round_000.sh")) == Path("round_000/noise")
    assert _log_dir(Path("round_001/scripts/noise_plotting_round_001.sh")) == Path("round_001/noise")
    assert _log_dir(Path("round_001/scripts/mbhb_3_plotting_round_001.sh")) == Path("round_001/mbhb_3")
    assert _log_dir(Path("final/scripts/mbhb_3_plotting_all_rounds.sh")) == Path("final/mbhb_3")
