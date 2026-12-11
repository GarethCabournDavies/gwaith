"""Tests for the Slurm workflow status display."""

import re
from pathlib import Path
from types import SimpleNamespace

from gwaith.workflow import status
from gwaith.workflow.exporters.bash_exporter import GwaithBashExporter
from gwaith.workflow.generator import build_workflow_graph
from gwaith.workflow.status import SlurmJob, node_statuses, render


def _export(tmp_path, rounds=2, noise=None):
    config = SimpleNamespace(
        data={
            "workflow": {"rounds": rounds, "data": "/data/input.hdf"},
            "executables": {"mbhb": "fit_mbhb", "noise": "fit_noise"},
            "mbhb": {"options": {}},
            "noise": noise or {},
        }
    )
    workflow = build_workflow_graph(config, workflow_dir=str(tmp_path))
    GwaithBashExporter().export(workflow, tmp_path)
    return {Path(p).stem: Path(p) for p in tmp_path.glob("*/scripts/*.sh")}


def _job(job_id, name, state, workdir, reason=""):
    return SlurmJob(job_id, name, state, "0:10", str(workdir), reason)


def test_states_from_done_markers_queue_and_history(tmp_path):
    scripts = _export(tmp_path)
    fit0, fit1 = "mbhb_fit_round_000", "mbhb_fit_round_001"
    residual0 = "combined_residual_round_000"
    noise0 = "noise_round_000"
    Path(f"{scripts[fit0]}.done").touch()
    queued = [
        _job("11", residual0, "RUNNING", tmp_path),
        _job("12", noise0, "PENDING", tmp_path, "Dependency"),
        # Same name in another workflow directory is ignored.
        _job("99", fit1, "RUNNING", tmp_path / "other"),
    ]
    history = [
        _job("5", fit1, "COMPLETED", tmp_path),
        _job("6", fit1, "FAILED", tmp_path),
    ]
    statuses, rounds = node_statuses(tmp_path, queued, history)
    by_name = {s.name: s for s in statuses}

    assert rounds == 2
    assert by_name[fit0].state == status.DONE
    assert by_name[residual0].state == status.RUNNING
    assert by_name[noise0].state == status.PENDING
    assert by_name[fit1].state == status.FAILED
    assert by_name[fit1].job.job_id == "6"
    assert by_name["finalize_consolidate_params"].state == status.UNSUBMITTED


def test_render_lists_active_jobs_and_round_summary(tmp_path):
    scripts = _export(tmp_path, rounds=3)
    for name, script in scripts.items():
        if name.endswith("round_000"):
            Path(f"{script}.done").touch()
    queued = [_job("21", "mbhb_fit_round_001", "RUNNING", tmp_path)]
    statuses, rounds = node_statuses(tmp_path, queued, [])
    text = render(statuses, rounds)
    lines = text.splitlines()

    assert lines[0].split()[:6] == ["JOBID", "NODE", "SLURM", "ELAPSED", "ROUND", "NAME"]
    assert any(line.startswith("21") and "mbhb_fit_round_001" in line for line in lines)
    assert not any("mbhb_fit_round_000" in line for line in lines)
    summary = {line.split()[0]: line.split() for line in lines if line[:3].isdigit()
               or line.startswith(("final", "TOTAL"))}
    assert summary["000"][-1] == "100.0"
    assert summary["001"][3] == "1"  # RUN column
    assert lines[-1].startswith("Round 2 of 3")
    assert "Workflow: Running" in lines[-1]


def test_render_long_lists_every_node_and_reports_success(tmp_path):
    scripts = _export(tmp_path)
    for script in scripts.values():
        Path(f"{script}.done").touch()
    statuses, rounds = node_statuses(tmp_path, [], [])
    text = render(statuses, rounds, long=True, all_rounds=True)
    assert all(name in text for name in scripts)
    assert text.splitlines()[-1].startswith("Round 2 of 2")
    assert "Workflow: Success" in text


def test_missing_slurm_commands_give_empty_records(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("squeue")

    monkeypatch.setattr(status.subprocess, "run", missing)
    assert status.query_squeue("me") == []
    assert status.query_sacct("me", "now-1days") == []


def test_sacct_parsing_keeps_state_word(monkeypatch):
    output = "7|noise_round_000|CANCELLED by 123|00:01:00|/work\n"
    monkeypatch.setattr(
        status.subprocess, "run",
        lambda *a, **k: SimpleNamespace(stdout=output),
    )
    (job,) = status.query_sacct("me", "now-1days")
    assert (job.job_id, job.state, job.workdir) == ("7", "CANCELLED", "/work")


def test_markers_give_state_without_slurm(tmp_path):
    scripts = _export(tmp_path)
    Path(f"{scripts['mbhb_fit_round_000']}.done").touch()
    Path(f"{scripts['combined_residual_round_000']}.running").touch()
    Path(f"{scripts['noise_round_000']}.failed").write_text("2\n")
    statuses, _ = node_statuses(tmp_path)
    by_name = {s.name: s.state for s in statuses}
    assert by_name["mbhb_fit_round_000"] == status.DONE
    assert by_name["combined_residual_round_000"] == status.RUNNING
    assert by_name["noise_round_000"] == status.FAILED
    assert by_name["mbhb_fit_round_001"] == status.UNSUBMITTED


def test_stale_running_marker_with_ended_slurm_job_is_failed(tmp_path):
    scripts = _export(tmp_path)
    Path(f"{scripts['mbhb_fit_round_000']}.running").touch()
    history = [_job("8", "mbhb_fit_round_000", "TIMEOUT", tmp_path)]
    statuses, _ = node_statuses(tmp_path, [], history)
    assert {s.name: s.state for s in statuses}["mbhb_fit_round_000"] == status.FAILED


def test_node_scripts_write_markers(tmp_path):
    import subprocess

    from gwaith.workflow.exporters.bash_exporter import _script_header

    good, bad = tmp_path / "good.sh", tmp_path / "bad.sh"
    good.write_text(_script_header() + "true\n")
    bad.write_text(_script_header() + "false\n")
    assert subprocess.run(["bash", str(good)]).returncode == 0
    assert subprocess.run(["bash", str(bad)]).returncode != 0
    assert Path(f"{good}.done").exists() and not Path(f"{good}.running").exists()
    assert Path(f"{bad}.failed").read_text().strip() == "1"
    assert not Path(f"{bad}.done").exists()


def test_cli_uses_markers_by_default_and_slurm_on_request(tmp_path, monkeypatch, capsys):
    from tools.workflow import workflow_status

    scripts = _export(tmp_path)
    Path(f"{scripts['mbhb_fit_round_000']}.done").touch()
    calls = []
    monkeypatch.setattr(workflow_status, "slurm_available", lambda: True)
    monkeypatch.setattr(workflow_status, "query_squeue",
                        lambda user: calls.append("squeue") or [
                            _job("5", "noise_round_000", "PENDING", tmp_path)])
    monkeypatch.setattr(workflow_status, "query_sacct",
                        lambda user, since: calls.append("sacct") or [])

    assert workflow_status.main([str(tmp_path)]) == 0
    assert calls == []
    assert "noise_round_000" not in capsys.readouterr().out

    assert workflow_status.main([str(tmp_path), "--slurm"]) == 0
    assert calls == ["squeue", "sacct"]
    assert "noise_round_000" in capsys.readouterr().out


def test_hide_pending_keeps_pending_in_summary(tmp_path):
    _export(tmp_path)
    queued = [
        _job("31", "mbhb_fit_round_000", "RUNNING", tmp_path),
        _job("32", "noise_round_000", "PENDING", tmp_path, "Priority"),
    ]
    statuses, rounds = node_statuses(tmp_path, queued, [])
    text = render(statuses, rounds, hide_pending=True)
    assert "mbhb_fit_round_000" in text
    assert "noise_round_000" not in text
    summary = next(line.split() for line in text.splitlines() if line.startswith("000"))
    assert summary[2] == "1"  # PEND column


def test_table_shows_only_first_unfinished_round(tmp_path):
    _export(tmp_path, rounds=3)
    queued = [
        _job("41", "mbhb_fit_round_000", "RUNNING", tmp_path),
        _job("42", "mbhb_fit_round_001", "PENDING", tmp_path, "Dependency"),
    ]
    statuses, rounds = node_statuses(tmp_path, queued, [])
    text = render(statuses, rounds)
    assert "mbhb_fit_round_000" in text
    assert "mbhb_fit_round_001" not in text
    assert "mbhb_fit_round_001" in render(statuses, rounds, all_rounds=True)
    # The summary still covers round 1.
    summary = next(line.split() for line in text.splitlines() if line.startswith("001"))
    assert summary[2] == "1"  # PEND column


def test_final_nodes_listed_once_all_rounds_finish(tmp_path):
    scripts = _export(tmp_path)
    for name, script in scripts.items():
        if not name.startswith("finalize"):
            Path(f"{script}.done").touch()
    queued = [_job("51", "finalize_consolidate_params", "RUNNING", tmp_path)]
    statuses, rounds = node_statuses(tmp_path, queued, [])
    assert "finalize_consolidate_params" in render(statuses, rounds)


def test_summary_only_omits_job_table(tmp_path):
    _export(tmp_path)
    queued = [_job("61", "mbhb_fit_round_000", "RUNNING", tmp_path)]
    statuses, rounds = node_statuses(tmp_path, queued, [])
    full = render(statuses, rounds)
    text = render(statuses, rounds, summary_only=True)
    assert "JOBID" in full and "JOBID" not in text
    assert "mbhb_fit_round_000" not in text
    assert text.splitlines()[0].split()[0] == "ROUND"
    assert text.splitlines()[-1] == full.splitlines()[-1]
    assert text.splitlines()[-1].startswith("Round 1 of 2")


def test_check_time_ends_round_line(tmp_path):
    _export(tmp_path)
    statuses, rounds = node_statuses(tmp_path)
    line = render(statuses, rounds, checked_at="2026-12-09 10:11:12").splitlines()[-1]
    assert line.startswith("Round 1 of 2") and line.endswith("|  2026-12-09 10:11:12")
    assert "2026" not in render(statuses, rounds).splitlines()[-1]


def test_cli_prints_check_time(tmp_path, capsys):
    from tools.workflow import workflow_status

    _export(tmp_path)
    assert workflow_status.main([str(tmp_path), "--summary"]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert re.search(r"\|  \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", last)


def test_initial_round_runs_and_reports_first(tmp_path):
    scripts = _export(tmp_path, noise={"signal-arg": "noise-file", "initial": True})
    assert scripts["noise_initial"].parent == tmp_path / "initial" / "scripts"
    Path(f"{scripts['noise_initial']}.running").touch()
    statuses, rounds = node_statuses(tmp_path)
    text = render(statuses, rounds)
    # Only the initial round is listed until it finishes.
    assert "noise_initial" in text and "mbhb_fit_round_000" not in text
    assert "Initial round" in text
    assert [line.split()[0] for line in text.splitlines()
            if line.startswith(("initial", "000", "final"))][:2] == ["initial", "000"]
    Path(f"{scripts['noise_initial']}.running").unlink()
    Path(f"{scripts['noise_initial']}.done").touch()
    Path(f"{scripts['mbhb_fit_round_000']}.running").touch()
    statuses, rounds = node_statuses(tmp_path)
    text = render(statuses, rounds)
    assert "Round 1 of 2" in text and "mbhb_fit_round_000" in text
