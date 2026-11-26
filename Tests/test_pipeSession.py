# coding: utf-8
# pytest -s --disable-pytest-warnings Tests/test_pipeSession.py
"""Pipe session files (_session.yaml) built from one or several trials."""
import pytest
import yaml

from pyCGM2.Mek.pipe import pipe


def _trials(render):
    return yaml.safe_load(render)["Trials"]


def test_multiple_file_procedure_lists_every_trial_once(tmp_path):
    data_path = str(tmp_path) + "\\"
    render = pipe.PipeSessionMultipleFileProcedure(
        ["jump 01.c3d", "jump 02.c3d", "jump 01.c3d", "drop 03.c3d"]).run(data_path)
    trials = _trials(render)
    assert [t["Name"] for t in trials] == ["jump 01.c3d", "jump 02.c3d", "drop 03.c3d"]
    assert all(t["MeasurementType"] == "Dynamic" for t in trials)
    assert trials[1]["Filename"].endswith("jump 02.c3d")


def test_multiple_file_procedure_with_one_trial_matches_single_file_procedure(tmp_path):
    data_path = str(tmp_path) + "\\"
    single = pipe.PipeSessionSingleFileProcedure("jump 01.c3d", type="Static").run(data_path)
    multiple = pipe.PipeSessionMultipleFileProcedure(["jump 01.c3d"], type="Static").run(data_path)
    assert multiple == single


def test_multiple_file_procedure_needs_a_trial():
    with pytest.raises(ValueError):
        pipe.PipeSessionMultipleFileProcedure([])


def test_builder_filter_writes_session_yaml(tmp_path):
    data_path = str(tmp_path) + "\\"
    pipe.PipeSessionBuilderFilter(pipe.PipeSessionMultipleFileProcedure(["a.c3d", "b.c3d"])).run(data_path)
    session = tmp_path / "pipe" / "_session.yaml"
    assert [t["Name"] for t in _trials(session.read_text(encoding="utf-8"))] == ["a.c3d", "b.c3d"]
