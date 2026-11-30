# coding: utf-8
# pytest -s --disable-pytest-warnings test_mekStore.py
"""Tests of the trial-centric navigation (MekStore) on a fake moveck pipe store."""
import datetime
import json

import numpy as np
import pytest

from pyCGM2.Mek.mek.mekStore import MekStore
from mekFakes import FakeGroup, FakeStore

TRIAL_A = "a" * 32          # jump 02.c3d
TRIAL_B = "b" * 32          # jump arm  03.c3d (never processed)
ENV_1 = "1" * 32            # first configuration
ENV_2 = "2" * 32            # second configuration (other cutoff)
PIPE = "maneck.forcePlateTests.main@0.0.0"
T1 = 1795771600             # 2026-11-27
T2 = T1 + 86400             # one day later


def _run(logs, run_id, ts, trial_name, trial_hash, env_hash, status=0):
    run = logs.g(run_id, {"ExecutionTimeStamp": np.array(ts, dtype=np.int64),
                          "UsedPipelineId": PIPE, "UsedConfigPath": "C:/cfg.yaml"})
    run.s("Profile", np.array(["{}"]))
    job = run.g(f"{trial_name}-job{run_id}", {"TrialName": trial_name, "TrialHash": trial_hash,
                                              "StatusCode": np.array(status), "StatusMessages": []})
    dest = f"Processings/{trial_hash}/{env_hash}/{PIPE}/ForcePlate"
    job.g("task1", {"InjectedJson": json.dumps({"DestinationGroup": dest})})
    job.g("task2", {"InjectedJson": "{}"})


@pytest.fixture
def store():
    root = FakeGroup("/")
    trials = root.g("Trials")
    trials.g(f"jump 02.c3d-{TRIAL_A}", {"Name": "jump 02.c3d", "Hash": TRIAL_A,
                                        "MeasurementType": "Dynamic"}).g("Format")
    trials.g(f"jump arm  03.c3d-{TRIAL_B}", {"Name": "jump arm  03.c3d", "Hash": TRIAL_B,
                                             "MeasurementType": "Dynamic"})

    envs = root.g("Environments")
    envs.g(ENV_1).g(PIPE, {"filterCutoff": np.array(20), "testName": "ForcePlateTests"})
    envs.g(ENV_2).g(PIPE, {"filterCutoff": np.array(10), "testName": "ForcePlateTests"})

    procs = root.g("Processings").g(TRIAL_A, {"MeasurementType": "Dynamic"})
    for env, value in ((ENV_1, 1.0), (ENV_2, 2.0)):
        out = procs.g(env).g(PIPE)
        out.g("ForcePlate").g("FP1").s("F_HO^LCS", np.full((3, 1, 10), value), {"Unit": "N"})
        out.g("Events").s("Generalstart", np.array([7.78]))

    logs = root.g("Logs")
    _run(logs, "run1", T1, "jump 02.c3d", TRIAL_A, ENV_1)
    _run(logs, "run2", T2, "jump 02.c3d", TRIAL_A, ENV_2, status=1)
    logs.g("Pipelines", {"Version": "1.0.0"}).g(PIPE, {"Id": PIPE})

    refs = root.g("DocumentReferences")
    refs.g("jump 02.c3d-doc1", {"Id": "doc1", "Type": "Metadata",
                                "RelatesToKey": ["TrialHash", "TrialName", "EnvironmentHash"],
                                "RelatesToValues": [TRIAL_A, "jump 02.c3d", ENV_1]})
    return FakeStore(root)


class Test_MekStore:
    def test_trials(self, store):
        s = MekStore(store)
        assert s.trial_names() == ["jump 02.c3d", "jump arm  03.c3d"]
        assert s.trial("jump 02").hash == TRIAL_A                 # extension optional
        assert s.trial("jump 02.c3d").measurement_type == "Dynamic"
        assert [t.name for t in s.trials("jump arm*")] == ["jump arm  03.c3d"]
        assert s.trial_by_hash("bbb").name == "jump arm  03.c3d"
        with pytest.raises(LookupError, match="Available"):
            s.trial("unknown")
        assert s.trial("jump 02").query().groups().paths() == ["/Format"]

    def test_processings(self, store):
        trial = MekStore(store).trial("jump 02")
        procs = trial.processings()
        assert [p.environment_hash for p in procs] == [ENV_1, ENV_2]   # oldest first
        assert trial.environment_hashes() == [ENV_1, ENV_2]
        assert len(trial.processings(pipeline="maneck.forcePlateTests*")) == 2
        assert len(trial.processings(pipeline="maneck.forcePlateTests.main")) == 2  # no version
        assert trial.processings(pipeline="other*") == []
        assert trial.processings(environment="111")[0].environment_hash == ENV_1

        with pytest.raises(LookupError, match="several processings"):
            trial.processing()
        assert trial.processing(latest=True).environment_hash == ENV_2
        assert trial.processing(environment="1").environment_hash == ENV_1
        assert MekStore(store).trial("jump arm  03").processings() == []

    def test_processing_content(self, store):
        trial = MekStore(store).trial("jump 02")
        p1 = trial.processing(environment=ENV_1)
        p2 = trial.processing(environment=ENV_2)
        assert p1.pipeline_name == "maneck.forcePlateTests.main" and p1.pipeline_version == "0.0.0"
        assert p1.parameters == {"filterCutoff": 20, "testName": "ForcePlateTests"}
        assert p1.diff_parameters(p2) == {"filterCutoff": (20, 10)}
        assert p1.read("ForcePlate/FP1/F_HO^LCS")[0, 0, 0] == 1.0
        assert p2.read("/ForcePlate/FP1/F_HO^LCS")[0, 0, 0] == 2.0
        assert p1.has("Events/Generalstart") and not p1.has("Events/nothing")
        with pytest.raises(KeyError):
            p1.read("ForcePlate/FP9/F_HO^LCS")
        assert p1.query().sets().named("F_*").paths() == ["/ForcePlate/FP1/F_HO^LCS"]

    def test_runs_and_status(self, store):
        s = MekStore(store)
        assert [r.id for r in s.runs()] == ["run1", "run2"]                # Logs/Pipelines skipped
        assert s.runs()[0].date == datetime.datetime.fromtimestamp(T1)
        trial = s.trial("jump 02")
        assert [j.environment_hashes for j in trial.jobs()] == [{ENV_1}, {ENV_2}]
        p1, p2 = trial.processings()
        assert p1.date == datetime.datetime.fromtimestamp(T1) and p1.ok is True
        assert p2.date == datetime.datetime.fromtimestamp(T2) and p2.ok is False
        assert s.trial("jump arm  03").jobs() == []

    def test_documents(self, store):
        docs = MekStore(store).trial("jump 02").documents()
        assert len(docs) == 1
        assert docs[0]["Type"] == "Metadata" and docs[0]["relates"]["EnvironmentHash"] == ENV_1
        assert MekStore(store).trial("jump arm  03").documents() == []

    def test_store_level(self, store):
        s = MekStore(store)
        assert len(s.processings()) == 2
        assert s.environments()[ENV_2][PIPE]["filterCutoff"] == 10
        df = s.summary()
        assert list(df["trial"]) == ["jump 02.c3d", "jump 02.c3d", "jump arm  03.c3d"]
        assert list(df["ok"])[:2] == [True, False]
        assert df["pipeline"].isna().tolist() == [False, False, True]
