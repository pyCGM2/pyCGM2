# coding: utf-8
"""Tests of the mek PFKE classification (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
# matplotlib (pulled by mekClassification) must be loaded before moveck
from pyCGM2.Mek.mek import mekClassification

try:
    import moveck  # noqa: F401
    HAS_MOVECK = True
except Exception:  # pragma: no cover
    HAS_MOVECK = False

SAMPLE_H5 = Path(__file__).resolve().parents[1] / "Data" / "019110886-storage.h5"
needs_moveck = pytest.mark.skipif(not HAS_MOVECK or not SAMPLE_H5.exists(),
                                  reason="moveck or the sample store not available")

FAM = "Kinematics/Angles"


# ---------------------------------------------------------------- fakes

class FakeAttr:
    def __init__(self, value):
        self._value = value

    def read(self):
        return self._value


class FakeSet:
    def __init__(self, values, attrs=None):
        self._values = values
        self._attrs = attrs or {}

    def read(self):
        return self._values

    def list_attributes_name(self):
        return list(self._attrs)

    def retrieve_attribute(self, name):
        return FakeAttr(self._attrs[name])


class FakeGroup:
    """Duck-typed moveck group; paths are '/'-separated and relative."""

    def __init__(self, groups=None, sets=None):
        self._groups = groups or {}
        self._sets = sets or {}

    def exists_group(self, path):
        head, _, rest = path.strip("/").partition("/")
        if head not in self._groups:
            return False
        return self._groups[head].exists_group(rest) if rest else True

    def retrieve_group(self, path):
        head, _, rest = path.strip("/").partition("/")
        child = self._groups[head]
        return child.retrieve_group(rest) if rest else child

    def list_group_children_name(self):
        return list(self._groups)

    def list_set_children_name(self):
        return list(self._sets)

    def retrieve_set(self, name):
        return self._sets[name]


def _const(c, n=3):
    return np.full((101, n), float(c))


def _group(cycles):
    """cycles: {label: [(trial, idx, values)]} -> condition group with Normalize/Kinematics/Angles."""
    byTrial = {}
    for label, items in cycles.items():
        for trial, idx, values in items:
            byTrial.setdefault(trial, {}).setdefault(label, {})["Cycle%d" % idx] = FakeSet(np.asarray(values, float))
    trials = {t: FakeGroup(groups={lab: FakeGroup(sets=s) for lab, s in labs.items()})
              for t, labs in byTrial.items()}
    node = FakeGroup(groups=trials)
    for part in reversed(("Normalize/" + FAM).split("/")):
        node = FakeGroup(groups={part: node})
    return node


def _side(prefix, knees, ankles, trial="t1"):
    return {prefix + "KneeAngles": [(trial, i, _const(k)) for i, k in enumerate(knees)],
            prefix + "AnkleAngles": [(trial, i, _const(a)) for i, a in enumerate(ankles)]}


class _Norms:
    def __init__(self, n=101):
        self.data = {"KneeAngles": {"mean": np.zeros((n, 3)), "sd": np.ones((n, 3))},
                     "AnkleAngles": {"mean": np.zeros((n, 3)), "sd": np.ones((n, 3))}}


# ---------------------------------------------------------------- classify / score

@pytest.mark.parametrize("ankle,knee,cls", [
    (0, 0, "WNL"), (-1, 1, "WNL"), (1, -1, "WNL"),
    (-2, 0, "True equinus"), (-2, 1, "True equinus"), (-2, 2, "Jump"),
    (2, 2, "Crouch"), (2, 1, "Undetermined 1"), (2, -1, "Undetermined 1"), (2, -2, "Impossible?"),
    (0, 2, "Apparent equinus"), (0, -2, "Knee recurvatum")])
def test_classifyPFKE(ankle, knee, cls):
    assert mekClassification.classifyPFKE(ankle, knee)[0] == cls


def test_classifyPFKE_distance():
    assert mekClassification.classifyPFKE(-3, 0)[1] == pytest.approx(1.0)
    assert mekClassification.classifyPFKE(3, 3)[1] == pytest.approx(2.0)


def test_classifyPFKE_matches_old_off_bounds():
    from pyCGM2.Processing.Classification import classificationProcedures
    old = classificationProcedures.PFKEprocedure(_Norms())
    rng = np.random.default_rng(0)
    for a, k in rng.uniform(-4, 4, size=(200, 2)):
        if abs(abs(a) - 1) < 1e-9 or abs(abs(k) - 1) < 1e-9:
            continue
        cls, d = mekClassification.classifyPFKE(a, k)
        oldCls, oldD = old._PFKEprocedure__classify(a, k)
        assert cls == oldCls
        assert d == pytest.approx(oldD)


def test_pfkeScore_constant_curve():
    score = mekClassification.pfkeScore(np.full((101, 1), 2.5), np.zeros((101, 3)), np.ones((101, 3)), 20, 45)
    assert score == pytest.approx(2.5)


def test_pfkeScore_51_frames_matches_old_indexing():
    v = np.arange(101, dtype=float).reshape(101, 1)
    m = np.linspace(0, 50, 51).reshape(51, 1)
    s = np.linspace(1, 2, 51).reshape(51, 1)
    expected = np.mean((v[20:45:2, 0] - m[10:23, 0]) / s[10:23, 0])
    assert mekClassification.pfkeScore(v, m, s, 20, 45) == pytest.approx(expected)


@pytest.mark.parametrize("kwargs,bad", [({"midStanceDefinition": "Foo"}, "Foo"),
                                        ({"dataType": "max"}, "max"),
                                        ({"side": "Up"}, "Up")])
def test_unknown_midstance_dataType_side_raise(kwargs, bad):
    with pytest.raises(ValueError, match=bad):
        mekClassification.PFKEprocedure(_Norms(), **kwargs)


# ---------------------------------------------------------------- run

def test_run_cycle_mode_median_of_cycle_scores():
    g = _group(_side("L", [1, 2, 4], [-2, -2, -2]))
    out = mekClassification.PFKEprocedure(_Norms()).run(g)
    left = out["Left"]
    assert left["KneePFKE"] == pytest.approx(2.0)
    assert left["AnklePFKE"] == pytest.approx(-2.0)
    assert left["Class"] == "Jump"
    assert left["NumberOfCycles"] == 3


@pytest.mark.parametrize("dataType,expected", [("mean", 1.0), ("median", 0.0)])
def test_run_mean_and_median_modes(dataType, expected):
    g = _group(_side("L", [0, 0, 3], [0, 0, 0]))
    out = mekClassification.PFKEprocedure(_Norms(), dataType=dataType).run(g)
    assert out["Left"]["KneePFKE"] == pytest.approx(expected)
    assert out["Left"]["NumberOfCycles"] == 3


def test_run_missing_side_is_skipped():
    g = _group(_side("L", [0], [0]))
    out = mekClassification.PFKEprocedure(_Norms()).run(g)
    assert set(out) == {"Left"}


def test_cycle_nan_scores_dropped():
    g = _group(_side("L", [1, np.nan, 3], [0, 0, 0]))
    out = mekClassification.PFKEprocedure(_Norms()).run(g)
    assert out["Left"]["NumberOfCycles"] == 2
    assert out["Left"]["KneePFKE"] == pytest.approx(2.0)


def test_all_nan_side_is_skipped():
    g = _group(_side("L", [np.nan], [0]))
    out = mekClassification.PFKEprocedure(_Norms()).run(g)
    assert out == {}


def test_pointSuffix_labels():
    cycles = {k + "_cgm": v for k, v in _side("L", [2], [2]).items()}
    out = mekClassification.PFKEprocedure(_Norms(), pointSuffix="cgm").run(_group(cycles))
    assert out["Left"]["Class"] == "Crouch"


def test_side_left_only():
    cycles = _side("L", [0], [0])
    cycles.update(_side("R", [0], [0]))
    out = mekClassification.PFKEprocedure(_Norms(), side="Left").run(_group(cycles))
    assert set(out) == {"Left"}


def test_run_representative_mode(monkeypatch):
    from pyCGM2.Mek.mek import mekRepresentative
    seen = {}

    def fakeRun(self):
        seen["labels"] = [label for label, _ in self.m_procedure.m_data["Left"]]
        return {"Left": ("t1", 1)}
    monkeypatch.setattr(mekRepresentative.RepresentativeCycleFilter, "run", fakeRun)
    g = _group(_side("L", [0, 3, 0], [0, -3, 0]))
    out = mekClassification.PFKEprocedure(_Norms(), dataType="representative").run(g)
    left = out["Left"]
    assert (left["Trial"], left["Cycle"]) == ("t1", 1)
    assert left["KneePFKE"] == pytest.approx(3.0)
    assert left["Class"] == "Jump"
    assert left["NumberOfCycles"] == 1
    assert "LKneeAngles" in seen["labels"]


def test_representative_mode_pointSuffix_labels(monkeypatch):
    from pyCGM2.Mek.mek import mekRepresentative
    seen = {}

    def fakeRun(self):
        seen["labels"] = [label for ctx in self.m_procedure.m_data.values() for label, _ in ctx]
        return {"Left": ("t1", 0)}
    monkeypatch.setattr(mekRepresentative.RepresentativeCycleFilter, "run", fakeRun)
    cycles = {k + "_cgm": v for k, v in _side("L", [2], [2]).items()}
    out = mekClassification.PFKEprocedure(_Norms(), dataType="representative", pointSuffix="cgm").run(_group(cycles))
    assert out["Left"]["Class"] == "Crouch"
    assert seen["labels"] and all(label.endswith("_cgm") for label in seen["labels"])


class _OldStats:
    def __init__(self, data):
        self.data = data


class _OldAnalysis:
    """Stub Analysis for the old PFKEprocedure, built from the same cycles."""

    def __init__(self, cycles):
        data = {}
        for label, items in cycles.items():
            values = [np.asarray(v, float) for _, _, v in items]
            side = "Left" if label.startswith("L") else "Right"
            data[label, side] = {"values": values, "mean": np.mean(values, axis=0),
                                 "median": np.median(values, axis=0)}
        self.kinematicStats = _OldStats(data)


@pytest.mark.parametrize("nFrames", [101, 51])
@pytest.mark.parametrize("midStance", ["PFKE", "Perry", "Baker"])
@pytest.mark.parametrize("dataType", ["cycle", "mean", "median"])
def test_scores_match_old_module(nFrames, midStance, dataType):
    from pyCGM2.Processing.Classification import classificationProcedures
    rng = np.random.default_rng(1)
    norms = _Norms(nFrames)
    for joint in ("KneeAngles", "AnkleAngles"):
        norms.data[joint]["mean"] = rng.normal(10, 5, (nFrames, 3))
        norms.data[joint]["sd"] = rng.uniform(2, 6, (nFrames, 3))
    cycles = {label: [("t1", i, rng.normal(12, 8, (101, 3))) for i in range(4)]
              for label in ("LKneeAngles", "LAnkleAngles", "RKneeAngles", "RAnkleAngles")}
    old = classificationProcedures.PFKEprocedure(norms, midStanceDefinition=midStance, dataType=dataType)
    oldOut = old.run(_OldAnalysis(cycles), None)
    new = mekClassification.PFKEprocedure(norms, midStanceDefinition=midStance, dataType=dataType).run(_group(cycles))
    for side in ("Left", "Right"):
        for key in ("Class", "KneePFKE", "AnklePFKE", "d"):
            assert new[side][key] == pytest.approx(oldOut[side][key])


def test_filter_rejects_non_condition_group():
    filt = mekClassification.ClassificationFilter(mekClassification.PFKEprocedure(_Norms()), FakeGroup())
    with pytest.raises(ValueError, match="Normalize"):
        filt.run()


def test_filter_runs_procedure():
    g = _group(_side("R", [0], [0]))
    out = mekClassification.ClassificationFilter(mekClassification.PFKEprocedure(_Norms()), g).run()
    assert out["Right"]["Class"] == "WNL"


# ---------------------------------------------------------------- plot

def _markerLines(ax):
    return [ln for ln in ax.get_lines() if ln.get_marker() == "*"]


def test_plot_returns_three_axes():
    import matplotlib.pyplot as plt
    cycles = _side("L", [2, 2], [2, 2])
    cycles.update(_side("R", [0, 0], [0, 0]))
    fig = mekClassification.PFKEprocedure(_Norms()).plot(_group(cycles))
    try:
        assert len(fig.axes) == 3
        assert len(_markerLines(fig.axes[2])) == 2
        assert fig.axes[0].get_title() == "Knee Flexion"
    finally:
        plt.close(fig)


def test_plot_one_side_only():
    import matplotlib.pyplot as plt
    fig = mekClassification.PFKEprocedure(_Norms()).plot(_group(_side("L", [0], [0])))
    try:
        assert len(_markerLines(fig.axes[2])) == 1
    finally:
        plt.close(fig)


def test_plot_title():
    import matplotlib.pyplot as plt
    fig = mekClassification.PFKEprocedure(_Norms()).plot(_group(_side("L", [0], [0])), title="Condition1")
    try:
        assert fig._suptitle.get_text() == "PFKE Condition1"
    finally:
        plt.close(fig)


# ---------------------------------------------------------------- Lib

class _Root(FakeGroup):
    pass


def _fakeStore(monkeypatch, condition):
    from pyCGM2.Lib.mek import classification
    analysis = FakeGroup(groups={"Condition1": condition, "Poses": FakeGroup()})
    root = _Root(groups={"Session 1": FakeGroup(groups={"Analysis 1": analysis})})

    class _Storage:
        def __init__(self, *args, **kwargs):
            pass

        def getStorage(self):
            class _S:
                def root(self_inner):
                    return root
            return _S()
    monkeypatch.setattr(classification.mekInit, "Storage", _Storage)
    monkeypatch.setattr(classification, "NormativeData", lambda name, modality: _Norms())
    return classification


def _bothSides():
    cycles = _side("L", [2, 2], [2, 2])
    cycles.update(_side("R", [0, 0], [0, 0]))
    return _group(cycles)


def test_pfke_table_columns_and_keys(monkeypatch):
    import matplotlib.pyplot as plt
    classification = _fakeStore(monkeypatch, _bothSides())
    df, figs = classification.pfke("fake.h5", ipp="123")
    try:
        assert list(df["Side"]) == ["Left", "Right"]
        assert list(df["Class"]) == ["Crouch", "WNL"]
        assert list(df.columns) == classification.COLUMNS + ["Ipp", "Session", "Analysis", "Condition"]
        assert set(df["Condition"]) == {"Condition1"} and set(df["Ipp"]) == {"123"}
        assert list(figs) == [("Session 1", "Analysis 1", "Condition1")]
    finally:
        for fig in figs.values():
            plt.close(fig)


def test_pfke_no_figures(monkeypatch):
    classification = _fakeStore(monkeypatch, _bothSides())
    _, figs = classification.pfke("fake.h5", figures=False)
    assert figs == {}


def test_pfke_unknown_session_raises(monkeypatch):
    classification = _fakeStore(monkeypatch, _bothSides())
    with pytest.raises(ValueError, match="Session 9"):
        classification.pfke("fake.h5", session="Session 9")


def test_pfke_no_condition_empty_with_columns(monkeypatch):
    classification = _fakeStore(monkeypatch, _bothSides())
    df, figs = classification.pfke("fake.h5", conditions=["Nope"])
    assert df.empty and figs == {}
    assert list(df.columns) == classification.COLUMNS + ["Session", "Analysis", "Condition"]


def test_pfke_representative_adds_trial_cycle(monkeypatch):
    from pyCGM2.Mek.mek import mekRepresentative
    monkeypatch.setattr(mekRepresentative.RepresentativeCycleFilter, "run",
                        lambda self: {"Left": ("t1", 0), "Right": ("t1", 1)})
    classification = _fakeStore(monkeypatch, _bothSides())
    df, _ = classification.pfke("fake.h5", dataType="representative", figures=False)
    assert "Trial" in df.columns and "Cycle" in df.columns
    assert list(df["Cycle"]) == [0, 1]


# ---------------------------------------------------------------- flow script

def _appArgs(*argv):
    from pyCGM2.Apps.flow import flowMekClassification
    return flowMekClassification, flowMekClassification.getParser().parse_args(list(argv))


def _fakePfke(monkeypatch, app, empty=False):
    import pandas as pd
    import matplotlib.pyplot as plt
    seen = {}

    def fake(h5pathFile, **kwargs):
        seen.update(kwargs, h5pathFile=h5pathFile)
        if empty:
            return pd.DataFrame(columns=["Side"]), {}
        figs = {} if not kwargs.get("figures", True) else {("Session 1", "Analysis 1", "Condition1"): plt.figure()}
        return pd.DataFrame({"Side": ["Left"], "Class": ["WNL"]}), figs
    monkeypatch.setattr(app.classification, "pfke", fake)
    return seen


def test_main_writes_xlsx_and_pngs(tmp_path, monkeypatch):
    h5 = tmp_path / "123-storage.h5"
    h5.write_bytes(b"")
    app, args = _appArgs("-s", str(h5), "--dataType", "mean")
    seen = _fakePfke(monkeypatch, app)
    written = app.main(args)
    assert [Path(w).name for w in written] == ["123-storage-pfke.xlsx",
                                               "123-storage-pfke-Session 1-Analysis 1-Condition1.png"]
    assert all(Path(w).exists() for w in written)
    assert seen["ipp"] == "123" and seen["dataType"] == "mean" and seen["normativeData"] == "CGM23-msm"


def test_main_noFigure(tmp_path, monkeypatch):
    h5 = tmp_path / "123-storage.h5"
    h5.write_bytes(b"")
    app, args = _appArgs("-s", str(h5), "--noFigure", "-o", str(tmp_path / "out.xlsx"))
    seen = _fakePfke(monkeypatch, app)
    written = app.main(args)
    assert [Path(w).name for w in written] == ["out.xlsx"]
    assert seen["figures"] is False


def test_main_no_condition_writes_nothing(tmp_path, monkeypatch):
    h5 = tmp_path / "123-storage.h5"
    h5.write_bytes(b"")
    app, args = _appArgs("-s", str(h5))
    _fakePfke(monkeypatch, app, empty=True)
    assert app.main(args) == []
    assert sorted(p.name for p in tmp_path.iterdir()) == ["123-storage.h5"]


def test_main_missing_storage_raises(tmp_path):
    app, args = _appArgs("-s", str(tmp_path / "nope-storage.h5"))
    with pytest.raises(FileNotFoundError):
        app.main(args)


# ---------------------------------------------------------------- sample store

@needs_moveck
def test_run_on_sample_store():
    from pyCGM2.Mek.mek import mekInit
    from pyCGM2.Lib.mek.representative import conditionGroups
    from pyCGM2.Report.normativeDatasets import NormativeData
    root = mekInit.Storage(storagePathFile=str(SAMPLE_H5), updateFlag=False).getStorage().root()
    proc = mekClassification.PFKEprocedure(NormativeData("CGM23-msm", "Spont"))
    _, _, _, group = next(conditionGroups(root))
    out = proc.run(group)
    assert out
    for side in out.values():
        assert isinstance(side["Class"], str)
        assert np.isfinite(side["KneePFKE"]) and np.isfinite(side["AnklePFKE"])
