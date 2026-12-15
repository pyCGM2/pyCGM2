"""Tests of the mek discrete-point procedures (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
from pyCGM2.Mek.lib import mekLib
# the old module imports matplotlib.pyplot, which crashes (access violation) if moveck is loaded first
from pyCGM2.Processing.DiscretePoints import discretePointProcedures

try:
    import moveck  # noqa: F401
    HAS_MOVECK = True
except Exception:  # pragma: no cover
    HAS_MOVECK = False

SAMPLE_H5 = Path(__file__).resolve().parents[1] / "Data" / "019110886-storage.h5"


class FakeAttr:
    def __init__(self, value):
        self._value = value

    def read(self):
        return self._value


class FakeSet:
    """Duck-typed moveck set."""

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


def _cycle(n=3):
    return FakeSet(np.zeros((101, n)),
                   {"footOff": np.array(63), "controlateral_footOff": np.array(18),
                    "controlateral_footStrike": np.array(53)})


def _fake_condition():
    label_a = FakeGroup(sets={"Cycle1": _cycle()})
    label_b = FakeGroup(sets={"Cycle10": _cycle(), "Cycle2": _cycle(), "Cycle0": _cycle()})
    trials = FakeGroup(groups={
        "B.c3d": FakeGroup(groups={"LKneeAngles": label_b}),
        "A.c3d": FakeGroup(groups={"LKneeAngles": label_a}),
    })
    angles = FakeGroup(groups={"Angles": trials})
    return FakeGroup(groups={"Normalize": FakeGroup(groups={"Kinematics": angles})})


def test_gatherCyclesByTrial_sorts_trials_and_cycles_numerically():
    out = mekLib.gatherCyclesByTrial(_fake_condition(), "Kinematics/Angles", "LKneeAngles")
    assert [(t, c) for t, c, _, _ in out] == [("A.c3d", 1), ("B.c3d", 0), ("B.c3d", 2), ("B.c3d", 10)]
    assert out[0][2].shape == (101, 3)


def test_gatherCyclesByTrial_converts_0d_attributes():
    _, _, _, attrs = mekLib.gatherCyclesByTrial(_fake_condition(), "Kinematics/Angles", "LKneeAngles")[0]
    assert attrs == {"footOff": 63, "controlateral_footOff": 18, "controlateral_footStrike": 53}
    assert type(attrs["footOff"]) is int


def test_gatherCyclesByTrial_missing_family_or_label_returns_empty():
    fake = _fake_condition()
    assert mekLib.gatherCyclesByTrial(fake, "Kinetics/Moments", "LKneeMoment") == []
    assert mekLib.gatherCyclesByTrial(fake, "Kinematics/Angles", "LHipAngles") == []


# ---------------------------------------------------------------------------
# mekDiscretePoints: filter and procedures
# ---------------------------------------------------------------------------
import pandas as pd

from pyCGM2.Mek.mek import mekDiscretePoints

needs_moveck = pytest.mark.skipif(not HAS_MOVECK, reason="moveck not available")

CONDITIONS = ["Session 1/Analysis 1/Condition1",
              "Session 2/Analysis 1/Condition1",
              "Session 3/Analysis 1/Condition1",
              "Session 3/Analysis 1/Condition2"]
SESSION1 = CONDITIONS[0]

ANGLE_LABELS = [side + name for side in "LR"
                for name in ["PelvisAngles", "HipAngles", "KneeAngles", "AnkleAngles",
                             "FootProgressAngles"]]
MOMENT_LABELS = [side + name for side in "LR"
                 for name in ["HipMoment", "KneeMoment", "AnkleMoment"]]
CONTEXT = {"L": "Left", "R": "Right"}
COMPARED = ["VariableLabel", "EventContext", "Axis", "Label"]


@pytest.fixture(scope="module")
def ds():
    from pyCGM2.Mek.mek import mekInit
    return mekInit.Storage(storagePathFile=str(SAMPLE_H5), updateFlag=False).getStorage()


@pytest.fixture(scope="module")
def storage_group(ds):
    """Return a function opening a group (e.g. a condition) of the sample store."""
    def _open(path: str):
        return ds.root().retrieve_group(path)
    return _open


class _Stats:
    def __init__(self):
        self.data = {}
        self.pst = {}
        self.optionalData = {}


class _StubAnalysis:
    def __init__(self):
        self.kinematicStats = _Stats()
        self.kineticStats = _Stats()


def _pst(cs):
    return {"stancePhase": {"values": np.array(cs.stancePhase)},
            "doubleStance1": {"values": np.array(cs.doubleStance1)},
            "doubleStance2": {"values": np.array(cs.doubleStance2)}}


def stubAnalysis(group):
    """Build an object in the old ``Analysis`` format from a condition group."""
    analysis = _StubAnalysis()
    for label in ANGLE_LABELS:
        context = CONTEXT[label[0]]
        cs = mekDiscretePoints.buildCycleSet(group, "Kinematics/Angles", label, context)
        if cs is not None:
            analysis.kinematicStats.data[label, context] = {"values": cs.values}
    for label in MOMENT_LABELS:
        context = CONTEXT[label[0]]
        cs = mekDiscretePoints.buildCycleSet(group, "Kinetics/Moments", label, context)
        if cs is not None:
            analysis.kineticStats.data[label, context] = {"values": cs.values}

    for side, context in CONTEXT.items():
        knee = mekDiscretePoints.buildCycleSet(group, "Kinematics/Angles", side + "KneeAngles", context)
        if knee is not None:
            for name, entry in _pst(knee).items():
                analysis.kinematicStats.pst[name, context] = entry
        moment = mekDiscretePoints.buildCycleSet(group, "Kinetics/Moments", side + "KneeMoment", context)
        if moment is not None:
            for name, entry in _pst(moment).items():
                analysis.kineticStats.pst[name, context] = entry
            for label in ANGLE_LABELS:
                if label[0] != side:
                    continue
                matched = mekDiscretePoints.matchCycleSet(group, "Kinematics/Angles", label, context, moment)
                if matched is not None:
                    analysis.kineticStats.optionalData[label, context] = {"values": matched.values}
    return analysis


def _drop_duplicated_block(old, label):
    """Old ``detect`` appends ``label`` twice in a row: keep the first copy only.

    The two copies are contiguous and identical in length, so the second half of
    that label's rows (by position) is dropped. Value-based de-duplication is not
    used because genuine identical rows exist (the old nested loops repeat rows).
    """
    positions = np.flatnonzero((old["VariableLabel"] == label).to_numpy())
    assert len(positions) % 2 == 0
    drop = positions[len(positions) // 2:]
    return old.iloc[np.setdiff1d(np.arange(len(old)), drop)].reset_index(drop=True)


@needs_moveck
def test_filter_rejects_non_condition_group(storage_group):
    group = storage_group("Session 1/Analysis 1")
    with pytest.raises(ValueError, match="Normalize"):
        mekDiscretePoints.DiscretePointsFilter(mekDiscretePoints.MaxMinProcedure(), group).getOutput()


@needs_moveck
def test_filter_output_columns_and_infos(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.DiscretePointsFilter(mekDiscretePoints.MaxMinProcedure(), group,
                                                subjInfo={"Ipp": "x"}).getOutput()
    assert list(df.columns) == mekDiscretePoints.COLUMNS + ["Ipp"]
    assert set(df["Trial"]) == {"20220323-AB-S-NNNN-dyn 01.c3d"}
    assert set(df["Ipp"]) == {"x"}


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_maxmin_kinematics_matches_old_module(storage_group, condition):
    group = storage_group(condition)
    new = mekDiscretePoints.MaxMinProcedure().detect(group)
    old = discretePointProcedures.MaxMinProcedure().detect(stubAnalysis(group))

    angles = [label for label in ANGLE_LABELS if "FootProgress" not in label]
    new = new[new["VariableLabel"].isin(angles)].reset_index(drop=True)
    old = old[old["VariableLabel"].isin(angles)].reset_index(drop=True)
    old = _drop_duplicated_block(old, "LPelvisAngles")

    assert len(new) == len(old) > 0
    pd.testing.assert_frame_equal(new[COMPARED], old[COMPARED])
    assert np.allclose(new["Value"].astype(float), old["Value"].astype(float))
    assert list(new["DiscretePointProcedure"]) == list(old["DiscretePointProcedure"])
    assert list(new["DiscretePointDescription"]) == list(old["DiscretePointDescription"])


@needs_moveck
def test_maxmin_moment_stance_uses_own_cycle(storage_group):
    """RKneeMoment Cycle2 (footOff 63) is the 2nd moment cycle; the old code took the
    stance of the 2nd *kinematic* cycle (RKneeAngles Cycle1, footOff 60) instead.

    The max swing on X differs between the two stances (30.9 vs 174.2 N.mm/kg).
    Rows are selected on the ``Benedetti`` procedure name: the ported (old) loops
    also emit min-stance values under the ``maxSW`` label with the ``MaxMin`` name.
    """
    group = storage_group(SESSION1)
    df = mekDiscretePoints.MaxMinProcedure().detect(group)
    rows = df[(df.VariableLabel == "RKneeMoment") & (df.Label == "RmaxSW") & (df.Axis == "X")
              & (df.Cycle == 2) & (df.DiscretePointProcedure == "Benedetti")]
    values = group.retrieve_group(
        "Normalize/Kinetics/Moments/20220323-AB-S-NNNN-dyn 01.c3d/RKneeMoment").retrieve_set("Cycle2").read()
    footOff = 63
    assert len(rows) >= 1
    assert np.allclose(rows.Value.astype(float), values[footOff:101, 0].max())
    assert not np.isclose(values[footOff:101, 0].max(), values[60:101, 0].max())


def _fake_side_without_moments():
    def label(n=2):
        return FakeGroup(sets={"Cycle%i" % i: FakeSet(np.random.default_rng(i).normal(size=(101, 3)),
                                                     {"footOff": 60, "controlateral_footOff": 10,
                                                      "controlateral_footStrike": 50})
                               for i in range(n)})
    angles = FakeGroup(groups={"T.c3d": FakeGroup(groups={
        side + name: label() for side in "LR"
        for name in ["PelvisAngles", "HipAngles", "KneeAngles", "AnkleAngles"]})})
    moments = FakeGroup(groups={"T.c3d": FakeGroup(groups={
        "RHipMoment": label(1), "RKneeMoment": label(1), "RAnkleMoment": label(1),
        "LKneeMoment": FakeGroup()})})  # empty label group
    normalize = FakeGroup(groups={
        "Kinematics": FakeGroup(groups={"Angles": angles}),
        "Kinetics": FakeGroup(groups={"Moments": moments})})
    return FakeGroup(groups={"Normalize": normalize})


def test_side_without_moment_cycles_is_skipped():
    df = mekDiscretePoints.MaxMinProcedure().detect(_fake_side_without_moments())
    labels = set(df.VariableLabel)
    assert "LKneeMoment" not in labels and "LHipMoment" not in labels
    assert "RKneeMoment" in labels
    assert "LKneeAngles" in labels
    assert list(df.columns) == mekDiscretePoints.COLUMNS


def test_maxmin_empty_group_returns_empty_frame():
    df = mekDiscretePoints.MaxMinProcedure().detect(FakeGroup(groups={"Normalize": FakeGroup()}))
    assert df.empty and list(df.columns) == mekDiscretePoints.COLUMNS


def test_matchCycleSet_follows_reference_pairs():
    fake = _fake_side_without_moments()
    ref = mekDiscretePoints.buildCycleSet(fake, "Kinetics/Moments", "RKneeMoment", "Right")
    matched = mekDiscretePoints.matchCycleSet(fake, "Kinematics/Angles", "RKneeAngles", "Right", ref)
    assert (matched.trials, matched.cycles) == (["T.c3d"], [0])
    assert matched.stancePhase.dtype.kind == "i"
    assert mekDiscretePoints.buildCycleSet(fake, "Kinetics/Moments", "LKneeMoment", "Left") is None
