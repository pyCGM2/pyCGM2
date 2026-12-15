"""Tests of the mek discrete-point procedures (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
from pyCGM2.Mek.lib import mekLib
# the old module imports matplotlib.pyplot, which crashes (access violation) if moveck is loaded first
# (imported here for the old-module comparisons of the Benedetti and Goldberg tests)
from pyCGM2.Processing.DiscretePoints import discretePointProcedures
from pyCGM2.Mek.mek import mekDiscretePoints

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


MAXMIN_LABELS = [side + name for side in "LR"
                 for name in ["PelvisAngles", "HipAngles", "KneeAngles", "AnkleAngles",
                              "HipMoment", "KneeMoment", "AnkleMoment"]]
KEY = ["VariableLabel", "EventContext", "Axis", "Trial", "Cycle", "Label"]


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_maxmin_one_row_per_point_axis_and_cycle(storage_group, condition):
    """3 axes x 4 points x 2 rows (value, frame) per cycle, no duplicate key, all MaxMin."""
    group = storage_group(condition)
    df = mekDiscretePoints.MaxMinProcedure().detect(group)
    assert not df.empty
    assert set(df["DiscretePointProcedure"]) == {"MaxMin"}
    assert not df.duplicated(subset=KEY).any()
    for label in MAXMIN_LABELS:
        context = CONTEXT[label[0]]
        family = "Kinematics/Angles" if label.endswith("Angles") else "Kinetics/Moments"
        nCycles = len(mekLib.gatherCyclesByTrial(group, family, label))
        rows = df[(df.VariableLabel == label) & (df.EventContext == context)]
        assert len(rows) == 3 * 4 * 2 * nCycles, label


def _first_cycle(group, family, label):
    familyGroup = group.retrieve_group("Normalize/" + family)
    trial = sorted(familyGroup.list_group_children_name())[0]
    labelGroup = familyGroup.retrieve_group(trial + "/" + label)
    cycle = min(int(name[len("Cycle"):]) for name in labelGroup.list_set_children_name())
    setObj = labelGroup.retrieve_set("Cycle%i" % cycle)
    footOff = int(np.asarray(setObj.retrieve_attribute("footOff").read()))
    return trial, cycle, setObj.read(), footOff


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_maxmin_expected_values_on_y_axis(storage_group, condition):
    group = storage_group(condition)
    df = mekDiscretePoints.MaxMinProcedure().detect(group)
    trial, cycle, values, footOff = _first_cycle(group, "Kinematics/Angles", "LKneeAngles")
    stance = values[0:footOff + 1, 1]
    swing = values[footOff:101, 1]
    expected = {"LminST": stance.min(), "LTminST": np.argmin(stance),
                "LmaxST": stance.max(), "LTmaxST": np.argmax(stance),
                "LminSW": swing.min(), "LTminSW": footOff + np.argmin(swing),
                "LmaxSW": swing.max(), "LTmaxSW": footOff + np.argmax(swing)}
    rows = df[(df.VariableLabel == "LKneeAngles") & (df.Axis == "Y")
              & (df.Trial == trial) & (df.Cycle == cycle)]
    assert set(rows.Label) == set(expected)
    for label, value in expected.items():
        assert rows[rows.Label == label].Value.item() == pytest.approx(value), label


@needs_moveck
def test_maxmin_moment_stance_uses_own_cycle(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.MaxMinProcedure().detect(group)
    rows = df[(df.VariableLabel == "RKneeMoment") & (df.Axis == "X") & (df.Cycle == 2)]
    setObj = group.retrieve_group(
        "Normalize/Kinetics/Moments/20220323-AB-S-NNNN-dyn 01.c3d/RKneeMoment").retrieve_set("Cycle2")
    values = setObj.read()
    footOff = int(np.asarray(setObj.retrieve_attribute("footOff").read()))
    assert rows[rows.Label == "RminST"].Value.item() == pytest.approx(values[0:footOff + 1, 0].min())
    # discriminant: the footOff of the kinematic cycle at the same index (old bug) gives another max
    assert rows[rows.Label == "RmaxSW"].Value.item() == pytest.approx(values[footOff:101, 0].max())


@needs_moveck
def test_stubAnalysis_kinematic_stance_is_knee_footOff(storage_group):
    group = storage_group(SESSION1)
    stub = stubAnalysis(group)
    for side, context in CONTEXT.items():
        footOffs = [attrs["footOff"] for _, _, _, attrs in
                    mekLib.gatherCyclesByTrial(group, "Kinematics/Angles", side + "KneeAngles")]
        assert list(stub.kinematicStats.pst["stancePhase", context]["values"]) == footOffs
        assert len(stub.kinematicStats.data[side + "KneeAngles", context]["values"]) == len(footOffs)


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


# ---------------------------------------------------------------------------
# Benedetti
# ---------------------------------------------------------------------------
HR4_LABELS = {"LHR4", "LTHR4", "RHR4", "RTHR4"}
TAM123 = {side + "TAM%i" % n for side in "LR" for n in (1, 2, 3)}  # old code never appends them
A5_LABELS = {side + name for side in "LR" for name in ("A5", "TA5")}  # old code tests the wrong value


def _drop(df, labels):
    return df[~df.Label.isin(labels)].reset_index(drop=True)


def _same_values(new, old):
    """Compare two value columns (numbers, or the "NA" strings of the old code)."""
    for a, b in zip(new, old):
        if isinstance(a, str) or isinstance(b, str):
            assert a == b
        else:
            assert np.allclose(a, b, equal_nan=True)


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_benedetti_matches_old_module(storage_group, condition):
    group = storage_group(condition)
    new = _drop(mekDiscretePoints.BenedettiProcedure().detect(group), HR4_LABELS | TAM123 | A5_LABELS)
    old = discretePointProcedures.BenedettiProcedure().detect(stubAnalysis(group))
    old = _drop(old, HR4_LABELS | A5_LABELS)
    typo = old.VariableLabel.str.endswith("AnkleAngles") & old.Label.str[1:].eq("TK9")
    old.loc[typo, "Label"] = old.loc[typo, "Label"].str[0] + "TA9"  # old label typo
    assert not new.empty
    assert len(new) == len(old)
    # descriptions of the frame rows differ (old: value description), values and keys do not
    for column in ["VariableLabel", "EventContext", "Axis", "Label",
                   "DiscretePointProcedure", "Comment"]:
        assert list(new[column]) == list(old[column]), column
    isValueRow = ~new.Label.str[1:].str.startswith("T")
    assert list(new.DiscretePointDescription[isValueRow]) == list(old.DiscretePointDescription[isValueRow])
    _same_values(new.Value, old.Value)
    assert list(new.columns) == mekDiscretePoints.COLUMNS


@needs_moveck
def test_benedetti_HR4_uses_transverse_axis(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.BenedettiProcedure().detect(group)
    row = df[(df.Label == "LHR4") & (df.Cycle == 0)]
    assert row.Axis.item() == "Z"
    trial, cycle, values, _ = _first_cycle(group, "Kinematics/Angles", "LPelvisAngles")
    assert cycle == 0
    assert row.Value.item() == pytest.approx(values[:, 2].max())
    frame = df[(df.Label == "LTHR4") & (df.Cycle == 0)]
    assert frame.Value.item() == np.argmax(values[:, 2])


@needs_moveck
def test_benedetti_trial_and_cycle_columns(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.BenedettiProcedure().detect(group)
    assert set(df.Trial) == {"20220323-AB-S-NNNN-dyn 01.c3d"}
    rows = df[(df.VariableLabel == "LKneeAngles") & (df.Label == "LK1")]
    nCycles = len(mekLib.gatherCyclesByTrial(group, "Kinematics/Angles", "LKneeAngles"))
    assert len(rows) == nCycles


def test_benedetti_skips_side_without_moments():
    df = mekDiscretePoints.BenedettiProcedure().detect(_fake_side_without_moments())
    labels = set(df.VariableLabel)
    assert "LKneeMoment" not in labels and "LHipMoment" not in labels
    assert "RKneeMoment" in labels and "LKneeAngles" in labels
    assert list(df.columns) == mekDiscretePoints.COLUMNS


def test_benedetti_empty_group_returns_empty_frame():
    df = mekDiscretePoints.BenedettiProcedure().detect(FakeGroup(groups={"Normalize": FakeGroup()}))
    assert df.empty and list(df.columns) == mekDiscretePoints.COLUMNS


@needs_moveck
def test_benedetti_ankle_moment_frame_rows(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.BenedettiProcedure().detect(group)
    for label in ["LAnkleMoment", "RAnkleMoment"]:
        if mekLib.gatherCyclesByTrial(group, "Kinetics/Moments", label):
            break
    trial, cycle, values, stance = _first_cycle(group, "Kinetics/Moments", label)
    side = label[0]
    rows = df[(df.VariableLabel == label) & (df.Trial == trial) & (df.Cycle == cycle)]
    # AM1 = min of column 0 over [0:stance), TAM1 its frame (the other frame rows likewise)
    assert rows[rows.Label == side + "TAM1"].Value.item() == np.argmin(values[0:stance, 0])
    assert rows[rows.Label == side + "TAM2"].Value.item() == np.argmax(values[0:stance, 0])
    assert rows[rows.Label == side + "TAM3"].Value.item() == np.argmax(values[0:stance, 2])
    assert rows[rows.Label == side + "TAM4"].Value.item() == np.argmin(values[0:stance, 2])
    assert rows[rows.Label == side + "AM1"].Value.item() == pytest.approx(values[0:stance, 0].min())
    assert list(rows.Label)[:4] == [side + "AM1", side + "TAM1", side + "AM2", side + "TAM2"]


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_benedetti_frame_rows_have_frame_description(storage_group, condition):
    df = mekDiscretePoints.BenedettiProcedure().detect(storage_group(condition))
    frameRows = df[df.Label.str[1:].str.startswith("T")]
    assert not frameRows.empty
    assert frameRows.DiscretePointDescription.str.strip().str.startswith("frame of").all()
    assert not df[~df.Label.isin(frameRows.Label)].DiscretePointDescription.str.startswith("frame of").any()
    ankle = df[df.VariableLabel == "LAnkleAngles"]
    assert "LTA9" in set(ankle.Label) and "LTK9" not in set(ankle.Label)


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_benedetti_A5_tests_full_cycle_value(storage_group, condition):
    from pyCGM2.Signal.detect_peaks import detect_peaks
    group = storage_group(condition)
    df = mekDiscretePoints.BenedettiProcedure().detect(group)
    nPeaks = 0
    for trial, cycle, v, attrs in mekLib.gatherCyclesByTrial(group, "Kinematics/Angles", "LAnkleAngles"):
        stance = attrs["footOff"]
        begin = stance - 10
        values = v[:, 0]
        expected = "NA"
        expectedComment = None
        indexes = detect_peaks(values[begin:101], valley=True).tolist()
        for ind in indexes:
            if values[begin + ind] < values[stance]:
                expected = begin + ind
                expectedComment = " warning : value before TO" if expected < stance else ""
                break
        rows = df[(df.VariableLabel == "LAnkleAngles") & (df.Trial == trial) & (df.Cycle == cycle)]
        got = rows[rows.Label == "LTA5"].Value.item()
        assert got == expected
        if expectedComment is not None:  # a valley satisfied the rule: no "no peak found"
            assert set(rows[rows.Label.isin(["LA5", "LTA5"])].Comment) == {expectedComment}
        if expected != "NA":
            nPeaks += 1
            assert rows[rows.Label == "LA5"].Value.item() == pytest.approx(values[expected])
    assert nPeaks > 0 or condition != SESSION1, "no A5 peak found on the sample cycles"


# ---------------------------------------------------------------------------
# Goldberg
# ---------------------------------------------------------------------------
@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_goldberg_matches_old_module(storage_group, condition):
    group = storage_group(condition)
    new = mekDiscretePoints.GoldbergProcedure().detect(group)
    old = discretePointProcedures.GoldbergProcedure().detect(stubAnalysis(group)).reset_index(drop=True)
    assert not new.empty
    assert len(new) == len(old)
    for column in ["VariableLabel", "EventContext", "Axis", "Label",
                   "DiscretePointProcedure", "DiscretePointDescription", "Comment"]:
        assert list(new[column]) == list(old[column]), column
    _same_values(new.Value, old.Value)
    assert list(new.columns) == mekDiscretePoints.COLUMNS


@needs_moveck
def test_goldberg_knee_moment_uses_matching_kinematic_cycle(storage_group):
    df = mekDiscretePoints.GoldbergProcedure().detect(storage_group(SESSION1))
    assert sorted(df[df.VariableLabel == "RKneeMoment"].Cycle.unique()) == [1, 2]


@needs_moveck
def test_goldberg_trial_and_cycle_columns(storage_group):
    group = storage_group(SESSION1)
    df = mekDiscretePoints.GoldbergProcedure().detect(group)
    assert set(df.Trial) == {"20220323-AB-S-NNNN-dyn 01.c3d"}
    assert set(df.Label.str[1:]) == {"G%i" % n for n in range(1, 8)}


def test_goldberg_skips_side_without_moments():
    df = mekDiscretePoints.GoldbergProcedure().detect(_fake_side_without_moments())
    assert "LKneeMoment" not in set(df.VariableLabel)
    assert "RKneeMoment" in set(df.VariableLabel) and "LKneeAngles" in set(df.VariableLabel)
    assert list(df.columns) == mekDiscretePoints.COLUMNS


def test_goldberg_empty_group_returns_empty_frame():
    df = mekDiscretePoints.GoldbergProcedure().detect(FakeGroup(groups={"Normalize": FakeGroup()}))
    assert df.empty and list(df.columns) == mekDiscretePoints.COLUMNS


# ---------------------------------------------------------------------------
# contralateral events, pointSuffix, condition group check
# ---------------------------------------------------------------------------
def _knee_hip_ankle_condition(contralateralFootOff=(0, 12), suffix=""):
    """L hip/knee/ankle angle and knee moment cycles of one trial; cycle i has the
    ``controlateral_footOff`` ``contralateralFootOff[i]``."""
    def label(family):
        return FakeGroup(sets={"Cycle%i" % i: FakeSet(
            np.random.default_rng(10 * i + family).normal(size=(101, 3)),
            {"footOff": 60, "controlateral_footOff": cfo, "controlateral_footStrike": 50})
            for i, cfo in enumerate(contralateralFootOff)})
    angles = FakeGroup(groups={"T.c3d": FakeGroup(groups={
        "L" + name + suffix: label(n) for n, name in enumerate(["HipAngles", "KneeAngles", "AnkleAngles"])})})
    moments = FakeGroup(groups={"T.c3d": FakeGroup(groups={"LKneeMoment" + suffix: label(5)})})
    normalize = FakeGroup(groups={
        "Kinematics": FakeGroup(groups={"Angles": angles}),
        "Kinetics": FakeGroup(groups={"Moments": moments})})
    return FakeGroup(groups={"Normalize": normalize})


def _rows(df, label, cycle):
    return df[(df.Label == label) & (df.Cycle == cycle)]


def test_benedetti_missing_contralateral_event_gives_NA(monkeypatch):
    warnings = []
    monkeypatch.setattr(mekDiscretePoints.LOGGER.logger, "warning", warnings.append)
    group = _knee_hip_ankle_condition()
    df = mekDiscretePoints.BenedettiProcedure().detect(group)
    for label in ["LH2", "LK2", "LA2"]:
        row = _rows(df, label, 0)
        assert row.Value.item() == "NA" and row.Comment.item() == "missing contralateral event", label
        valid = _rows(df, label, 1)
        assert not isinstance(valid.Value.item(), str) and valid.Comment.item() == "", label
    knee = mekDiscretePoints.buildCycleSet(group, "Kinematics/Angles", "LKneeAngles", "Left")
    assert list(knee.contralateralValid) == [False, True]
    assert _rows(df, "LK2", 1).Value.item() == pytest.approx(knee.values[1][12, 0])
    # points not depending on contralateral events are unchanged on the invalid cycle
    assert _rows(df, "LK1", 0).Value.item() == pytest.approx(knee.values[0][0, 0])
    assert _rows(df, "LK4", 0).Value.item() == pytest.approx(knee.values[0][60, 0])
    assert _rows(df, "LK3", 0).Comment.item() == ""
    assert set(df[df.Comment == "missing contralateral event"].Label) == {"LH2", "LK2", "LA2"}
    assert warnings and any("missing contralateral event" in w for w in warnings)


@pytest.mark.parametrize("cfo, cfs", [(0, 50), (12, 0), (12, 70), (55, 50)])
def test_contralateral_validity_rule(cfo, cfs):
    group = FakeGroup(groups={"Normalize": FakeGroup(groups={"Kinematics": FakeGroup(groups={
        "Angles": FakeGroup(groups={"T.c3d": FakeGroup(groups={"LKneeAngles": FakeGroup(sets={
            "Cycle0": FakeSet(np.zeros((101, 3)), {"footOff": 60, "controlateral_footOff": cfo,
                                                   "controlateral_footStrike": cfs})})})})})})})
    cs = mekDiscretePoints.buildCycleSet(group, "Kinematics/Angles", "LKneeAngles", "Left")
    assert list(cs.contralateralValid) == [False]


def test_goldberg_missing_contralateral_event_gives_NA():
    group = _knee_hip_ankle_condition()
    df = mekDiscretePoints.GoldbergProcedure().detect(group)
    row = _rows(df, "LG6", 0)
    assert row.Value.item() == "NA" and row.Comment.item() == "missing contralateral event"
    moment = mekDiscretePoints.buildCycleSet(group, "Kinetics/Moments", "LKneeMoment", "Left")
    assert _rows(df, "LG6", 1).Value.item() == pytest.approx(moment.values[1][50:61, 0].mean())
    # G7 and the kinematic points do not depend on contralateral events
    assert not isinstance(_rows(df, "LG7", 0).Value.item(), str)
    assert not isinstance(_rows(df, "LG1", 0).Value.item(), str)
    assert set(df[df.Comment == "missing contralateral event"].Label) == {"LG6"}


@pytest.mark.parametrize("procedure", [mekDiscretePoints.MaxMinProcedure,
                                       mekDiscretePoints.BenedettiProcedure,
                                       mekDiscretePoints.GoldbergProcedure])
def test_point_suffix_reads_suffixed_labels_unsuffixed_variable_label(procedure):
    group = _knee_hip_ankle_condition(contralateralFootOff=(12, 12), suffix="_sfx")
    df = procedure(pointSuffix="sfx").detect(group)
    assert not df.empty
    assert "LKneeAngles" in set(df.VariableLabel)
    assert not df.VariableLabel.str.endswith("_sfx").any()
    assert procedure().detect(group).empty  # unsuffixed labels are absent


@pytest.mark.parametrize("procedure", [mekDiscretePoints.MaxMinProcedure,
                                       mekDiscretePoints.BenedettiProcedure,
                                       mekDiscretePoints.GoldbergProcedure])
def test_detect_rejects_non_condition_group(procedure):
    with pytest.raises(ValueError, match="Normalize"):
        procedure().detect(FakeGroup(groups={"Kinematics": FakeGroup()}))


def test_matchCycleSet_warns_on_missing_pair(monkeypatch):
    warnings = []
    monkeypatch.setattr(mekDiscretePoints.LOGGER.logger, "warning", warnings.append)
    fake = _fake_side_without_moments()
    ref = mekDiscretePoints.buildCycleSet(fake, "Kinetics/Moments", "RKneeMoment", "Right")
    ref.cycles = [7]
    assert mekDiscretePoints.matchCycleSet(fake, "Kinematics/Angles", "RKneeAngles", "Right", ref) is None
    assert len(warnings) == 1
    assert "RKneeAngles" in warnings[0] and "Right" in warnings[0] and "T.c3d" in warnings[0] \
        and "7" in warnings[0]
