"""Tests of the mek joint-pattern helpers (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
# the old modules pull detect_peaks -> matplotlib, which crashes if moveck is loaded first
from pyCGM2.Processing.JointPatterns import jointPatternFilters  # noqa: F401  (avoids a circular import)
from pyCGM2.Processing.JointPatterns import jointPatternProcedures
from pyCGM2.Mek.mek import mekJointPatterns

try:
    import moveck  # noqa: F401
    HAS_MOVECK = True
except Exception:  # pragma: no cover
    HAS_MOVECK = False

needs_moveck = pytest.mark.skipif(not HAS_MOVECK, reason="moveck not available")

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


def test_phasesFromValues_matches_getPhases_formulas():
    p = mekJointPatterns.phasesFromValues(60.0, 10.0, 12.0, 38.0, 40.0)
    assert p["ST"] == [0, 60] and p["SW"] == [60, 100] and p["DS1"] == [0, 10]
    assert p["SS"] == [10, 48] and p["eSS"] == [10, int(10 + 38 / 3)]
    assert p["mSS"] == [int(10 + 38 / 3), int(10 + 2 * 38 / 3)] and p["lSS"] == [int(10 + 2 * 38 / 3), 48]
    assert p["DS2"] == [48, 60] and p["eSW"] == [60, int(60 + 40 / 3)] and p["lSW"][1] == 100


def test_phasesFromValues_without_contralateral_has_no_DS_keys():
    p = mekJointPatterns.phasesFromValues(60.0, None, None, None, 40.0)
    assert set(p) == {"ST", "SW", "eSW", "mSW", "lSW"}


def test_cyclePhaseValues_from_attrs():
    v = mekJointPatterns.cyclePhaseValues({"footOff": 63, "controlateral_footOff": 18,
                                           "controlateral_footStrike": 53})
    assert (v["stancePhase"], v["doubleStance1"], v["doubleStance2"], v["simpleStance"], v["swingPhase"]) == (63, 18, 10, 35, 37)
    assert v["contralateralValid"] is True
    assert mekJointPatterns.cyclePhaseValues({"footOff": 63})["contralateralValid"] is False


def test_frameLimits_cycle_range_and_missing():
    p = mekJointPatterns.phasesFromValues(60.0, 10.0, 12.0, 38.0, 40.0)
    assert mekJointPatterns.frameLimits("CYCLE", p) == [0, 100]
    assert mekJointPatterns.frameLimits("mSS->lSS", p) == [p["mSS"][0], p["lSS"][1]]
    assert mekJointPatterns.frameLimits("DS2", p) == [48, 60]
    assert mekJointPatterns.frameLimits("SS", mekJointPatterns.phasesFromValues(60.0, None, None, None, 40.0)) is None
    assert mekJointPatterns.frameLimits("XYZ", p) is None


def test_applyMethod_threshold_is_percentage():
    values = np.array([1.0] * 9 + [-1.0])           # 90 % > 0
    assert mekJointPatterns.applyMethod(values, "threshold", "0,greater,90", 0) == "True"
    assert mekJointPatterns.applyMethod(values, "threshold", "0,greater,100", 0) == "False"


def test_applyMethod_timing_find_no_crossing_is_NA():
    assert mekJointPatterns.applyMethod(np.ones(20), "timing-find", "0", 5) == "NA"
    assert mekJointPatterns.applyMethod(np.array([-1.0, -0.5, 0.5]), "timing-find", "0", 5) == 6


def test_applyStatus_bounds_are_within():
    assert mekJointPatterns.applyStatus(2.0, "2,10", "lesser,within,greater") == "within"
    assert mekJointPatterns.applyStatus(10.0, "2,10", "lesser,within,greater") == "within"
    assert mekJointPatterns.applyStatus(1.9, "2,10", "lesser,within,greater") == "lesser"
    assert mekJointPatterns.applyStatus(10.1, "2,10", "lesser,within,greater") == "greater"


@pytest.mark.parametrize("method,args", [
    ("mean", "0"), ("range", "0"), ("min", "0"), ("max", "0"), ("getValue", "7"),
    ("timing-min", "0"), ("timing-max", "0"), ("slope", "0"), ("peak", "20,0"),
])
def test_applyMethod_equals_old_procedure(method, args):
    old = jointPatternProcedures.XlsJointPatternProcedure(
        pyCGM2.PYCGM2_SETTINGS_FOLDER + "jointPatterns/Nieuwenhuys2017.xlsx")
    values = np.sin(np.linspace(0, 2 * np.pi, 101)) * 30
    assert mekJointPatterns.applyMethod(values, method, args, 3) == old._applyMethod(values, method, args, 3)


def _cycleSet(const, fo, cfo=0.0, cfs=0.0, n=1):
    return FakeSet(np.full((101, n), float(const)),
                   {"footOff": fo, "controlateral_footOff": cfo, "controlateral_footStrike": cfs})


def _makeGroup(family, label, cycles):
    """cycles: list of (trial, cycleIndex, FakeSet) -> Normalize/<family>/<trial>/<label>/Cycle<i>."""
    byTrial = {}
    for trial, idx, setObj in cycles:
        byTrial.setdefault(trial, {})["Cycle%d" % idx] = setObj
    trials = {t: FakeGroup(groups={label: FakeGroup(sets=sets)}) for t, sets in byTrial.items()}
    node = FakeGroup(groups=trials)
    for part in reversed(("Normalize/" + family).split("/")):
        node = FakeGroup(groups={part: node})
    return node


FAM = "Kinematics/Angles"


def test_familyOf():
    assert mekJointPatterns.familyOf("Kinematics", "LKneeAngles") == "Kinematics/Angles"
    assert mekJointPatterns.familyOf("Kinetics", "LKneeMoment") == "Kinetics/Moments"
    assert mekJointPatterns.familyOf("Kinetics", "LHipPower") == "Kinetics/Powers"
    assert mekJointPatterns.familyOf("Foo", "x") is None


def test_meanCurve_averages_values_and_phases():
    g = _makeGroup(FAM, "L", [("t1", 0, _cycleSet(0, 60, 10, 50)), ("t1", 1, _cycleSet(2, 64, 10, 50))])
    c = mekJointPatterns.meanCurve(g, FAM, "L")
    assert np.allclose(c.values, 1.0) and c.values.shape == (101, 1)
    assert c.phases["ST"] == [0, 62]
    assert c.trial is None and c.cycle is None


def test_meanCurve_contralateral_from_valid_cycles_only():
    g = _makeGroup(FAM, "L", [("t1", 0, _cycleSet(0, 60, 10, 50)), ("t1", 1, _cycleSet(0, 70, 0, 0))])
    c = mekJointPatterns.meanCurve(g, FAM, "L")
    assert c.phases["DS1"] == [0, 10]
    assert c.phases["ST"] == [0, int((60 + 70) / 2)]


def test_meanCurve_no_valid_contralateral_keeps_stance_phases():
    g = _makeGroup(FAM, "L", [("t1", 0, _cycleSet(0, 60)), ("t1", 1, _cycleSet(0, 64))])
    c = mekJointPatterns.meanCurve(g, FAM, "L")
    assert "ST" in c.phases and "DS1" not in c.phases


def test_meanCurve_no_cycle_is_None():
    assert mekJointPatterns.meanCurve(_makeGroup(FAM, "L", []), FAM, "L") is None


def test_representativeCurve_missing_cycle_is_None():
    g = _makeGroup(FAM, "L", [("t1", 0, _cycleSet(0, 60, 10, 50))])
    assert mekJointPatterns.representativeCurve(g, FAM, "L", ("t1", 3)) is None
    assert mekJointPatterns.representativeCurve(g, FAM, "Other", ("t1", 0)) is None


def test_representativeCurve_uses_own_cycle_phases():
    g = _makeGroup(FAM, "L", [("t1", 0, _cycleSet(0, 60, 10, 50)), ("t1", 1, _cycleSet(5, 70, 0, 0))])
    c = mekJointPatterns.representativeCurve(g, FAM, "L", ("t1", 1))
    assert np.allclose(c.values, 5.0)
    assert c.phases["ST"] == [0, 70] and "DS1" not in c.phases
    assert (c.trial, c.cycle) == ("t1", 1)
    c0 = mekJointPatterns.representativeCurve(g, FAM, "L", ("t1", 0))
    assert c0.phases["DS1"] == [0, 10]
