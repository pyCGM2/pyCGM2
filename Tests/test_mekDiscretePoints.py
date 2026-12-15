"""Tests of the mek discrete-point procedures (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
from pyCGM2.Mek.lib import mekLib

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
