# coding: utf-8
"""Tests of the mek Excel export of the Normalize group (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pyCGM2  # must be imported before moveck
from pyCGM2.Mek.mek import mekExport

try:
    import moveck  # noqa: F401
    HAS_MOVECK = True
except Exception:  # pragma: no cover
    HAS_MOVECK = False

SAMPLE_H5 = Path(__file__).resolve().parents[1] / "Data" / "019110886-storage.h5"
needs_moveck = pytest.mark.skipif(not HAS_MOVECK or not SAMPLE_H5.exists(),
                                  reason="moveck or the sample store not available")


# ---------------------------------------------------------------- fakes

class FakeAttr:
    def __init__(self, value):
        self._value = value

    def read(self):
        return self._value


class FakeSet:
    def __init__(self, values, attrs=None):
        self._values = np.asarray(values)
        self._attrs = attrs or {}

    def read(self):
        return self._values

    def list_attributes_name(self):
        return list(self._attrs)

    def retrieve_attribute(self, name):
        return FakeAttr(self._attrs[name])


class FakeGroup:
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


def _tree(paths):
    """{"a/b/c": FakeSet} -> nested FakeGroup."""
    root = {}
    for path, s in paths.items():
        *groups, name = path.split("/")
        node = root
        for g in groups:
            node = node.setdefault(g, {})
        node[name] = s

    def build(d):
        return FakeGroup(groups={k: build(v) for k, v in d.items() if isinstance(v, dict)},
                         sets={k: v for k, v in d.items() if not isinstance(v, dict)})
    return build(root)


ATTRS = {"footOff": np.array(60), "controlateral_footStrike": np.array(50)}


def _condition():
    angles = np.arange(303, dtype=float).reshape(101, 3)
    return _tree({
        "Normalize/Kinematics/Angles/t1.c3d/LKneeAngles/Cycle1": FakeSet(angles + 1, ATTRS),
        "Normalize/Kinematics/Angles/t1.c3d/LKneeAngles/Cycle0": FakeSet(angles, ATTRS),
        "Normalize/Kinematics/Angles/t1.c3d/RKneeAngles/Cycle0": FakeSet(angles, {"footOff": np.array(62)}),
        "Normalize/EMG/rectify/t1.c3d/LSOLEUS/Cycle0": FakeSet(np.ones((101, 1)), ATTRS),
        "Normalize/EMG/rectify/t1.c3d/LSOLEUS/notACycle": FakeSet(np.ones((101, 1))),
        "Preparation/SpatioTemporalParameters/t1.c3d/Lcadence/Cycle0": FakeSet([100.0]),
        "Preparation/SpatioTemporalParameters/t1.c3d/Lcadence/Cycle1": FakeSet([110.0]),
        "Preparation/SpatioTemporalParameters/t1.c3d/Lspeed/Cycle0": FakeSet([1.1]),
        "Preparation/SpatioTemporalParameters/t1.c3d/Rcadence/Cycle0": FakeSet([95.0]),
    })


# ---------------------------------------------------------------- helpers

def test_sheetName_sanitized_truncated_unique():
    used = set()
    assert mekExport.sheetName("Kinematics/Angles", used) == "Kinematics-Angles"
    long = "A" * 40
    first = mekExport.sheetName(long, used)
    second = mekExport.sheetName(long, used)
    assert len(first) == 31 and len(second) == 31 and first != second


@pytest.mark.parametrize("label,side", [
    ("LKneeAngles", "Left"), ("RSOLEUS", "Right"), ("soleus_l[MuscleLength]", "Left"),
    ("add_brev_r[MuscleLength]", "Right"), ("pelvis", ""),
])
def test_eventContext(label, side):
    assert mekExport.eventContext(label) == side


def test_framesHeader_matches_processing_exporter():
    header = mekExport.framesHeader(101)
    assert header[0] == "Frame0" and header[1] == "Frame001" and header[-1] == "Frame100"


# ---------------------------------------------------------------- condition tables

def test_normalizedCycles_one_table_per_family():
    tables = mekExport.normalizedCycles(_condition())
    assert set(tables) == {"Kinematics/Angles", "EMG/rectify"}


def test_normalizedCycles_rows_columns_and_attributes():
    df = mekExport.normalizedCycles(_condition())["Kinematics/Angles"]
    # 3 cycles x 3 axes, sorted by trial / label / cycle
    assert len(df) == 9
    assert list(df.columns[:5]) == ["Trial", "Label", "EventContext", "Cycle", "Axis"]
    assert {"footOff", "controlateral_footStrike"} <= set(df.columns)
    assert list(df.columns[-101:]) == mekExport.framesHeader(101)

    left0 = df[(df.Label == "LKneeAngles") & (df.Cycle == 0)]
    assert list(left0.Axis) == ["X", "Y", "Z"]
    assert (left0.EventContext == "Left").all()
    assert (left0.footOff == 60).all()
    # values: frame i of axis j = 3 i + j
    assert left0.iloc[1]["Frame0"] == 1.0 and left0.iloc[1]["Frame100"] == 301.0

    right = df[df.Label == "RKneeAngles"]
    assert (right.footOff == 62).all()
    assert right.controlateral_footStrike.isna().all()


def test_normalizedCycles_skips_non_cycle_datasets():
    emg = mekExport.normalizedCycles(_condition())["EMG/rectify"]
    assert len(emg) == 1 and emg.Axis.tolist() == ["X"]


def test_spatioTemporalParameters_wide_by_cycle():
    stp = mekExport.spatioTemporalParameters(_condition())
    assert list(stp.columns) == ["Trial", "EventContext", "Cycle", "cadence", "speed"]
    assert len(stp) == 3
    row = stp[(stp.EventContext == "Left") & (stp.Cycle == 0)].iloc[0]
    assert row.cadence == 100.0 and row.speed == 1.1
    assert np.isnan(stp[(stp.EventContext == "Left") & (stp.Cycle == 1)].iloc[0].speed)


def test_condition_without_normalize_or_stp():
    empty = FakeGroup()
    assert mekExport.normalizedCycles(empty) == {}
    assert mekExport.spatioTemporalParameters(empty).empty


# ---------------------------------------------------------------- filter

def _root():
    return FakeGroup(groups={
        "Session 1": FakeGroup(groups={"Analysis 1": FakeGroup(groups={
            "Condition1": _condition(),
            "Poses": FakeGroup(groups={"standstill": FakeGroup()}),
        })}),
        "Session 2": FakeGroup(groups={"Analysis 1": FakeGroup(groups={"Condition1": _condition()})}),
    })


def test_filter_build_sheets_and_condition_columns():
    sheets = mekExport.XlsMekExportFilter(_root()).build()
    assert list(sheets) == ["EMG-rectify", "Kinematics-Angles", "SpatioTemporalParameters"]
    kin = sheets["Kinematics-Angles"]
    assert list(kin.columns[:8]) == ["Session", "Analysis", "Condition", "Trial", "Label",
                                     "EventContext", "Cycle", "Axis"]
    assert sorted(kin.Session.unique()) == ["Session 1", "Session 2"]
    assert len(kin) == 18
    assert list(sheets["SpatioTemporalParameters"].columns[:6]) == \
        ["Session", "Analysis", "Condition", "Trial", "EventContext", "Cycle"]


def test_filter_session_selection_and_no_stp():
    sheets = mekExport.XlsMekExportFilter(_root(), spatioTemporal=False).build(session="Session 2")
    assert "SpatioTemporalParameters" not in sheets
    assert sheets["Kinematics-Angles"].Session.unique().tolist() == ["Session 2"]
    with pytest.raises(ValueError):
        mekExport.XlsMekExportFilter(_root()).build(session="Session 9")


def test_filter_export_writes_workbook(tmp_path):
    out = tmp_path / "out.xlsx"
    mekExport.XlsMekExportFilter(_root()).export(str(out))
    book = pd.read_excel(out, sheet_name=None)
    assert set(book) == {"EMG-rectify", "Kinematics-Angles", "SpatioTemporalParameters"}
    assert "footOff" in book["Kinematics-Angles"].columns


def test_filter_export_nothing(tmp_path):
    out = tmp_path / "out.xlsx"
    assert mekExport.XlsMekExportFilter(FakeGroup()).export(str(out)) == {}
    assert not out.exists()


# ---------------------------------------------------------------- real store

@needs_moveck
def test_exportNormalize_sample_store(tmp_path):
    out = tmp_path / "sample.xlsx"
    from pyCGM2.Lib.mek import export
    sheets = export.exportNormalize(str(SAMPLE_H5), str(out))
    assert out.exists()
    assert {"Kinematics-Angles", "Kinetics-Moments", "SpatioTemporalParameters"} <= set(sheets)
    kin = sheets["Kinematics-Angles"]
    assert {"footOff", "controlateral_footOff", "controlateral_footStrike"} <= set(kin.columns)
    assert kin[["footOff"]].notna().all().all()
    # every kinematic cycle has its spatio-temporal row
    keys = ["Session", "Analysis", "Condition", "Trial", "EventContext", "Cycle"]
    merged = kin[keys].drop_duplicates().merge(sheets["SpatioTemporalParameters"], on=keys, how="left")
    assert merged["cadence"].notna().all()
