"""Tests of the mek representative-cycle procedure (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pytest

import pyCGM2  # must be imported before moveck
# the old module is imported before moveck (see test_mekDiscretePoints)
from pyCGM2.Processing.Representative import representativeProcedures
from pyCGM2.Mek.lib import mekLib
from pyCGM2.Mek.mek import mekRepresentative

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


def _cycle(value):
    return FakeSet(np.full((101, 3), float(value)), {"footOff": np.array(60)})


def _condition(data):
    """data: {trial: {label: {cycleIndex: constant value}}} -> fake condition group."""
    trials = {}
    for trial, labels in data.items():
        trials[trial] = FakeGroup(groups={
            label: FakeGroup(sets={"Cycle%i" % i: _cycle(v) for i, v in cycles.items()})
            for label, cycles in labels.items()})
    angles = FakeGroup(groups={"Angles": FakeGroup(groups=trials)})
    return FakeGroup(groups={"Normalize": FakeGroup(groups={"Kinematics": angles})})


def _run(group, *data):
    proc = mekRepresentative.Sangeux2015Procedure()
    for context, label, axes in data:
        proc.setData(context, label, axes)
    return mekRepresentative.RepresentativeCycleFilter(group, proc).run()


def test_run_picks_cycle_closest_to_median():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10}},
                        "B.c3d": {"LKneeAngles": {0: 1}}})
    assert _run(group, ("Left", "LKneeAngles", [0])) == {"Left": ("B.c3d", 0)}


def test_cycles_missing_for_one_label_are_not_candidates():
    # (A, 1) is the closest to the knee median but has no hip cycle
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 5, 2: 10},
                                  "LHipAngles": {0: 0, 2: 10}}})
    out = _run(group, ("Left", "LKneeAngles", [0]), ("Left", "LHipAngles", [0]))
    assert out["Left"] in [("A.c3d", 0), ("A.c3d", 2)]


def test_missing_label_is_ignored():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10, 2: 1}}})
    out = _run(group, ("Left", "LKneeAngles", [0]), ("Left", "LFooAngles", [0]))
    assert out == {"Left": ("A.c3d", 2)}


def test_context_without_data_is_absent():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10, 2: 1}}})
    out = _run(group, ("Left", "LKneeAngles", [0]), ("Right", "RKneeAngles", [0]))
    assert "Right" not in out
    assert out["Left"] == ("A.c3d", 2)


def test_ties_pick_first_cycle_in_trial_cycle_order():
    group = _condition({"B.c3d": {"LKneeAngles": {0: 1}},
                        "A.c3d": {"LKneeAngles": {3: 1, 1: 1}}})
    assert _run(group, ("Left", "LKneeAngles", [0])) == {"Left": ("A.c3d", 1)}


def test_floating_point_near_ties_pick_first_cycle():
    # two cycles: the median is their mean, the FMDs are equal up to rounding (2nd one slightly smaller)
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0.1, 1: 0.3}}})
    assert _run(group, ("Left", "LKneeAngles", [0])) == {"Left": ("A.c3d", 0)}


def test_nan_samples_are_ignored_like_the_old_module():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10, 2: 1}}})
    nanCycle = group.retrieve_group("Normalize/Kinematics/Angles/A.c3d/LKneeAngles").retrieve_set("Cycle2")
    nanCycle._values[5, 0] = np.nan
    # median 1 on both axes (nanmedian); cycle 2: axis 0 FMD is NaN (skipped), axis 1 FMD is 0
    assert _run(group, ("Left", "LKneeAngles", [0, 1])) == {"Left": ("A.c3d", 2)}


def test_cycle_without_finite_fmd_is_not_a_candidate():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10, 2: 1}}})
    nanCycle = group.retrieve_group("Normalize/Kinematics/Angles/A.c3d/LKneeAngles").retrieve_set("Cycle2")
    nanCycle._values[5, 0] = np.nan
    # nanmedian = 1, cycle 2 has no finite FMD -> FMDs 1, 9
    assert _run(group, ("Left", "LKneeAngles", [0])) == {"Left": ("A.c3d", 0)}


def test_median_uses_all_cycles_of_the_label():
    # knee median over its 3 cycles is 4 -> cycle 1 (value 4) is the closest;
    # over the 2 candidates only (0, 4) it would be 2 -> tie -> cycle 0
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 4, 2: 5},
                                  "LHipAngles": {0: 0, 1: 0}}})
    out = _run(group, ("Left", "LKneeAngles", [0]), ("Left", "LHipAngles", [0]))
    assert out == {"Left": ("A.c3d", 1)}


def test_cycle_with_wrong_number_of_frames_raises():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10}}})
    labelGroup = group.retrieve_group("Normalize/Kinematics/Angles/A.c3d/LKneeAngles")
    labelGroup._sets["Cycle1"] = FakeSet(np.zeros((50, 3)))
    with pytest.raises(ValueError, match="LKneeAngles"):
        _run(group, ("Left", "LKneeAngles", [0]))


def test_axis_out_of_range_raises():
    group = _condition({"A.c3d": {"LKneeAngles": {0: 0, 1: 10}}})
    with pytest.raises(ValueError, match="LKneeAngles"):
        _run(group, ("Left", "LKneeAngles", [3]))


def test_not_a_condition_group_raises():
    with pytest.raises(ValueError):
        _run(FakeGroup(), ("Left", "LKneeAngles", [0]))


def test_default_data_matches_old_module():
    new = mekRepresentative.Sangeux2015Procedure()
    new.setDefaultData()
    old = representativeProcedures.Sangeux2015Procedure()
    old.setDefaultData()
    assert new.m_data == old.m_data


def test_fmd_matches_old_module():
    rng = np.random.default_rng(0)
    m, v = rng.normal(size=101), rng.normal(size=101)
    assert mekRepresentative.Sangeux2015Procedure()._calculateFmd(m, v) == pytest.approx(
        representativeProcedures.Sangeux2015Procedure()._calculateFmd(m, v))


# ---------------------------------------------------------------------------
# sample storage
# ---------------------------------------------------------------------------
needs_moveck = pytest.mark.skipif(not HAS_MOVECK, reason="moveck not available")

CONDITIONS = ["Session 1/Analysis 1/Condition1",
              "Session 2/Analysis 1/Condition1",
              "Session 3/Analysis 1/Condition1",
              "Session 3/Analysis 1/Condition2"]


@pytest.fixture(scope="module")
def ds():
    from pyCGM2.Mek.mek import mekInit
    return mekInit.Storage(storagePathFile=str(SAMPLE_H5), updateFlag=False).getStorage()


def _defaultRun(group):
    proc = mekRepresentative.Sangeux2015Procedure()
    proc.setDefaultData()
    return mekRepresentative.RepresentativeCycleFilter(group, proc).run()


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_sample_all_conditions(ds, condition):
    group = ds.root().retrieve_group(condition)
    out = _defaultRun(group)
    assert set(out) == {"Left", "Right"}
    for context, (trial, index) in out.items():
        path = "Normalize/Kinematics/Angles/%s/%sPelvisAngles" % (trial, context[0])
        assert group.exists_group(path)
        assert "Cycle%i" % index in group.retrieve_group(path).list_set_children_name()


class _Stats:
    def __init__(self):
        self.data = {}


class _Analysis:
    def __init__(self):
        self.kinematicStats = _Stats()


@needs_moveck
@pytest.mark.parametrize("condition", CONDITIONS)
def test_sample_matches_old_procedure(ds, condition):
    group = ds.root().retrieve_group(condition)
    old = representativeProcedures.Sangeux2015Procedure()
    old.setDefaultData()

    analysis = _Analysis()
    keysByContext = {}
    for context, items in old.m_data.items():
        for label, _ in items:
            gathered = mekLib.gatherCyclesByTrial(group, "Kinematics/Angles", label)
            values = [np.asarray(v) for _, _, v, _ in gathered]
            analysis.kinematicStats.data[label, context] = {
                "values": values, "median": np.nanmedian(np.stack(values), axis=0)}  # as Analysis
            keys = [(t, int(c)) for t, c, _, _ in gathered]
            # the old module indexes strides positionally: valid only if every label has the same cycles
            assert keysByContext.setdefault(context, keys) == keys

    # with 2 cycles the median is their mean: both are equally representative and the old
    # module decides on rounding noise; the new one keeps the first cycle
    expected = {context: keysByContext[context][i if len(keysByContext[context]) > 2 else 0]
                for context, i in old._run(analysis).items()}
    assert _defaultRun(group) == expected


# ---------------------------------------------------------------------------
# Lib function and flow script
# ---------------------------------------------------------------------------
LIB_COLUMNS = ["Session", "Analysis", "Condition", "EventContext", "Trial", "Cycle"]


@needs_moveck
def test_lib_representativeCycles_sample(ds):
    from pyCGM2.Lib.mek import representative
    df = representative.representativeCycles(str(SAMPLE_H5))
    assert list(df.columns) == LIB_COLUMNS
    assert len(df) == 8
    for condition in CONDITIONS:
        session, analysis, cond = condition.split("/")
        rows = df[(df.Session == session) & (df.Analysis == analysis) & (df.Condition == cond)]
        got = {r.EventContext: (r.Trial, r.Cycle) for r in rows.itertuples()}
        assert got == _defaultRun(ds.root().retrieve_group(condition))


@needs_moveck
def test_lib_session_filter():
    from pyCGM2.Lib.mek import representative
    df = representative.representativeCycles(str(SAMPLE_H5), session="Session 3")
    assert set(df.Session) == {"Session 3"} and len(df) == 4


@needs_moveck
def test_lib_unknown_session_raises():
    from pyCGM2.Lib.mek import representative
    with pytest.raises(ValueError, match="Session 9"):
        representative.representativeCycles(str(SAMPLE_H5), session="Session 9")


@needs_moveck
def test_app_writes_csv(tmp_path):
    import pandas as pd
    from pyCGM2.Apps.flow import flowMekRepresentative
    out = tmp_path / "out.csv"
    args = flowMekRepresentative.getParser().parse_args(["-s", str(SAMPLE_H5), "-o", str(out)])
    assert flowMekRepresentative.main(args) == [str(out)]
    df = pd.read_csv(out, sep=";")
    assert list(df.columns) == LIB_COLUMNS and len(df) == 8


@needs_moveck
def test_app_default_output_xlsx(tmp_path):
    import shutil
    import pandas as pd
    from pyCGM2.Apps.flow import flowMekRepresentative
    h5 = tmp_path / SAMPLE_H5.name
    shutil.copy(SAMPLE_H5, h5)
    args = flowMekRepresentative.getParser().parse_args(["-s", str(h5), "-sn", "2"])
    written = flowMekRepresentative.main(args)
    expected = tmp_path / f"{h5.stem}-Session 2-representative.xlsx"
    assert written == [str(expected)]
    assert len(pd.read_excel(expected)) == 2
