"""Tests of the mek joint-pattern helpers (fakes need no moveck)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import pyCGM2  # must be imported before moveck
from pyCGM2.Mek.lib import mekLib
# the old modules pull detect_peaks -> matplotlib, which crashes if moveck is loaded first
from pyCGM2.Processing.JointPatterns import jointPatternFilters  # noqa: F401  (avoids a circular import)
from pyCGM2.Processing.JointPatterns import jointPatternProcedures
from pyCGM2.Mek.mek import mekJointPatterns

try:
    import moveck  # noqa: F401
    HAS_MOVECK = True
except Exception:  # pragma: no cover
    HAS_MOVECK = False

SAMPLE_H5 = Path(__file__).resolve().parents[1] / "Data" / "019110886-storage.h5"

# the sample store is gitignored: skip (not error) when it is absent
needs_moveck = pytest.mark.skipif(not HAS_MOVECK or not SAMPLE_H5.exists(),
                                  reason="moveck or the sample store not available")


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


def test_applyMethod_threshold_boundary_count_times_100():
    values = np.array([1.0] * 29 + [-1.0] * 71)     # 29 of 100 above 0
    assert mekJointPatterns.applyMethod(values, "threshold", "0,greater,29", 0) == "True"
    assert mekJointPatterns.applyMethod(values, "threshold", "0,greater,30", 0) == "False"


@pytest.mark.parametrize("method,args", [
    ("mean", "0"), ("range", "0"), ("threshold", "0,greater,10"), ("timing-min", "0"), ("peak", "20,0"),
])
def test_applyMethod_empty_window_is_NA(method, args):
    assert mekJointPatterns.applyMethod(np.array([]), method, args, 0) == "NA"


# ---------------------------------------------------------------- procedure and filter

RULES = pyCGM2.PYCGM2_SETTINGS_FOLDER + "jointPatterns/Nieuwenhuys2017.xlsx"
SUCCESS = {"TRUE", "FALSE", "partial-primary", "partial-secondary"}
DATA_COLUMNS = ["Id", "Domain", "status [lesser,within,greater]", "Label", "Context", "Variable",
                "derivate", "Plan", "CyclePeriod", "Method", "MethodArgument", "Ranges", "notes"]


def _writeRules(path, dataRows, patternRows):
    data = pd.DataFrame(dataRows, columns=DATA_COLUMNS)
    patterns = pd.DataFrame(patternRows, columns=["Id", "Plane", "Joint", "Context", "Phase", "Pattern",
                                                  "Criteria", "description", "notes"])
    with pd.ExcelWriter(str(path)) as writer:
        data.to_excel(writer, sheet_name="data", index=False)
        patterns.to_excel(writer, sheet_name="patterns", index=False)
    return str(path)


def _rule(ide, cyclePeriod="ST", method="mean", args=None, domain="Kinematics", variable="LKneeAngles"):
    return [ide, domain, "decrease,normal,increase", "x", "Left", variable, 0, 0, cyclePeriod, method, args,
            "-100,100", None]


def _conditionGroup(label="LKneeAngles", family=FAM):
    """A fake condition group with one Left cycle (ramp 0..100) on one trial."""
    cycle = FakeSet(np.arange(101, dtype=float).reshape(101, 1),
                    {"footOff": 60, "controlateral_footOff": 10, "controlateral_footStrike": 50})
    return _makeGroup(family, label, [("t1", 0, cycle)])


def test_procedure_rejects_unknown_curve():
    with pytest.raises(ValueError, match="curve"):
        mekJointPatterns.XlsJointPatternProcedure(RULES, curve="perCycle")


def test_interpretCriteria_unchanged():
    patterns = pd.ExcelFile(RULES).parse("patterns")
    assert len(patterns) == 84
    for criteria in patterns["Criteria"]:
        assert (mekJointPatterns.JointPatternFilter.interpretCriteria(criteria)
                == jointPatternFilters.JointPatternFilter.interpretCriteria(criteria))


def test_unknown_criteria_id_raises(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx", [_rule(1)],
                      [[1, "p", "j", "Left", None, "pat", "#1[normal]+#999[increase]", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    proc.detectValue(_conditionGroup())
    with pytest.raises(ValueError, match="999"):
        proc.detectPattern()


def test_detectValue_on_fake_group(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx",
                      [_rule(1, "ST", "max"),                 # [0, 60] -> 60
                       _rule(2, "DS2", "min"),                # [50, 60] -> 50 (DS2 accepted)
                       _rule(3, "SW->DS1", "mean"),           # [60, 10]: empty window -> NA
                       _rule(4, "XYZ", "mean"),               # unknown CyclePeriod -> NA
                       _rule(5, "ST", "mean", domain="Foo"),  # unknown Domain -> NA
                       _rule(6, "ST", "min", domain="Kinetics", variable="LKneeMoment"),  # absent -> NA
                       _rule(7, "CYCLE", "threshold", "50,greater,50")],                  # 50 of 101 > 50
                      [[1, "p", "j", "Left", None, "a", "#1[normal]+#2[normal]", None, None],
                       [2, "p", "j", "Left", None, "b", "#1[increase]", None, None],
                       [3, "p", "j", "Left", None, "c", "#1[normal]+(#3[normal]|#2[normal],1)", None, None],
                       [4, "p", "j", "Left", None, "d", "#3[normal]+(#2[normal],1)", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    values = proc.detectValue(_conditionGroup())
    assert list(values["Value"][:2]) == [60, 50]
    assert list(values["ValueStatus"][:2]) == ["normal", "normal"]
    assert list(values["Value"][2:6]) == ["NA"] * 4 and list(values["ValueStatus"][2:6]) == ["NA"] * 4
    assert values["Value"][6] == "False" and values["ValueStatus"][6] == "False"
    assert "Trial" not in values.columns and proc.data is values
    patterns = proc.detectPattern()
    assert list(patterns["Success"]) == ["TRUE", "FALSE", "TRUE", "partial-secondary"]
    assert proc.patterns is patterns


def test_filter_on_fake_group(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx", [_rule(1, "ST", "max")],
                      [[1, "p", "j", "Left", None, "a", "#1[normal]", None, None],
                       [2, "p", "j", "Left", None, "b", "#1[increase]", None, None]])
    filt = mekJointPatterns.JointPatternFilter(mekJointPatterns.XlsJointPatternProcedure(xls), _conditionGroup())
    assert filt.getValues()["Value"][0] == 60
    assert list(filt.getPatterns()["Success"]) == ["TRUE", "FALSE"]
    assert list(filt.getPatterns(filter=True)["Pattern"]) == ["a"]
    with pytest.raises(ValueError, match="Normalize"):
        mekJointPatterns.JointPatternFilter(mekJointPatterns.XlsJointPatternProcedure(xls), FakeGroup()).getValues()


def test_lowercase_true_criterion_matches(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx",
                      [_rule(1, "CYCLE", "threshold", "10,greater,50"),   # 90 of 101 > 10 -> "True"
                       _rule(2, "CYCLE", "threshold", "90,greater,50")],  # 10 of 101 > 90 -> "False"
                      [[1, "p", "j", "Left", None, "a", "#1[true]", None, None],
                       [2, "p", "j", "Left", None, "b", "#2[false]", None, None],
                       [3, "p", "j", "Left", None, "c", "(#1[true]|#2[true],1)", None, None],
                       [4, "p", "j", "Left", None, "d", "#1[false]", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    values = proc.detectValue(_conditionGroup())
    assert list(values["ValueStatus"]) == ["True", "False"]
    assert list(proc.detectPattern()["Success"]) == ["TRUE", "TRUE", "TRUE", "FALSE"]


def test_partial_primary(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx", [_rule(1, "ST", "max"), _rule(2, "ST", "min")],
                      [[1, "p", "j", "Left", None, "a", "#1[normal]+(#2[increase],1)", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    proc.detectValue(_conditionGroup())
    assert list(proc.detectPattern()["Success"]) == ["partial-primary"]


def test_missing_criteria_lists_NA_ids(tmp_path):
    xls = _writeRules(tmp_path / "rules.xlsx",
                      [_rule(1, "ST", "max"),
                       _rule(12, "ST", "min", domain="Kinetics", variable="LKneeMoment"),  # absent -> NA
                       _rule(3, "ST", "max", domain="Kinetics", variable="LHipPower")],    # absent -> NA
                      [[1, "p", "j", "Left", None, "a", "#1[normal]", None, None],
                       [2, "p", "j", "Left", None, "b", "#1[normal]+(#3[normal]|#12[increase],1)", None, None],
                       [3, "p", "j", "Left", None, "c", "#12[decrease]+#3[normal]", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    proc.detectValue(_conditionGroup())
    patterns = proc.detectPattern()
    assert list(patterns["MissingCriteria"]) == ["", "3,12", "3,12"]
    assert list(patterns["Success"]) == ["TRUE", "partial-primary", "FALSE"]  # success logic unchanged


@pytest.mark.parametrize("column", ["Plan", "derivate"])
def test_blank_plan_or_derivate_gives_NA(tmp_path, column):
    good = _rule(1, "ST", "max")
    bad = _rule(2, "ST", "max")
    bad[DATA_COLUMNS.index(column)] = None
    xls = _writeRules(tmp_path / "rules.xlsx", [good, bad],
                      [[1, "p", "j", "Left", None, "a", "#2[normal]", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    values = proc.detectValue(_conditionGroup())
    assert values["Value"][0] == 60
    assert values["Value"][1] == "NA" and values["ValueStatus"][1] == "NA"
    patterns = proc.detectPattern()
    assert list(patterns["Success"]) == ["FALSE"] and list(patterns["MissingCriteria"]) == ["2"]


def test_filterSuccess_keeps_success_values():
    df = pd.DataFrame({"Success": ["TRUE", "FALSE", "partial-primary", "partial-secondary", "NA"]})
    assert list(mekJointPatterns.filterSuccess(df)["Success"]) == ["TRUE", "partial-primary", "partial-secondary"]


# ---------------------------------------------------------------- sample store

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


@needs_moveck
def test_filter_rejects_non_condition_group(storage_group):
    filt = mekJointPatterns.JointPatternFilter(mekJointPatterns.XlsJointPatternProcedure(RULES),
                                               storage_group("Session 1/Analysis 1"))
    with pytest.raises(ValueError, match="Normalize"):
        filt.getValues()
    with pytest.raises(ValueError, match="Normalize"):
        filt.getPatterns()


class _Stats:
    def __init__(self):
        self.data = {}
        self.pst = {}


class _StubAnalysis:
    def __init__(self):
        self.kinematicStats = _Stats()
        self.kineticStats = _Stats()


def _phaseMeans(group, family, label):
    """The phase means meanCurve uses: stance/swing on all cycles, the others on contralateral-valid ones."""
    pv = [mekJointPatterns.cyclePhaseValues(g[3])
          for g in mekLib.gatherCyclesByTrial(group, family, label)]
    valid = [p for p in pv if p["contralateralValid"]]
    out = {name: float(np.mean([p[name] for p in pv])) for name in ("stancePhase", "swingPhase")}
    out.update({name: float(np.mean([p[name] for p in valid]))
                for name in ("doubleStance1", "doubleStance2", "simpleStance")})
    return out


def _phasesOf(means):
    return mekJointPatterns.phasesFromValues(means["stancePhase"], means["doubleStance1"],
                                             means["doubleStance2"], means["simpleStance"],
                                             means["swingPhase"])


@needs_moveck
def test_mean_mode_matches_old_module_on_sample(storage_group):
    group = storage_group("Session 1/Analysis 1/Condition1")
    rules = pd.ExcelFile(RULES).parse("data")

    analysis = _StubAnalysis()
    kneePhases = {}
    for domain, stats, kinematicLabel in (("Kinematics", analysis.kinematicStats, "KneeAngles"),
                                          ("Kinetics", analysis.kineticStats, "KneeMoment")):
        for ctx in ("Left", "Right"):
            knee = ctx[0] + kinematicLabel
            means = _phaseMeans(group, mekJointPatterns.familyOf(domain, knee), knee)
            for name, value in means.items():
                stats.pst[name, ctx] = {"mean": value}
            kneePhases[domain, ctx] = _phasesOf(means)
    for _, row in rules.iterrows():
        family = mekJointPatterns.familyOf(row["Domain"], row["Variable"])
        curve = mekJointPatterns.meanCurve(group, family, row["Variable"])
        stats = analysis.kinematicStats if row["Domain"] == "Kinematics" else analysis.kineticStats
        stats.data[row["Variable"], row["Context"]] = {"mean": curve.values}

    old = jointPatternProcedures.XlsJointPatternProcedure(RULES).detectValue(analysis)
    new = mekJointPatterns.XlsJointPatternProcedure(RULES).detectValue(group)

    compared = 0
    for i, row in rules.iterrows():
        if row["Method"] == "threshold" or row["CyclePeriod"] == "DS2":
            continue
        family = mekJointPatterns.familyOf(row["Domain"], row["Variable"])
        ownPhases = _phasesOf(_phaseMeans(group, family, row["Variable"]))
        if ownPhases != kneePhases[row["Domain"], row["Context"]]:
            continue  # the old module uses one pst per domain and context
        o, n = old["Value"][i], new["Value"][i]
        if isinstance(o, str):
            assert n == o, (row["Id"], o, n)
        else:
            assert np.isclose(float(n), float(o)), (row["Id"], o, n)
        assert new["ValueStatus"][i] == old["ValueStatus"][i] or old["ValueStatus"][i] is None, row["Id"]
        compared += 1
    print("old-module comparison: %i rows compared" % compared)
    assert compared == 39  # every non-threshold, non-DS2 row: none skipped


class _HideKinetics:
    """Proxy of a moveck group hiding ``Normalize/Kinetics`` (a condition without kinetics).

    The sample store has no such condition: Session 3/Analysis 1/Condition2 lacks only
    ``Kinetics/Forces``, its ``Moments`` and ``Powers`` are present.
    """

    def __init__(self, group):
        self._group = group

    def exists_group(self, path):
        if path.strip("/").startswith("Normalize/Kinetics"):
            return False
        return self._group.exists_group(path)

    def __getattr__(self, name):
        return getattr(self._group, name)


@needs_moveck
def test_missing_variable_gives_NA_and_patterns_still_run(storage_group):
    group = _HideKinetics(storage_group("Session 3/Analysis 1/Condition2"))
    filt = mekJointPatterns.JointPatternFilter(mekJointPatterns.XlsJointPatternProcedure(RULES), group)
    values = filt.getValues()
    kinetics = values[values["Domain"] == "Kinetics"]
    assert len(kinetics) > 0 and (kinetics["Value"] == "NA").all() and (kinetics["ValueStatus"] == "NA").all()
    patterns = filt.getPatterns()
    assert len(patterns) == 84 and set(patterns["Success"]) <= SUCCESS
    kineticIds = set(kinetics["Id"])
    for _, row in patterns.iterrows():
        primaries, secondaries = mekJointPatterns.JointPatternFilter.interpretCriteria(row["Criteria"])
        ids = {c["ide"] for c in primaries} | {c["ide"] for s in secondaries for c in s["case"]}
        expected = ",".join(str(i) for i in sorted(ids & kineticIds))
        assert row["MissingCriteria"] == expected, row["Id"]
    assert (patterns["MissingCriteria"] != "").any()


@needs_moveck
def test_lowercase_true_criterion_on_sample(storage_group):
    proc = mekJointPatterns.XlsJointPatternProcedure(RULES)
    values = proc.detectValue(storage_group("Session 1/Analysis 1/Condition1"))
    assert values.loc[values["Id"] == 23, "ValueStatus"].iloc[0] == "True"   # precondition
    patterns = proc.detectPattern()
    row = patterns[patterns["Id"] == 28].iloc[0]
    assert row["Criteria"] == "#23[true]" and row["Success"] == "TRUE"


@needs_moveck
def test_representative_mode_adds_trial_cycle(storage_group):
    from pyCGM2.Mek.mek import mekRepresentative
    group = storage_group("Session 1/Analysis 1/Condition1")
    proc = mekRepresentative.Sangeux2015Procedure()
    proc.setDefaultData()
    keys = mekRepresentative.RepresentativeCycleFilter(group, proc).run()

    values = mekJointPatterns.XlsJointPatternProcedure(RULES, curve="representative").detectValue(group)
    left = values[values["Context"] == "Left"]
    assert (left["Trial"] == keys["Left"][0]).all() and (left["Cycle"] == keys["Left"][1]).all()
    right = values[values["Context"] == "Right"]
    assert (right["Trial"] == keys["Right"][0]).all() and (right["Cycle"] == keys["Right"][1]).all()
    assert (values["Value"] != "NA").sum() > 0


def test_nan_in_window_gives_NA(tmp_path):
    values = np.arange(101, dtype=float).reshape(101, 1)
    values[20:25, 0] = np.nan                                  # NaN inside ST [0, 60], outside SW
    cycle = FakeSet(values, {"footOff": 60, "controlateral_footOff": 10, "controlateral_footStrike": 50})
    group = _makeGroup(FAM, "LKneeAngles", [("t1", 0, cycle)])
    xls = _writeRules(tmp_path / "rules.xlsx", [_rule(1, "ST", "max"), _rule(2, "SW", "max")],
                      [[1, "p", "j", "Left", None, "a", "#1[normal]", None, None]])
    proc = mekJointPatterns.XlsJointPatternProcedure(xls)
    out = proc.detectValue(group)
    assert out["Value"][0] == "NA" and out["ValueStatus"][0] == "NA"
    assert out["Value"][1] == 100 and out["ValueStatus"][1] == "normal"
    assert list(proc.detectPattern()["Success"]) == ["FALSE"]


def test_mean_mode_does_not_need_mekRepresentative():
    import subprocess
    import sys
    code = ("import sys; import pyCGM2; from pyCGM2.Mek.mek import mekJointPatterns; "
            "sys.exit(1 if 'pyCGM2.Mek.mek.mekRepresentative' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


# ---------------------------------------------------------------- high-level function

@needs_moveck
def test_lib_jointPatterns_all_conditions():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    values, patterns = libJp.jointPatterns(str(SAMPLE_H5), ipp="019110886")
    expected = {("Session 1", "Condition1"), ("Session 2", "Condition1"),
                ("Session 3", "Condition1"), ("Session 3", "Condition2")}
    assert set(zip(values["Session"], values["Condition"])) == expected
    assert set(zip(patterns["Session"], patterns["Condition"])) == expected
    assert len(patterns) == 84 * 4
    assert set(patterns["Ipp"]) == {"019110886"} and "Analysis" in patterns.columns


@needs_moveck
def test_lib_jointPatterns_unknown_session_raises():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    with pytest.raises(ValueError, match="Session 9"):
        libJp.jointPatterns(str(SAMPLE_H5), session="Session 9")


@needs_moveck
def test_lib_jointPatterns_unknown_reference_raises():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    with pytest.raises(FileNotFoundError, match="Nope"):
        libJp.jointPatterns(str(SAMPLE_H5), reference="Nope")


@needs_moveck
def test_lib_jointPatterns_invalid_curve_raises_without_condition():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    with pytest.raises(ValueError, match="curve"):
        libJp.jointPatterns(str(SAMPLE_H5), curve="perCycle", conditions=["X"])


@needs_moveck
def test_lib_jointPatterns_no_condition_gives_frames_with_columns():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    values, patterns = libJp.jointPatterns(str(SAMPLE_H5), analysisId=99, ipp="x")
    assert values.empty and patterns.empty
    for col in ("Id", "Value", "ValueStatus", "Ipp", "Session", "Analysis", "Condition"):
        assert col in values.columns
    for col in ("Id", "Criteria", "Success", "MissingCriteria", "Ipp", "Session", "Analysis", "Condition"):
        assert col in patterns.columns
    values, patterns = libJp.jointPatterns(str(SAMPLE_H5), conditions=["X"], curve="representative")
    assert "Trial" in values.columns and "Ipp" not in values.columns


@needs_moveck
def test_lib_jointPatterns_filter_and_independent_outputs():
    from pyCGM2.Lib.mek import jointPatterns as libJp
    values, patterns = libJp.jointPatterns(str(SAMPLE_H5), filterTrue=True)
    assert set(patterns["Success"]) <= set(mekJointPatterns.SUCCESS_VALUES) and len(patterns) > 0
    assert len(values) == len(pd.ExcelFile(RULES).parse("data")) * 4
    # per-condition values differ (no shared procedure state)
    s1 = values[values["Session"] == "Session 1"]["Value"].reset_index(drop=True)
    s2 = values[values["Session"] == "Session 2"]["Value"].reset_index(drop=True)
    assert not s1.equals(s2)


# --- flow command ----

@needs_moveck
def test_app_default_output_xlsx_two_sheets(tmp_path):
    import shutil
    from pyCGM2.Apps.flow import flowMekJointPatterns
    h5 = tmp_path / SAMPLE_H5.name
    shutil.copy(SAMPLE_H5, h5)
    args = flowMekJointPatterns.getParser().parse_args(["-s", str(h5), "-sn", "1"])
    written = flowMekJointPatterns.main(args)
    expected = tmp_path / f"{h5.stem}-Session 1-jointPatterns.xlsx"
    assert written == [str(expected)]
    sheets = pd.read_excel(expected, sheet_name=None, dtype={"Ipp": str})  # keep the leading 0 of the IPP
    assert list(sheets) == ["Values", "Patterns"]
    assert len(sheets["Patterns"]) == 84
    assert set(sheets["Patterns"].Session) == {"Session 1"}
    assert set(sheets["Patterns"].Ipp.astype(str)) == {h5.stem.replace("-storage", "")}


@needs_moveck
def test_app_csv_filter_representative_english(tmp_path):
    from pyCGM2.Apps.flow import flowMekJointPatterns
    out = tmp_path / "jp.csv"
    args = flowMekJointPatterns.getParser().parse_args(
        ["-s", str(SAMPLE_H5), "-sn", "Session 1", "-c", "Condition1", "--curve", "representative",
         "-l", "en", "--filter", "-o", str(out)])
    written = flowMekJointPatterns.main(args)
    assert written == [str(tmp_path / "jp-Values.csv"), str(tmp_path / "jp-Patterns.csv")]
    values = pd.read_csv(written[0], sep=";")
    patterns = pd.read_csv(written[1], sep=";")
    assert {"Trial", "Cycle"} <= set(values.columns)
    assert set(patterns.Success) <= {"TRUE", "partial-primary", "partial-secondary"}


def test_app_language_option():
    from pyCGM2.Apps.flow import flowMekJointPatterns
    assert flowMekJointPatterns.LANGUAGES == {"fr": "-fr", "en": ""}
    assert flowMekJointPatterns.getParser().parse_args(["-s", "x.h5"]).language == "fr"
    with pytest.raises(SystemExit):
        flowMekJointPatterns.getParser().parse_args(["-s", "x.h5", "-l", "de"])


def test_app_requires_storage_or_settings():
    from pyCGM2.Apps.flow import flowMekJointPatterns
    with pytest.raises(ValueError, match="--storage"):
        flowMekJointPatterns.main(flowMekJointPatterns.getParser().parse_args([]))


def test_app_missing_storage_raises(tmp_path):
    from pyCGM2.Apps.flow import flowMekJointPatterns
    with pytest.raises(FileNotFoundError):
        flowMekJointPatterns.main(flowMekJointPatterns.getParser().parse_args(["-s", str(tmp_path / "no.h5")]))
