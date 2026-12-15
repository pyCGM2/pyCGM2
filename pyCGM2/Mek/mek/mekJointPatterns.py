"""
This module evaluates the joint-pattern rules (Excel files such as ``Nieuwenhuys2017``)
on the condition groups of a moveck data store (``{ipp}-storage.h5``).

It is the Mek port of ``pyCGM2.Processing.JointPatterns``:

- pure helpers: the cycle phases, the frame limits of a ``CyclePeriod``, the methods applied
  to a curve and the status of a value;
- curve readers (`meanCurve`, `representativeCurve`) built on ``mekLib.gatherCyclesByTrial``;
- `XlsJointPatternProcedure` and `JointPatternFilter`, with the API of the old module but
  taking a moveck condition group (e.g. ``Session 1/Analysis 1/Condition1``) instead of an
  ``Analysis`` instance.

The rules are evaluated on the mean curve of the condition (``curve="mean"``, default) or on
the representative cycle of each context (``curve="representative"``, Sangeux 2015). The
differences from the old module are listed in `XlsJointPatternProcedure`.

Nothing is written to the data store.

The phases the old module reads from ``Analysis.*Stats.pst`` come from the attributes of
each cycle (in % of the cycle):

- ``stancePhase`` = ``footOff``
- ``doubleStance1`` = ``controlateral_footOff``
- ``doubleStance2`` = ``footOff - controlateral_footStrike``
- ``simpleStance`` = ``controlateral_footStrike - controlateral_footOff``
- ``swingPhase`` = ``100 - footOff``

References:
    Nieuwenhuys, A.; Papageorgiou, E.; Desloovere, K.; Molenaers, G.; De Laet, T. (2017)
    Statistical Parametric Mapping to Identify Differences between Consensus-Based Joint
    Patterns during Gait in Children with Cerebral Palsy. PLoS ONE, 12(1): e0169834.
"""
import re
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

import pyCGM2
from pyCGM2.Math import derivation
from pyCGM2.Mek.lib import mekLib
from pyCGM2.Mek.mek.mekDiscretePoints import checkConditionGroup
LOGGER = pyCGM2.LOGGER

_CONTRALATERAL_PHASES = ("DS1", "SS", "eSS", "mSS", "lSS", "DS2")
_PHASES = ("ST", "SW", "eSW", "mSW", "lSW") + _CONTRALATERAL_PHASES
CURVES = ("mean", "representative")
SUCCESS_VALUES = ("TRUE", "partial-primary", "partial-secondary")


def filterSuccess(patterns: pd.DataFrame) -> pd.DataFrame:
    """Keep the patterns whose ``Success`` is in `SUCCESS_VALUES` (i.e. not ``FALSE``).

    Args:
        patterns (pd.DataFrame): output of `XlsJointPatternProcedure.detectPattern`.
    """
    return patterns.loc[patterns["Success"].isin(SUCCESS_VALUES)]


def _sameStatus(status, criterion: str) -> bool:
    """Case-insensitive status comparison (the rules files write ``#23[true]`` for ``"True"``)."""
    return str(status).lower() == str(criterion).lower()


def _attr(attrs: dict, name: str) -> float:
    """Return an attribute as float; a missing attribute reads as 0."""
    if name not in attrs:
        return 0.0
    return float(np.asarray(attrs[name]).reshape(-1)[0])


def cyclePhaseValues(attrs: dict) -> Dict[str, Union[float, bool]]:
    """Compute the phase values of a cycle from its attributes.

    Args:
        attrs (dict): cycle attributes (``footOff``, ``controlateral_footOff``,
            ``controlateral_footStrike``); a missing attribute reads as 0.

    Returns:
        dict: ``stancePhase``, ``doubleStance1``, ``doubleStance2``, ``simpleStance``,
        ``swingPhase`` (% of the cycle) and ``contralateralValid`` (bool).
    """
    fo = _attr(attrs, "footOff")
    cfo = _attr(attrs, "controlateral_footOff")
    cfs = _attr(attrs, "controlateral_footStrike")
    return {
        "stancePhase": fo,
        "doubleStance1": cfo,
        "doubleStance2": fo - cfs,
        "simpleStance": cfs - cfo,
        "swingPhase": 100.0 - fo,
        "contralateralValid": bool(0 < cfo < cfs < fo < 100),
    }


def phasesFromValues(stance: float, ds1: Optional[float], ds2: Optional[float],
                     ss: Optional[float], swing: float) -> Dict[str, List[int]]:
    """Compute the phase windows (formulas of ``analysisHandler.getPhases``, ``int()`` truncation).

    Args:
        stance (float): stance phase.
        ds1 (Optional[float]): first double stance; None when contralateral events are unknown.
        ds2 (Optional[float]): second double stance; None when contralateral events are unknown.
        ss (Optional[float]): simple stance; None when contralateral events are unknown.
        swing (float): swing phase.

    Returns:
        dict: windows ``[start, end]`` keyed ``ST, SW, DS1, SS, eSS, mSS, lSS, DS2, eSW, mSW, lSW``.
        The keys needing ``ds1``/``ds2``/``ss`` are absent when one of them is None.
    """
    phases: Dict[str, List[int]] = {}
    phases["ST"] = [0, int(stance)]
    phases["SW"] = [int(stance), 100]

    if ds1 is not None and ds2 is not None and ss is not None:
        phases["DS1"] = [0, int(ds1)]
        phases["SS"] = [int(ds1), int(stance - ds2)]
        phases["eSS"] = [int(ds1), int(ds1 + 1 / 3.0 * ss)]
        phases["mSS"] = [int(ds1 + 1 / 3.0 * ss), int(ds1 + 2 / 3.0 * ss)]
        phases["lSS"] = [int(ds1 + 2 / 3.0 * ss), int(stance - ds2)]
        phases["DS2"] = [int(stance - ds2), int(stance)]

    phases["eSW"] = [int(stance), int(stance + 1 / 3.0 * swing)]
    phases["mSW"] = [int(stance + 1 / 3.0 * swing), int(stance + 2 / 3.0 * swing)]
    phases["lSW"] = [int(stance + 2 / 3.0 * swing), 100]
    return phases


def frameLimits(cyclePeriod: str, phases: Dict[str, List[int]]) -> Optional[List[int]]:
    """Return the frame limits of a ``CyclePeriod``.

    Args:
        cyclePeriod (str): ``CYCLE``, a phase name, or a range ``a->b``.
        phases (dict): output of `phasesFromValues`.

    Returns:
        Optional[List[int]]: ``[0, 100]`` for ``CYCLE``; ``phases[p]`` for a phase;
        ``[phases[a][0], phases[b][1]]`` for ``a->b``; None when a phase is unknown or missing.
    """
    if cyclePeriod == "CYCLE":
        return [0, 100]
    if "->" in cyclePeriod:
        before, after = cyclePeriod.split("->", 1)
        if before in phases and after in phases:
            return [phases[before][0], phases[after][1]]
        return None
    if cyclePeriod in phases:
        return list(phases[cyclePeriod])
    return None


def applyMethod(values: np.ndarray, method: str, args, frame0: int):
    """Apply a rule method to a curve.

    Same methods as the old ``XlsJointPatternProcedure._applyMethod``, except:

    - ``threshold``: the percentage is ``count * 100.0 / n`` (old: ``(count/n)/100``);
    - an empty window gives ``"NA"`` (old: exception or NaN).

    Args:
        values (np.ndarray): curve samples of the cycle period.
        method (str): method name.
        args: method argument (string of the rules file).
        frame0 (int): first frame of the cycle period.

    Returns:
        a number, ``"True"``/``"False"`` or ``"NA"``.
    """
    if len(values) == 0:
        return "NA"
    if method == "mean":
        val = np.mean(values)
    elif method == "range":
        val = np.abs(np.max(values) - np.min(values))
    elif method == "min":
        val = np.min(values)
    elif method == "max":
        val = np.max(values)
    elif method == "timing-find":
        arg = float(args)
        idx = np.argwhere(np.diff(np.sign(values - np.ones(len(values)) * arg)) != 0).reshape(-1)
        val = "NA" if idx.shape[0] == 0 else frame0 + idx[0]
    elif method == "threshold":
        a = str(args).split(",")
        thr = float(a[0])
        n = len(values)
        if a[1] == "greater":
            count = int(np.sum(np.asarray(values) > thr))
        elif a[1] == "lesser":
            count = int(np.sum(np.asarray(values) < thr))
        else:
            count = 0
        percentage = count * 100.0 / n  # not count / n * 100: 29/100*100 < 29
        val = "True" if percentage >= float(a[2]) else "False"
    elif method == "getValue":
        val = values[int(args)]
    elif method == "timing-min":
        val = frame0 + np.argmin(values)
    elif method == "timing-max":
        val = frame0 + np.argmax(values)
    elif method == "slope":
        val = values[-1] - values[0]
    elif method == "peak":
        from pyCGM2.Signal.detect_peaks import detect_peaks  # lazy: pulls matplotlib
        a = str(args).split(",")
        indexes = detect_peaks(values, mph=float(a[0]), mpd=float(a[1]), show=False, valley=False)
        val = "True" if indexes.shape[0] > 0 else "False"
    else:
        val = "NA"
    return val


def applyStatus(value: float, limits: str, status: str) -> str:
    """Return the status of a value against ``"lo,hi"`` limits.

    ``value < lo`` gives the first status (lesser), ``lo <= value <= hi`` the second
    (within), ``value > hi`` the third (greater).

    Args:
        value (float): value.
        limits (str): ``"lo,hi"``.
        status (str): ``"lesser,within,greater"`` (strings of the rules file).
    """
    lim = limits.split(",")
    st = status.split(",")
    lo, hi = float(lim[0]), float(lim[1])
    if value < lo:
        return st[0]
    if value > hi:
        return st[2]
    return st[1]


def familyOf(domain: str, variable: str) -> Optional[str]:
    """Return the ``Normalize`` family of a rule variable.

    Args:
        domain (str): ``Kinematics`` or ``Kinetics``.
        variable (str): label of the variable.

    Returns:
        Optional[str]: ``Kinematics/Angles``, ``Kinetics/Powers`` (label ending with ``Power``),
        ``Kinetics/Moments``, or None for an unknown domain.
    """
    if domain == "Kinematics":
        return "Kinematics/Angles"
    if domain == "Kinetics":
        return "Kinetics/Powers" if variable.endswith("Power") else "Kinetics/Moments"
    return None


class Curve:
    """A curve (101, n) and the phase windows it is evaluated with.

    Attributes:
        values (np.ndarray): samples (101, n).
        phases (dict): output of `phasesFromValues`.
        trial (Optional[str]): trial of a representative cycle (None for a mean curve).
        cycle (Optional[int]): index of a representative cycle (None for a mean curve).
    """

    def __init__(self, values: np.ndarray, phases: Dict[str, List[int]],
                 trial: Optional[str] = None, cycle: Optional[int] = None):
        self.values = values
        self.phases = phases
        self.trial = trial
        self.cycle = cycle


def meanCurve(group, family: str, label: str) -> Optional[Curve]:
    """Mean curve of a label over the cycles of a condition group.

    The stance and swing phases are averaged over all cycles; the contralateral phases
    (``DS1``, ``DS2``, ``SS``) over the contralateral-valid cycles only.

    Args:
        group: moveck condition group.
        family (str): family under ``Normalize``.
        label (str): variable label.

    Returns:
        Optional[Curve]: None if there is no cycle. Without a contralateral-valid cycle,
        the phases needing contralateral events are absent (a warning is logged).
    """
    gathered = mekLib.gatherCyclesByTrial(group, family, label)
    if not gathered:
        return None
    values = np.nanmean(np.stack([np.asarray(g[2], dtype=float) for g in gathered], axis=0), axis=0)
    pv = [cyclePhaseValues(g[3]) for g in gathered]
    stance = float(np.mean([p["stancePhase"] for p in pv]))
    swing = float(np.mean([p["swingPhase"] for p in pv]))
    valid = [p for p in pv if p["contralateralValid"]]
    if valid:
        ds1 = float(np.mean([p["doubleStance1"] for p in valid]))
        ds2 = float(np.mean([p["doubleStance2"] for p in valid]))
        ss = float(np.mean([p["simpleStance"] for p in valid]))
    else:
        ds1 = ds2 = ss = None
        LOGGER.logger.warning("[pyCGM2] - no cycle with valid contralateral events for %s: "
                              "contralateral phases not available" % label)
    return Curve(values, phasesFromValues(stance, ds1, ds2, ss, swing))


def representativeCurve(group, family: str, label: str, key: Tuple[str, int]) -> Optional[Curve]:
    """Curve of the representative cycle of a label.

    Args:
        group: moveck condition group.
        family (str): family under ``Normalize``.
        label (str): variable label.
        key (Tuple[str, int]): ``(trial, cycleIndex)`` of the representative cycle.

    Returns:
        Optional[Curve]: the cycle with its own phases (contralateral phases absent when the
        cycle is not contralateral-valid); None, with a warning, if the cycle is absent.
    """
    for trial, cycle, values, attrs in mekLib.gatherCyclesByTrial(group, family, label):
        if (trial, cycle) != (key[0], key[1]):
            continue
        p = cyclePhaseValues(attrs)
        if p["contralateralValid"]:
            phases = phasesFromValues(p["stancePhase"], p["doubleStance1"], p["doubleStance2"],
                                      p["simpleStance"], p["swingPhase"])
        else:
            phases = phasesFromValues(p["stancePhase"], None, None, None, p["swingPhase"])
        return Curve(np.asarray(values, dtype=float), phases, trial=trial, cycle=cycle)
    LOGGER.logger.warning("[pyCGM2] - representative cycle %s not found for %s" % (str(tuple(key)), label))
    return None


def _isKnownCyclePeriod(cyclePeriod: str) -> bool:
    if cyclePeriod == "CYCLE":
        return True
    if "->" in cyclePeriod:
        return all(p in _PHASES for p in cyclePeriod.split("->", 1))
    return cyclePeriod in _PHASES


class JointPatternProcedure(object):
    """Base class of the joint-pattern procedures."""

    def __init__(self):
        pass


class XlsJointPatternProcedure(JointPatternProcedure):
    """Joint patterns from an Excel rules file (sheets ``data`` and ``patterns``).

    For each row of the ``data`` sheet, the curve of ``Variable`` (+ ``pointSuffix``) is read
    from the condition group (``Kinematics`` → ``Normalize/Kinematics/Angles``; ``Kinetics`` →
    ``Normalize/Kinetics/Powers`` for a ``*Power`` variable, else ``Normalize/Kinetics/Moments``),
    the window of ``CyclePeriod`` is cut (``[f0 : f1+1, Plan]``, after the ``derivate``-order
    finite difference) and ``Method`` is applied. ``Value`` is ``"NA"`` when it cannot be
    computed (a warning is logged), and then ``ValueStatus`` is ``"NA"`` too.

    Curve modes:

    - ``"mean"``: the ``nanmean`` of the label's cycles; the phases are the means over the same
      cycles of the per-cycle phase values (contralateral phases over the contralateral-valid
      cycles only), see `meanCurve`.
    - ``"representative"``: the representative cycle of the row's ``Context``
      (``mekRepresentative.Sangeux2015Procedure.setDefaultData``, labels + ``pointSuffix``), with
      its own phases. The value table gets ``Trial`` and ``Cycle`` columns (``"NA"`` when the
      context has no representative cycle).

    Deliberate differences from ``pyCGM2.Processing.JointPatterns.jointPatternProcedures``:

    1. ``threshold``: ``percentage = count * 100.0 / n``, compared to the argument (in %). The old
       ``(count/n)/100`` made the 22 Nieuwenhuys2017 ``threshold`` rules always ``"False"``: this
       changes the old results.
    2. Status: ``value < lo`` → lesser, ``lo <= value <= hi`` → within, ``value > hi`` → greater.
       The old code returned ``None`` on a bound.
    3. ``DS2`` is accepted as a ``CyclePeriod``.
    4. An unknown ``CyclePeriod`` or ``Domain`` gives ``"NA"`` and a warning. The old code raised
       ``UnboundLocalError``.
    5. An ``Id`` in ``Criteria`` absent from the ``data`` sheet raises
       ``ValueError("[pyCGM2] - pattern <pattern Id>: criteria id <ide> not found in data sheet")``.
    6. The ``"NA"`` test uses ``!=``, not ``is not``.
    7. Mean mode: a phase needing contralateral events is computed only from the
       contralateral-valid cycles. If there are none, a rule on ``DS1``, ``SS``, ``eSS``, ``mSS``,
       ``lSS``, ``DS2`` (or a ``a->b`` range using one of them) gives ``"NA"`` with a warning.
    8. An empty window (e.g. a range ``a->b`` whose start is after its end) gives ``"NA"``
       (the old code raised or returned NaN).
    9. A non-finite numeric value (NaN samples in the window) gives ``"NA"`` and a warning
       (the old code kept NaN, with a ``None`` status). A blank or non-integer ``derivate`` or
       ``Plan`` cell also gives ``"NA"`` and a warning (the old code raised).
    10. The criteria statuses are compared case-insensitively: the rules files write
        ``#23[true]`` while a ``threshold``/``peak`` value status is ``"True"``. The old exact
        comparison never matched, so the patterns 15, 16, 26, 28, 30, 31, 58, 59, 69, 71, 73
        and 74 of Nieuwenhuys2017 could never be ``TRUE``: this changes the old results.
    11. `detectPattern` adds a ``MissingCriteria`` column: the data ``Id`` (sorted, comma-separated,
        e.g. ``"12,23"``) referenced by the pattern criteria (primary and secondary) whose
        ``ValueStatus`` is ``"NA"``; ``""`` when none. It tells a ``FALSE``/``partial-*`` pattern
        caused by a missing value from an absent one. ``Success`` is unchanged (an ``"NA"``
        status never matches a criterion).

    Mean mode averages the curves of ``Kinetics/Moments`` and ``Kinetics/Powers`` over all the
    cycles of the condition, including those off the force plates (as ``Normalize`` stores them),
    unlike the old ``Analysis.kineticStats`` built on the kinetic cycles only. Nieuwenhuys2017
    has no ``Power`` rule.

    Args:
        xlsFile (str): path of the rules file.
        pointSuffix (Optional[str]): suffix of the model outputs (labels become ``label_suffix``).
        curve (str): ``"mean"`` (default) or ``"representative"``.

    Attributes:
        data (pd.DataFrame): output of the last `detectValue`.
        patterns (pd.DataFrame): output of the last `detectPattern`.

    Raises:
        ValueError: If ``curve`` is not ``"mean"`` or ``"representative"``.
    """

    def __init__(self, xlsFile: str, pointSuffix: Optional[str] = None, curve: str = "mean"):
        super(XlsJointPatternProcedure, self).__init__()
        if curve not in CURVES:
            raise ValueError("[pyCGM2] - curve [%s] unknown: %s expected" % (curve, " or ".join(CURVES)))
        self.pointSuffix = ("_" + pointSuffix) if pointSuffix is not None else ""
        self.curve = curve
        self.m_xls = pd.ExcelFile(xlsFile)
        self.data = None
        self.patterns = None

    def _representativeKeys(self, group) -> Dict[str, Tuple[str, int]]:
        from pyCGM2.Mek.mek import mekRepresentative  # lazy: only the representative mode needs it
        proc = mekRepresentative.Sangeux2015Procedure()
        proc.setDefaultData()
        if self.pointSuffix:
            for context in proc.m_data:
                proc.m_data[context] = [[label + self.pointSuffix, axes] for label, axes in proc.m_data[context]]
        return mekRepresentative.RepresentativeCycleFilter(group, proc).run()

    def _value(self, index, row, variable: str, curve: Optional[Curve]):
        """Value of a row (or ``"NA"``, with a warning)."""
        if curve is None:
            LOGGER.logger.warning("[pyCGM2] - row (%i): no curve for [%s,%s]" % (index, variable, row["Context"]))
            return "NA"

        cyclePeriod = str(row["CyclePeriod"])
        frames = frameLimits(cyclePeriod, curve.phases)
        if frames is None:
            if _isKnownCyclePeriod(cyclePeriod):
                LOGGER.logger.warning("[pyCGM2] - row (%i): CyclePeriod [%s] needs contralateral events, "
                                      "not available for [%s,%s]" % (index, cyclePeriod, variable, row["Context"]))
            else:
                LOGGER.logger.warning("[pyCGM2] - row (%i): CyclePeriod [%s] unknown" % (index, cyclePeriod))
            return "NA"

        try:
            derivate = int(row["derivate"])
            plan = int(row["Plan"])
        except (TypeError, ValueError):
            LOGGER.logger.warning("[pyCGM2] - row (%i): derivate [%s] or Plan [%s] is not an integer"
                                  % (index, row["derivate"], row["Plan"]))
            return "NA"
        if derivate == 0:
            dataArray = curve.values
        elif derivate == 1:
            dataArray = derivation.firstOrderFiniteDifference(curve.values, 1)
        elif derivate == 2:
            dataArray = derivation.secondOrderFiniteDifference(curve.values, 1)
        else:
            LOGGER.logger.warning("[pyCGM2] - row (%i): derivate [%i] unknown" % (index, derivate))
            return "NA"

        if plan < 0 or plan >= dataArray.shape[1]:
            LOGGER.logger.warning("[pyCGM2] - row (%i): Plan [%i] out of range for [%s]" % (index, plan, variable))
            return "NA"
        values = dataArray[frames[0]:frames[1] + 1, plan]
        if values.shape[0] == 0:
            LOGGER.logger.warning("[pyCGM2] - row (%i): empty window %s for CyclePeriod [%s]"
                                  % (index, frames, cyclePeriod))
            return "NA"
        value = applyMethod(values, row["Method"], row["MethodArgument"], frames[0])
        if not isinstance(value, str) and not np.isfinite(value):
            LOGGER.logger.warning("[pyCGM2] - row (%i): non-finite value (NaN in the window of [%s,%s])"
                                  % (index, variable, row["Context"]))
            return "NA"
        return value

    def detectValue(self, group) -> pd.DataFrame:
        """Compute the value and the status of each row of the ``data`` sheet.

        Args:
            group: moveck condition group (e.g. ``Session 1/Analysis 1/Condition1``).

        Returns:
            pd.DataFrame: the ``data`` sheet plus ``Value`` and ``ValueStatus`` (and ``Trial``,
            ``Cycle`` in representative mode).

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(group)
        xlsData = self.m_xls.parse("data")
        xlsData["Value"] = "NA"
        xlsData["ValueStatus"] = "NA"

        keys = {}
        if self.curve == "representative":
            xlsData["Trial"] = "NA"
            xlsData["Cycle"] = "NA"
            keys = self._representativeKeys(group)

        curves = {}  # (family, variable[, key]) -> Optional[Curve], read once per call
        for index in xlsData.index:
            row = xlsData.loc[index]
            context = row["Context"]
            variable = row["Variable"] + self.pointSuffix

            value = "NA"
            family = familyOf(row["Domain"], variable)
            if family is None:
                LOGGER.logger.warning("[pyCGM2] - row (%i): Domain [%s] unknown" % (index, row["Domain"]))
            elif self.curve == "mean":
                if (family, variable) not in curves:
                    curves[family, variable] = meanCurve(group, family, variable)
                value = self._value(index, row, variable, curves[family, variable])
            else:
                key = keys.get(context)
                if key is None:
                    LOGGER.logger.warning("[pyCGM2] - row (%i): no representative cycle for context [%s]"
                                          % (index, context))
                else:
                    xlsData.at[index, "Trial"] = key[0]
                    xlsData.at[index, "Cycle"] = key[1]
                    cacheKey = (family, variable, key)
                    if cacheKey not in curves:
                        curves[cacheKey] = representativeCurve(group, family, variable, key)
                    value = self._value(index, row, variable, curves[cacheKey])

            if isinstance(value, str) and value == "NA":
                valueStatus = "NA"
            elif isinstance(value, str):  # "True" / "False"
                valueStatus = value
            else:
                valueStatus = applyStatus(value, row["Ranges"], row["status [lesser,within,greater]"])

            xlsData.at[index, "Value"] = value
            xlsData.at[index, "ValueStatus"] = valueStatus

        self.data = xlsData
        return xlsData

    def _status(self, patternId, ide: int):
        rowData = self.data[self.data["Id"] == ide]
        if rowData.empty:
            raise ValueError("[pyCGM2] - pattern %s: criteria id %s not found in data sheet" % (patternId, ide))
        return rowData["ValueStatus"].iloc[0]

    def detectPattern(self) -> pd.DataFrame:
        """Evaluate the ``patterns`` sheet on the statuses of the last `detectValue`.

        Returns:
            pd.DataFrame: the ``patterns`` sheet plus ``Success`` (``TRUE``, ``FALSE``,
            ``partial-primary`` or ``partial-secondary``) and ``MissingCriteria`` (data ``Id``
            of the criteria whose ``ValueStatus`` is ``"NA"``, e.g. ``"12,23"``, or ``""``).

        Raises:
            ValueError: If `detectValue` was not called, or a criteria ``Id`` is absent from the
                ``data`` sheet.
        """
        if self.data is None:
            raise ValueError("[pyCGM2] - call detectValue before detectPattern")
        xlsPatterns = self.m_xls.parse("patterns")
        xlsPatterns["Success"] = "NA"
        xlsPatterns["MissingCriteria"] = ""

        for index in xlsPatterns.index:
            row = xlsPatterns.loc[index]
            patternId = row["Id"]
            primaries, secondaries = JointPatternFilter.interpretCriteria(row["Criteria"])

            flag1 = True
            if primaries != []:
                count = 0
                for dict1It in primaries:
                    if _sameStatus(self._status(patternId, dict1It["ide"]), dict1It["status"]):
                        count += 1
                flag1 = count == len(primaries)

            flag2 = True
            if secondaries != []:
                for it in secondaries:
                    count = 0
                    for dict2It in it["case"]:
                        if _sameStatus(self._status(patternId, dict2It["ide"]), dict2It["status"]):
                            count += 1
                    if count < it["score"]:
                        flag2 = False
                        break

            if secondaries == []:
                success = "TRUE" if flag1 else "FALSE"
            elif primaries == []:
                success = "TRUE" if flag2 else "FALSE"
            elif flag1 and flag2:
                success = "TRUE"
            elif flag1:
                success = "partial-primary"
            elif flag2:
                success = "partial-secondary"
            else:
                success = "FALSE"
            xlsPatterns.at[index, "Success"] = success

            ides = {c["ide"] for c in primaries} | {c["ide"] for it in secondaries for c in it["case"]}
            missing = sorted(i for i in ides if str(self._status(patternId, i)) == "NA")
            xlsPatterns.at[index, "MissingCriteria"] = ",".join(str(i) for i in missing)

        self.patterns = xlsPatterns
        return self.patterns


class JointPatternFilter(object):
    """Filter running a joint-pattern procedure on a condition group.

    Args:
        jointPatternProcedure (JointPatternProcedure): procedure (e.g. `XlsJointPatternProcedure`).
        group: moveck condition group (e.g. ``Session 1/Analysis 1/Condition1``).
    """

    def __init__(self, jointPatternProcedure: JointPatternProcedure, group):
        self.m_procedure = jointPatternProcedure
        self.m_group = group

    @classmethod
    def interpretCriteria(cls, criteria: str):
        """Interpret the criteria of a pattern (parser of the old module, unchanged).

        Args:
            criteria (str): criteria (e.g. ``#1[normal]+(#3[increase]|#4[increase],1)``).

        Returns:
            Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]: primary and secondary criteria.
        """
        primaries = []
        secondaries = []

        criterias = criteria.split("+")
        for it in criterias:
            if "(" not in it:
                status = re.findall(r"\[(.*?)\]", it)[0]
                ide = re.findall(r"\#(\d{0,100})", it)[0]
                primaries.append({'status': status, 'ide': int(ide)})
            else:
                bracket = re.findall(r"\((.*?)\)", it)[0]
                score = re.findall(r",(\d{0,100})", bracket)[0]
                dict2 = {"score": int(score), "case": []}
                casesStr = re.findall("(.*?),", bracket)[0]
                cases = casesStr.split("|")
                for case in cases:
                    status = re.findall(r"\[(.*?)\]", case)[0]
                    ide = re.findall(r"\#(\d{0,100})", case)[0]
                    dict2["case"].append({'status': status, 'ide': int(ide)})
                secondaries.append(dict2)
        return primaries, secondaries

    def getValues(self) -> pd.DataFrame:
        """Return the values (``data`` sheet plus ``Value``, ``ValueStatus``).

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(self.m_group)
        return self.m_procedure.detectValue(self.m_group)

    def getPatterns(self, filter: bool = False) -> pd.DataFrame:
        """Return the patterns (``patterns`` sheet plus ``Success``).

        Args:
            filter (bool): keep only ``Success`` in ``TRUE``, ``partial-primary``,
                ``partial-secondary``. Defaults to False.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(self.m_group)
        self.m_procedure.detectValue(self.m_group)
        dataframePattern = self.m_procedure.detectPattern()
        if not filter:
            return dataframePattern
        return filterSuccess(dataframePattern)
