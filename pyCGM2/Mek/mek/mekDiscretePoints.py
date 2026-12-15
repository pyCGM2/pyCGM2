"""
This module focuses on extracting discrete points from the normalised cycles of a
moveck data store (``{ipp}-storage.h5``). Discrete points are specific values at
particular frames within a cycle.

It is the Mek port of ``pyCGM2.Processing.DiscretePoints``: the filter
`DiscretePointsFilter` calls a procedure on a condition group (e.g.
``Session 1/Analysis 1/Condition1``) instead of an ``Analysis`` instance, and returns
a ``pandas.DataFrame``. Each row keeps the trial name and the ``Cycle{i}`` index of
the cycle it comes from.

Cycles are read under ``Normalize/Kinematics/Angles`` and ``Normalize/Kinetics/Moments``.
The phases the old procedures read from ``Analysis.*Stats.pst`` come from the
attributes of each cycle:

- ``stancePhase`` = ``footOff``
- ``doubleStance1`` = ``controlateral_footOff``
- ``doubleStance2`` = ``footOff - controlateral_footStrike``

References:
    Benedetti, M. G.; Catani, F.; Leardini, A.; Pignotti, E.; Giannini, S. (1998)
    Data management in gait analysis for clinical applications.
    Clinical Biomechanics (Bristol, Avon), vol. 13, n° 3, p. 204–215. DOI: 10.1016/s0268-0033(97)00041-7.

    Goldberg, Saryn R.; Ounpuu, Sylvia; Arnold, Allison S.; Gage, James R.; Delp, Scott L. (2006)
    Kinematic and kinetic factors that correlate with improved knee flexion following
    treatment for stiff-knee gait. Journal of Biomechanics, vol. 39, n° 4, p. 689–698.
    DOI: 10.1016/j.jbiomech.2005.01.015.
"""
from collections import OrderedDict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.lib import mekLib
from pyCGM2.Processing import exporter

COLUMNS: List[str] = ["VariableLabel", "EventContext", "Axis", "Trial", "Cycle",
                      "DiscretePointProcedure", "Label", "Value",
                      "DiscretePointDescription", "Comment"]

ANGLES = "Kinematics/Angles"
MOMENTS = "Kinetics/Moments"

# comment of the "NA" rows of a discrete point needing a contralateral event absent from the cycle
MISSING_CONTRALATERAL = "missing contralateral event"


# --- cycles ----

class CycleSet(object):
    """The normalised cycles of one label, with the phases of each cycle.

    Attributes:
        label (str): Label of the variable (e.g. ``"LKneeAngles"``).
        context (str): Event context (``"Left"`` or ``"Right"``).
        trials (List[str]): Trial name of each cycle.
        cycles (List[int]): ``Cycle{i}`` index of each cycle.
        values (List[np.ndarray]): (101, n) values of each cycle.
        stancePhase (np.ndarray): ``footOff`` of each cycle (int).
        doubleStance1 (np.ndarray): ``controlateral_footOff`` of each cycle (int).
        doubleStance2 (np.ndarray): ``footOff - controlateral_footStrike`` of each cycle (int).
        contralateralValid (np.ndarray): ``True`` when the contralateral events of the cycle
            are usable, i.e. ``0 < controlateral_footOff < controlateral_footStrike < footOff < 100``.
            mekNormalize writes ``0`` for an event absent from the cycle: the discrete points
            reading ``doubleStance1`` or ``doubleStance2`` are ``"NA"`` on an invalid cycle.
    """

    def __init__(self, label: str, context: str, gathered: List):
        self.label = label
        self.context = context
        self.trials = [trial for trial, _, _, _ in gathered]
        self.cycles = [int(cycle) for _, cycle, _, _ in gathered]
        self.values = [np.asarray(values) for _, _, values, _ in gathered]
        footOff = [int(attrs["footOff"]) for _, _, _, attrs in gathered]
        contraFootOff = [int(attrs.get("controlateral_footOff", 0)) for _, _, _, attrs in gathered]
        contraFootStrike = [int(attrs.get("controlateral_footStrike", 0)) for _, _, _, attrs in gathered]
        self.stancePhase = np.array(footOff, dtype=int)
        self.doubleStance1 = np.array(contraFootOff, dtype=int)
        self.doubleStance2 = np.array([fo - cfs for fo, cfs in zip(footOff, contraFootStrike)], dtype=int)
        self.contralateralValid = np.array([0 < cfo < cfs < fo < 100 for cfo, cfs, fo
                                            in zip(contraFootOff, contraFootStrike, footOff)], dtype=bool)
        invalid = [(trial, cycle) for trial, cycle, valid
                   in zip(self.trials, self.cycles, self.contralateralValid) if not valid]
        if invalid:
            LOGGER.logger.warning(
                "[pyCGM2] - %s (%s): missing contralateral event in the cycles %s, "
                "the discrete points depending on it are NA" % (label, context, invalid))

    def __len__(self):
        return len(self.values)


def buildCycleSet(group, family: str, label: str, context: str) -> Optional[CycleSet]:
    """Gather the cycles of a label of a condition group.

    Args:
        group: moveck condition group.
        family (str): Path under ``Normalize`` (``"Kinematics/Angles"`` or ``"Kinetics/Moments"``).
        label (str): Label of the variable.
        context (str): Event context.

    Returns:
        Optional[CycleSet]: The cycle set, ``None`` when the label has no cycle.
    """
    gathered = mekLib.gatherCyclesByTrial(group, family, label)
    if not gathered:
        return None
    return CycleSet(label, context, gathered)


def matchCycleSet(group, family: str, label: str, context: str,
                  reference: CycleSet) -> Optional[CycleSet]:
    """Gather the cycles of a label matching the cycles of a reference cycle set.

    A cycle matches when it has the same trial and the same ``Cycle{i}`` index
    (e.g. the knee angle cycle a knee moment cycle comes from).

    Args:
        group: moveck condition group.
        family (str): Path under ``Normalize``.
        label (str): Label of the variable.
        context (str): Event context.
        reference (CycleSet): Cycle set giving the ``(trial, cycle)`` pairs and their order.

    Returns:
        Optional[CycleSet]: The matched cycles in the order of ``reference``,
        ``None`` if any pair is missing.
    """
    if reference is None:
        return None
    byKey = {(trial, cycle): (trial, cycle, values, attrs)
             for trial, cycle, values, attrs in mekLib.gatherCyclesByTrial(group, family, label)}
    gathered = []
    for key in zip(reference.trials, reference.cycles):
        if key not in byKey:
            LOGGER.logger.warning("[pyCGM2] - %s (%s): no cycle matching (trial %s, cycle %i) of %s"
                                  % (label, context, key[0], key[1], reference.label))
            return None
        gathered.append(byKey[key])
    if not gathered:
        return None
    return CycleSet(label, context, gathered)


def checkConditionGroup(group) -> None:
    """Check the group is a condition group (it holds ``Normalize``).

    Args:
        group: moveck group.

    Raises:
        ValueError: If ``Normalize`` is not a child group.
    """
    if not group.exists_group("Normalize"):
        raise ValueError("[pyCGM2] - the group has no [Normalize] child group: "
                         "pass a condition group (e.g. Session 1/Analysis 1/Condition1)")


def _concat(dataframes: List[pd.DataFrame]) -> pd.DataFrame:
    dataframes = [df for df in dataframes if not df.empty]
    if not dataframes:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(dataframes, ignore_index=True)[COLUMNS]


def _serie(pointLabel, context, axis, trial, cycleIndex, discretePointProcedure,
           discretePointLabel, discretePointValue, discretePointDescription,
           comment) -> pd.Series:
    """One row of the output (the label is prefixed with the side letter of ``pointLabel``)."""
    iDict = OrderedDict([('VariableLabel', pointLabel),
                         ('EventContext', context),
                         ('Axis', axis),
                         ('Trial', trial),
                         ('Cycle', cycleIndex),
                         ('DiscretePointProcedure', discretePointProcedure),
                         ('Label', pointLabel[0] + discretePointLabel),
                         ('Value', discretePointValue),
                         ('DiscretePointDescription', discretePointDescription),
                         ('Comment', comment)])
    return pd.Series(iDict)


# --- abstract procedure ----

class DiscretePointProcedure(object):
    """Abstract class of the discrete-point procedures."""

    def __init__(self):
        pass

    def detect(self, group) -> pd.DataFrame:
        """Extract the discrete points of a condition group.

        Args:
            group: moveck condition group.

        Returns:
            pd.DataFrame: Discrete points (columns `COLUMNS`).
        """
        raise NotImplementedError


# --- PROCEDURES ----

class MaxMinProcedure(DiscretePointProcedure):
    """
    Extracts the maximum and minimum values of biomechanical data points.

    Differences from ``Processing.DiscretePoints.MaxMinProcedure``:

    - the four points (min/max in stance, min/max in swing) are sibling loops, one value row
      and one frame row per point, axis and cycle (the old blocks were nested in the min
      stance loop: repeated rows, overwritten labels, swing rows named ``Benedetti``);
    - the stance phase of a moment cycle is the ``footOff`` of that moment cycle (the old
      code read the kinematic phases with the kinetic cycle index);
    - ``LPelvisAngles`` is processed once (it was listed twice);
    - ``VariableLabel`` is the label without ``pointSuffix`` (as in the old code);
    - a missing label is skipped.

    Args:
        pointSuffix (Optional[str]): Suffix to be added to model outputs.
    """

    NAME = "MaxMin"

    def __init__(self, pointSuffix: Optional[str] = None):
        super(MaxMinProcedure, self).__init__()
        self.pointSuffix = str("_" + pointSuffix) if pointSuffix is not None else ""

    def detect(self, group) -> pd.DataFrame:
        """
        Extract maximum and minimum points from a condition group.

        Moment stance phases come from each moment cycle's own ``footOff``.

        Args:
            group: moveck condition group.

        Returns:
            pd.DataFrame: A pandas DataFrame with the extracted extrema points.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(group)
        dataframes = []
        for side, context in [("L", "Left"), ("R", "Right")]:
            for name in ["PelvisAngles", "HipAngles", "KneeAngles", "AnkleAngles",
                         "HipMoment", "KneeMoment", "AnkleMoment"]:
                pointLabel = side + name
                family = ANGLES if name.endswith("Angles") else MOMENTS
                cs = buildCycleSet(group, family, pointLabel + self.pointSuffix, context)
                if cs is None:
                    continue
                dataframes.append(self.__getExtrema(cs, pointLabel, context))
        return _concat(dataframes)

    def __getExtrema(self, cs: CycleSet, pointLabel: str, context: str) -> pd.DataFrame:
        # Windows of Processing/DiscretePoints/discretePointProcedures.py: stance is
        # values[0:stance+1], swing is values[stance:101] (frame offset by stance).
        # Unlike the old code, the four points are sibling loops (the old ones were
        # nested in the min stance loop) and every row is named MaxMin.
        points = [(["minST", "TminST"], ["min stance", "frame of min stance"], "stance", np.min, np.argmin),
                  (["maxST", "TmaxST"], ["max stance", "frame of max stance"], "stance", np.max, np.argmax),
                  (["minSW", "TminSW"], ["min swing", "frame of min swing"], "swing", np.min, np.argmin),
                  (["maxSW", "TmaxSW"], ["max swing", "frame of max swing"], "swing", np.max, np.argmax)]
        axes = ["X", "Y", "Z"]

        series = []
        for axInd in range(0, len(axes)):
            for label, desc, phase, extremum, argExtremum in points:
                for i in range(0, len(cs.values)):
                    stance = int(cs.stancePhase[i])
                    if phase == "stance":
                        window = cs.values[i][0:stance + 1, axInd]
                        offset = 0
                    else:
                        window = cs.values[i][stance:101, axInd]
                        offset = stance
                    value = extremum(window)
                    frame = offset + argExtremum(window)

                    series.append(_serie(pointLabel, context, axes[axInd],
                                         cs.trials[i], cs.cycles[i], MaxMinProcedure.NAME,
                                         label[0], value, desc[0], ""))
                    series.append(_serie(pointLabel, context, axes[axInd],
                                         cs.trials[i], cs.cycles[i], MaxMinProcedure.NAME,
                                         label[1], frame, desc[1], ""))

        return pd.DataFrame(series)


# --- Benedetti / Goldberg helpers ----

def _put(series: List, procedure: str, cs: CycleSet, i: int, pointLabel: str, context: str,
         axis: str, label: str, value, desc: str, comment: str = "") -> None:
    """Append the row of cycle ``i`` of a procedure (``procedure`` = its ``NAME``)."""
    series.append(_serie(pointLabel, context, axis, cs.trials[i], cs.cycles[i],
                         procedure, label, value, desc, comment))


def _window(cs: CycleSet, i: int, col: int, phase: str):
    """Values of one axis over a phase of cycle ``i`` and the frame offset of the window."""
    values = cs.values[i]
    stance = int(cs.stancePhase[i])
    if phase == "stance":
        return values[0:stance, col], 0
    if phase == "swing":
        return values[stance:101, col], stance
    return values[:, col], 0


_EXTREMA = {"min": (np.min, np.argmin), "max": (np.max, np.argmax)}


def _stanceExtrema(series: List, cs: CycleSet, pointLabel: str, context: str, axis: str,
                   col: int, entries: List) -> None:
    """Stance extrema of one axis, rows interleaved per cycle.

    For each cycle, each entry ``(label, kind, desc)`` gives a value row ``label`` and a
    frame row ``"T" + label`` (description ``"frame of " + desc``), in the order of ``entries``.
    Used by the moment blocks, whose old row order is interleaved per cycle.

    Args:
        entries (List): ``(label, kind, desc)`` with ``kind`` = ``"min"`` or ``"max"``.
    """
    for i in range(0, len(cs.values)):
        window, _ = _window(cs, i, col, "stance")
        for label, kind, desc in entries:
            func, argFunc = _EXTREMA[kind]
            _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, label, func(window), desc)
            _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, "T" + label,
                 argFunc(window),
                 "frame of " + desc.strip())


def _extremum(series: List, cs: CycleSet, pointLabel: str, context: str, axis: str,
              labels: List[str], descs: List[str], col: int, phase: str, kind: str) -> None:
    """Value and frame of the min/max of an axis over a phase (one pair of rows per cycle).

    Args:
        kind (str): ``"min"`` or ``"max"``.
    """
    func, argFunc = _EXTREMA[kind]
    for i in range(0, len(cs.values)):
        window, offset = _window(cs, i, col, phase)
        value = func(window)
        frame = offset + argFunc(window)
        _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, labels[0], value, descs[0])
        _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, labels[1], frame, descs[1])


def _single(series: List, cs: CycleSet, pointLabel: str, context: str, axis: str,
            label: str, desc: str, compute, contralateral: bool = False) -> None:
    """One row per cycle, the value being ``compute(values, stance, loadingResponse)``.

    Args:
        contralateral (bool): ``compute`` reads ``loadingResponse`` (``doubleStance1``): the
            value is ``"NA"`` (comment `MISSING_CONTRALATERAL`) on a cycle without a valid
            contralateral event.
    """
    for i in range(0, len(cs.values)):
        if contralateral and not cs.contralateralValid[i]:
            _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, label,
                 "NA", desc, MISSING_CONTRALATERAL)
            continue
        value = compute(cs.values[i], int(cs.stancePhase[i]), int(cs.doubleStance1[i]))
        _put(series, BenedettiProcedure.NAME, cs, i, pointLabel, context, axis, label, value, desc)


def _excursion(col: int):
    return lambda values, stance, loading: np.max(values[:, col]) - np.min(values[:, col])


# --- PROCEDURE ----

class BenedettiProcedure(DiscretePointProcedure):
    """
    Implements the discrete point extraction method as recommended by Benedetti et al. (1998).

    The computations are those of ``Processing.DiscretePoints.BenedettiProcedure``; only the
    data access changes, except for these differences:

    - ``HR4`` / ``THR4`` (pelvis, max rotation in the transverse plane) are read on the
      axis ``Z`` (column 2) instead of ``Y`` (column 1);
    - the ankle moment frame rows ``TAM1``-``TAM3`` are added (the old code built them but
      never appended them);
    - the ankle eversion frame row is labelled ``TA9`` (old label ``TK9``);
    - ``A5``: the rule compares ``values[beginFrame + ind]`` (full-cycle index) with the
      toe-off value, and the comment is reset when a valley satisfies the rule;
    - the frame rows have a ``"frame of ..."`` description (the old code gave them the
      description of the value row);
    - a missing label is skipped;
    - ``H2`` / ``K2`` / ``A2`` (flexion at loading response, read at ``doubleStance1``) are
      ``"NA"`` with the comment ``"missing contralateral event"`` on a cycle whose
      contralateral events are missing (see `CycleSet.contralateralValid`);
    - ``VariableLabel`` is the label without ``pointSuffix`` (as in the old code).

    Args:
        pointSuffix (Optional[str]): Suffix to be added to model outputs.

    References:
        Benedetti, M. G.; Catani, F.; Leardini, A.; Pignotti, E.; Giannini, S. (1998)
        Data management in gait analysis for clinical applications.
        Clinical Biomechanics (Bristol, Avon), vol. 13, n° 3, p. 204–215. DOI: 10.1016/s0268-0033(97)00041-7.
    """

    NAME = "Benedetti"

    def __init__(self, pointSuffix: Optional[str] = None):
        super(BenedettiProcedure, self).__init__()
        self.pointSuffix = str("_" + pointSuffix) if pointSuffix is not None else ""

    def detect(self, group) -> pd.DataFrame:
        """
        Extract discrete points based on the Benedetti methodology.

        Args:
            group: moveck condition group.

        Returns:
            pd.DataFrame: A pandas DataFrame with the extracted discrete points.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(group)
        dataframes = []
        for side, context in [("L", "Left"), ("R", "Right")]:
            for name, family, getter in [("PelvisAngles", ANGLES, self.__getPelvis_kinematics),
                                         ("HipAngles", ANGLES, self.__getHip_kinematics),
                                         ("KneeAngles", ANGLES, self.__getKnee_kinematics),
                                         ("AnkleAngles", ANGLES, self.__getAnkle_kinematics),
                                         ("HipMoment", MOMENTS, self.__getHip_kinetics),
                                         ("KneeMoment", MOMENTS, self.__getKnee_kinetics),
                                         ("AnkleMoment", MOMENTS, self.__getAnkle_kinetics)]:
                pointLabel = side + name
                cs = buildCycleSet(group, family, pointLabel + self.pointSuffix, context)
                if cs is None:
                    continue
                dataframes.append(getter(cs, pointLabel, context))
        return _concat(dataframes)

    def __getPelvis_kinematics(self, cs, pointLabel, context):
        series = []
        # min rotation sagital plane
        _extremum(series, cs, pointLabel, context, "X", ["HR1", "THR1"],
                  ["min rotation sagital plane", "frame of min rotation sagital plane"], 0, "all", "min")
        # min rot coronal plane ( erreur dans la table 1 de benedetti)
        _extremum(series, cs, pointLabel, context, "Y", ["HR2", "THR2"],
                  ["min rot coronal plane", "frame of min rot coronal plane"], 1, "all", "min")
        # max rot coronal plane
        _extremum(series, cs, pointLabel, context, "Y", ["HR3", "THR3"],
                  ["max rot coronal plane", "frame of max rot coronal plane"], 1, "all", "max")
        # max rot transverse plane (old code: axis "Y", column 1)
        _extremum(series, cs, pointLabel, context, "Z", ["HR4", "THR4"],
                  ["max rot transverse plane", "frame of max rot transverse plane"], 2, "all", "max")
        return pd.DataFrame(series)

    def __getHipKnee_kinematics(self, cs, pointLabel, context, p):
        # the old hip and knee methods are the same computation (p = "H" or "K")
        series = []
        # flexion at heel strike
        _single(series, cs, pointLabel, context, "X", p + "1", "flexion at heel strike",
                lambda v, stance, loading: v[0, 0])
        # flexion at loading response
        _single(series, cs, pointLabel, context, "X", p + "2", "flexion at loading response",
                lambda v, stance, loading: v[loading, 0], contralateral=True)
        # extension max in stance
        _extremum(series, cs, pointLabel, context, "X", [p + "3", "T" + p + "3"],
                  ["extension max in stance", "frame of extension max in stance"], 0, "stance", "min")
        # flexion at toe-off
        _single(series, cs, pointLabel, context, "X", p + "4", "flexion at toe-off",
                lambda v, stance, loading: v[stance, 0])
        # max flexion in swing
        _extremum(series, cs, pointLabel, context, "X", [p + "5", "T" + p + "5"],
                  ["max flexion in swing", "frame of max flexion in swing"], 0, "swing", "max")
        # total sagital plane excursion
        _single(series, cs, pointLabel, context, "X", p + "6", "total sagital plane excursion", _excursion(0))
        # total coronal plane excursion
        _single(series, cs, pointLabel, context, "Y", p + "7", "total coronal plane excursion", _excursion(1))
        # max adduction in stance
        _extremum(series, cs, pointLabel, context, "Y", [p + "8", "T" + p + "8"],
                  ["max adduction in stance", "frame of max adduction in stance"], 1, "stance", "min")
        # max abduction in swing
        _extremum(series, cs, pointLabel, context, "Y", [p + "9", "T" + p + "9"],
                  ["max abduction in swing", "frame of max abduction in swing"], 1, "swing", "max")
        # total transverse plane excursion
        _single(series, cs, pointLabel, context, "Z", p + "10", "total transverse plane excursion", _excursion(2))
        # max rot int in stance
        _extremum(series, cs, pointLabel, context, "Z", [p + "11", "T" + p + "11"],
                  ["max rot int in stance", "frame of max rot int in stance"], 2, "stance", "max")
        # max rot ext in swing
        _extremum(series, cs, pointLabel, context, "Z", [p + "12", "T" + p + "12"],
                  ["max rot ext in swing", "frame of max rot ext in swing"], 2, "swing", "min")
        return pd.DataFrame(series)

    def __getHip_kinematics(self, cs, pointLabel, context):
        return self.__getHipKnee_kinematics(cs, pointLabel, context, "H")

    def __getKnee_kinematics(self, cs, pointLabel, context):
        return self.__getHipKnee_kinematics(cs, pointLabel, context, "K")

    def __getAnkle_kinematics(self, cs, pointLabel, context):
        from pyCGM2.Signal.detect_peaks import detect_peaks  # imports matplotlib.pyplot: keep it lazy

        series = []
        # flexion at heel strike
        _single(series, cs, pointLabel, context, "X", "A1", "flexion at heel strike",
                lambda v, stance, loading: v[0, 0])
        # flexion at loading response
        _single(series, cs, pointLabel, context, "X", "A2", "flexion at loading response",
                lambda v, stance, loading: v[loading, 0], contralateral=True)
        # dorsi flex max in stance
        _extremum(series, cs, pointLabel, context, "X", ["A3", "TA3"],
                  ["dorsi flex max in stance", "frame of dorsi flex max in stance"], 0, "stance", "max")
        # flexion at toe-off
        _single(series, cs, pointLabel, context, "X", "A4", "flexion at toe-off",
                lambda v, stance, loading: v[stance, 0])

        # 5- max plant flexion in swing ( error in benedetti table) !!!
        #  rule :
        #    - find the first peak inferior to value at TO from pre-swing(ie TO reduced by 10 frames)
        # note :
        #    - too dependant to detection of the TO frame. Maximal plantar flexion can occurs before Toe off !
        #    - use detect_peak
        label = ["A5", "TA5"]
        axis = "X"
        desc = ["max plant flexion in swing", "frame of max plant flexion in swing"]
        for i in range(0, len(cs.values)):
            threshold = 10
            frameTO = int(cs.stancePhase[i])
            beginFrame = frameTO - threshold
            toeOffValue = cs.values[i][frameTO, 0]

            values = cs.values[i][:, 0]
            valuesFromPreswing = cs.values[i][beginFrame:101, 0]
            indexes = detect_peaks(valuesFromPreswing, valley=True).tolist()

            # rule application
            frame = "NA"
            value = "NA"
            comment = ""
            if indexes != []:
                for ind in indexes:
                    if values[beginFrame + ind] < toeOffValue:
                        frame = beginFrame + int(ind)
                        value = values[frame]
                        comment = " warning : value before TO" if frame < frameTO else ""
                        break
                    else:
                        frame = "NA"
                        value = "NA"
                        comment = "no peak found"

            _put(series, self.NAME, cs, i, pointLabel, context, axis, label[0], value, desc[0], comment)
            _put(series, self.NAME, cs, i, pointLabel, context, axis, label[1], frame, desc[1], comment)

        # 6 total sagital plane excursion (max/min without regard to phases)
        _single(series, cs, pointLabel, context, "X", "A6", "total sagital plane excursion", _excursion(0))
        # 7 total coronal plane excursion: max in stance (A8) minus min in swing (A9)
        _single(series, cs, pointLabel, context, "Y", "A7", "total coronal plane excursion",
                lambda v, stance, loading: np.max(v[0:stance, 1]) - np.min(v[stance:101, 1]))
        # 8 max inversion in stance
        _extremum(series, cs, pointLabel, context, "Y", ["A8", "TA8"],
                  ["max inversion in stance", "frame of max inversion in stance"], 1, "stance", "max")
        # 9 max eversion in swing
        _extremum(series, cs, pointLabel, context, "Y", ["A9", "TA9"],
                  ["max eversion in swing", "frame of max eversion in swing"], 1, "swing", "min")
        return pd.DataFrame(series)

    def __getHip_kinetics(self, cs, pointLabel, context):
        series = []

        # 1-max and 2-min extensor moments
        for i in range(0, len(cs.values)):
            values = cs.values[i]
            stance = int(cs.stancePhase[i])
            valueMin = np.min(values[0:stance, 0])
            frameMin = np.argmin(values[0:stance, 0])

            valueMax = np.max(values[0:frameMin + 1, 0])
            frameMax = np.argmax(values[0:frameMin + 1, 0])

            _put(series, self.NAME, cs, i, pointLabel, context, "X", "HM1", valueMax, "max flex moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "THM1",
                 frameMax, "frame of max flex moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "HM2", valueMin, "max ext moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "THM2",
                 frameMin, "frame of max ext moment")

        # 3 first and 4 second abductor moments !!
        # rule :
        #  - find  first max during the first mid stance
        #  - find the second max from the first max frame
        # note :
        #  - apparently Benedetti aductor curve is not conventional, compared wth plot from gait books
        for i in range(0, len(cs.values)):
            values = cs.values[i]
            stance = cs.stancePhase[i]
            valueMax1 = np.max(values[0:int(stance / 2.0), 1])
            frameMax1 = np.argmax(values[0:int(stance / 2.0), 1])

            valueMax2 = np.max(values[frameMax1:int(stance), 1])
            frameMax2 = frameMax1 + np.argmax(values[frameMax1:int(stance), 1])

            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "HM3",
                 valueMax1, "first max abductor moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "THM3",
                 frameMax1, "frame of the first max abductor moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "HM4",
                 valueMax2, "second max abductor moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "THM4",
                 frameMax2, "frame of the second max abductor moment")

        # 5 -min and 6-max rotation moment
        _stanceExtrema(series, cs, pointLabel, context, "Z", 2,
                       [("HM5", "min", "max ext rot moment"), ("HM6", "max", "max int rot moment")])

        return pd.DataFrame(series)

    def __getKnee_kinetics(self, cs, pointLabel, context):
        series = []

        # 1 fist flexor extensor, 2- max extensor, 3-second max flexor moment !!!
        # rule :
        #  - detect extensor max firstly and find first and second max flexor subsequently
        # note :
        #  - benededdi confuse flex and extensor moment apparently
        for i in range(0, len(cs.values)):
            values = cs.values[i]
            stance = int(cs.stancePhase[i])
            valueMax = np.max(values[0:stance, 0])
            frameMax = np.argmax(values[0:stance, 0])

            if frameMax != 0:
                valueFistMin = np.min(values[0:int(frameMax), 0])
                frameFistMin = np.argmin(values[0:int(frameMax), 0])
                commentFistMin = ""
            else:
                valueFistMin = "NA"
                frameFistMin = "NA"
                commentFistMin = "Warning first extensor dtected at frame 0"

            valueSecondMin = np.min(values[int(frameMax):stance, 0])
            frameSecondMin = int(frameMax) + np.argmin(values[int(frameMax):stance, 0])

            _put(series, self.NAME, cs, i, pointLabel, context, "X", "KM1", valueFistMin,
                 "first max flex moment", commentFistMin)
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "TKM1", frameFistMin,
                 "frame of first max flex moment", commentFistMin)
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "KM2", valueMax, "max extensor moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "TKM2",
                 frameMax, "frame of max ext moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "KM3",
                 valueSecondMin, "second max flex moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "TKM3", frameSecondMin,
                 "frame of second max flex moment")

        # 4 max adductor, 5- first max abd , 6- second max abd  moment
        # rule :
        #   - find first max abd on mid stance
        #   - find max add from 0 to first max abd
        #   - find second abd max from max abd to TO
        # note :
        #  - Benedetti illustred an opposite trace
        for i in range(0, len(cs.values)):
            values = cs.values[i]
            stance = cs.stancePhase[i]

            valueFirstMax = np.max(values[0:int(stance / 2.0), 1])
            frameFirstMax = np.argmax(values[0:int(stance / 2.0), 1])

            if frameFirstMax != 0:
                valueMin = np.min(values[0:int(frameFirstMax), 1])
                frameMin = np.argmin(values[0:int(frameFirstMax), 1])
                commentMin = ""
            else:
                valueMin, frameMin = "NA", "NA"
                commentMin = "warning first max detected at 0"

            valueSecondMax = np.max(values[int(frameFirstMax):int(stance), 1])
            frameSecondMax = int(frameFirstMax) + np.argmax(values[int(frameFirstMax):int(stance), 1])

            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "KM4",
                 valueMin, "max add moment", commentMin)
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "TKM4", frameMin,
                 "frame of max add moment", commentMin)
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "KM5",
                 valueFirstMax, "first max abd moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "TKM5", frameFirstMax,
                 "frame of first max abd moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "KM6",
                 valueSecondMax, "second max abd moment")
            _put(series, self.NAME, cs, i, pointLabel, context, "Y", "TKM6", frameSecondMax,
                 "frame of second max abd moment")

        # 7 max int, 8- max ext rotation moment
        _stanceExtrema(series, cs, pointLabel, context, "Z", 2,
                       [("KM7", "min", "max int rot moment"), ("KM8", "max", "max ext rot moment")])

        return pd.DataFrame(series)

    def __getAnkle_kinetics(self, cs, pointLabel, context):
        series = []

        # 1 max flex , 2 max ext moment
        # (the old code builds the frame rows TAM1..TAM3 but never appends them: they are here)
        _stanceExtrema(series, cs, pointLabel, context, "X", 0,
                       [("AM1", "min", " max flex moment"), ("AM2", "max", " max ext moment")])

        # 4 max eversor, 5 max inv moment (column 2 under the axis "Y", as in the old code;
        # the old code appends only TAM4 of the frame rows, they are all here)
        _stanceExtrema(series, cs, pointLabel, context, "Y", 2,
                       [("AM3", "max", " max ever moment"), ("AM4", "min", " max inv moment")])

        return pd.DataFrame(series)


# --- PROCEDURE ----

class GoldbergProcedure(DiscretePointProcedure):
    """
    Implements discrete point extraction as recommended by Goldberg et al. (2006).

    This procedure is particularly designed for knee kinetics and kinematics analysis.
    The computations are those of ``Processing.DiscretePoints.GoldbergProcedure``; only the
    data access changes. The knee angle cycles used with the knee moment cycles are the
    ones matching them (same trial, same ``Cycle{i}``). A missing label is skipped.

    Differences from the old procedure:

    - ``VariableLabel`` is the label without ``pointSuffix`` (e.g. ``"LKneeAngles"`` for the
      cycles of ``"LKneeAngles_sfx"``); the old Goldberg procedure kept the suffix, the old
      Benedetti and MaxMin did not: the three mek procedures share the unsuffixed label;
    - ``G6`` (average moment in double stance, from ``doubleStance2``) is ``"NA"`` with the
      comment ``"missing contralateral event"`` on a cycle whose contralateral events are
      missing (see `CycleSet.contralateralValid`).

    Args:
        pointSuffix (Optional[str]): Suffix to be added to model outputs.

    References:
        Goldberg, S. R., et al. (2006). Kinematic and kinetic factors that correlate with improved knee flexion
        following treatment for stiff-knee gait. Journal of Biomechanics, 39(4), 689-698.
    """

    NAME = "Goldberg"

    def __init__(self, pointSuffix: Optional[str] = None):
        super(GoldbergProcedure, self).__init__()
        self.pointSuffix = str("_" + pointSuffix) if pointSuffix is not None else ""

    def detect(self, group) -> pd.DataFrame:
        """
        Extract discrete points based on the Goldberg methodology for knee analysis.

        Args:
            group: moveck condition group.

        Returns:
            pd.DataFrame: A pandas DataFrame with the extracted discrete points.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(group)
        dataframes = []
        for side, context in [("L", "Left"), ("R", "Right")]:
            cs = buildCycleSet(group, ANGLES, side + "KneeAngles" + self.pointSuffix, context)
            if cs is not None:
                dataframes.append(self.__getKnee_kinematics(cs, side + "KneeAngles", context))

        for side, context in [("L", "Left"), ("R", "Right")]:
            momentCs = buildCycleSet(group, MOMENTS, side + "KneeMoment" + self.pointSuffix, context)
            angleCs = matchCycleSet(group, ANGLES, side + "KneeAngles" + self.pointSuffix, context, momentCs)
            if momentCs is None or angleCs is None:
                continue
            dataframes.append(self.__getKnee_kinetics(momentCs, angleCs, side + "KneeMoment", context))
        return _concat(dataframes)

    def __getKnee_kinematics(self, cs, pointLabel, context):
        from pyCGM2.Math import derivation

        series = []
        n = len(cs.values)

        # maximal knee flexion
        for i in range(0, n):
            value = np.max(cs.values[i][int(cs.stancePhase[i]):101, 0])
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G1", value, "max knee flexion in swing")

        # range of knee flexion in early swing
        for i in range(0, n):
            stance = int(cs.stancePhase[i])
            value = np.max(cs.values[i][stance:101, 0]) - cs.values[i][stance, 0]
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G2",
                 value, "range knee flexion in  early swing")

        # total range of knee motion
        for i in range(0, n):
            stance = int(cs.stancePhase[i])
            value = np.max(cs.values[i][stance:101, 0]) - np.min(cs.values[i][0:stance, 0])
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G3", value, "total range knee motion")

        # timing of peak knee flexion relative to TO
        for i in range(0, n):
            frame = np.argmax(cs.values[i][int(cs.stancePhase[i]):101, 0])
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G4",
                 frame, "timing of peak knee flexion")

        # velocity at TO
        for i in range(0, n):
            derivativeValues = derivation.firstOrderFiniteDifference(cs.values[i], 1.0)
            value = derivativeValues[int(cs.stancePhase[i]), 0]
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G5", value, "velocity at TO")

        return pd.DataFrame(series)

    def __getKnee_kinetics(self, cs, angleCs, pointLabel, context):
        # cs: knee moment cycles; angleCs: the matching knee angle cycles
        series = []
        n = len(cs.values)
        stanceFrame = cs.stancePhase
        doubleStanceFrame = stanceFrame - cs.doubleStance2

        # average moment in double stance
        for i in range(0, n):
            desc = "knee moment average in double stance"
            if not cs.contralateralValid[i]:
                _put(series, self.NAME, cs, i, pointLabel, context, "X", "G6", "NA", desc,
                     MISSING_CONTRALATERAL)
                continue
            value = np.mean(cs.values[i][int(doubleStanceFrame[i]):int(stanceFrame[i]) + 1, 0])
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G6", value, desc)

        # average moment in early swing
        for i in range(0, n):
            earlySwingFrame = int(stanceFrame[i]) + np.argmax(angleCs.values[i][int(stanceFrame[i]):101, 0])
            value = np.mean(cs.values[i][int(stanceFrame[i]):int(earlySwingFrame) + 1, 0])
            _put(series, self.NAME, cs, i, pointLabel, context, "X", "G7",
                 value, "knee moment average in early swing")

        return pd.DataFrame(series)


# --- FILTER ----

class DiscretePointsFilter(object):
    """
    Filter to extract discrete points from the cycles of a condition group.

    Args:
        discretePointProcedure (DiscretePointProcedure): Procedure to extract discrete points.
        group: moveck condition group (the one holding ``Normalize``).
        modelInfo (Optional[Dict]): Information about the biomechanical model.
        subjInfo (Optional[Dict]): Information about the subject.
        condExpInfo (Optional[Dict]): Information about the experimental conditions.
    """

    def __init__(self, discretePointProcedure: DiscretePointProcedure,
                 group,
                 modelInfo: Optional[Dict] = None,
                 subjInfo: Optional[Dict] = None,
                 condExpInfo: Optional[Dict] = None):

        self.m_procedure = discretePointProcedure
        self.m_group = group
        self.dataframe = None

        self.m_modelInfo = modelInfo
        self.m_subjInfo = subjInfo
        self.m_condExpInfo = condExpInfo

    def setModelInfo(self, modelInfo: Dict):
        """
        Set model information.

        Args:
            modelInfo (Dict): Model information.
        """
        self.m_modelInfo = modelInfo

    def setSubjInfo(self, subjInfo: Dict):
        """
        Set subject information.

        Args:
            subjInfo (Dict): Subject information.
        """
        self.m_subjInfo = subjInfo

    def setCondExpInf(self, condExpInfo: Dict):
        """
        Set experimental condition information.

        Args:
            condExpInfo (Dict): Experimental condition information.
        """
        self.m_condExpInfo = condExpInfo

    def getOutput(self) -> pd.DataFrame:
        """
        Get the output DataFrame with all discrete values according to the procedure.

        Returns:
            pd.DataFrame: DataFrame containing the discrete values extracted.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(self.m_group)
        self.dataframe = self.m_procedure.detect(self.m_group)

        # add infos
        for infos in [self.m_modelInfo, self.m_subjInfo, self.m_condExpInfo]:
            if infos is not None:
                for key, value in infos.items():
                    exporter.isColumnNameExist(self.dataframe, key)
                    self.dataframe[key] = value

        return self.dataframe
