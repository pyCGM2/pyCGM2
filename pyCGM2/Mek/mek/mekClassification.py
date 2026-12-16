"""
This module classifies the sagittal gait pattern of the condition groups of a moveck data
store (``{ipp}-storage.h5``) with the plantarflexor-knee extension couple index (PFKE).

It is the Mek port of ``pyCGM2.Processing.Classification``: the filter
`ClassificationFilter` calls a procedure on a condition group (e.g.
``Session 1/Analysis 1/Condition1``) instead of an ``Analysis`` instance. The cycles are read
under ``Normalize/Kinematics/Angles``, all trials of the condition together; the normative
curves come from a ``pyCGM2.Report.normativeDatasets.NormativeData`` instance.

Nothing is written to the data store.

matplotlib is imported here, at module level: import this module before moveck.

Reference:
    Sangeux, M.; Rodda, J.; Graham, H. K. (2015). Sagittal gait patterns in cerebral palsy:
    the plantarflexor-knee extension couple index. Gait & Posture, 41(2), 586-591.
    DOI: 10.1016/j.gaitpost.2014.12.019.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt  # before moveck
from matplotlib import gridspec
from matplotlib.patches import Rectangle

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.lib import mekLib
from pyCGM2.Mek.mek.mekDiscretePoints import checkConditionGroup

ANGLES = "Kinematics/Angles"
MIDSTANCE = {"PFKE": (20, 45), "Perry": (10, 30), "Baker": (10, 50)}
DATATYPES = ("cycle", "mean", "median", "representative")
SIDES = ("Both", "Left", "Right")
_PREFIX = {"Left": "L", "Right": "R"}


def classifyPFKE(ankle: float, knee: float) -> Tuple[str, float]:
    """Return the sagittal class and the distance to the class boundaries of a PFKE pair.

    A score is *lesser* below -1, *greater* above 1 and *within* otherwise (bounds included).

    Args:
        ankle (float): ankle PFKE score.
        knee (float): knee PFKE score.

    Returns:
        Tuple[str, float]: the class (``WNL``, ``True equinus``, ``Jump``, ``Crouch``,
        ``Undetermined 1``, ``Impossible?``, ``Apparent equinus``, ``Knee recurvatum``) and ``d``.
    """
    if ankle < -1:
        sagClass = "Jump" if knee > 1 else "True equinus"
    elif ankle > 1:
        if knee > 1:
            sagClass = "Crouch"
        elif knee >= -1:
            sagClass = "Undetermined 1"
        else:
            sagClass = "Impossible?"
    elif knee > 1:
        sagClass = "Apparent equinus"
    elif knee < -1:
        sagClass = "Knee recurvatum"
    else:
        sagClass = "WNL"

    pfke = np.array([ankle, ankle, knee, knee], dtype=float)
    boundaries = np.array([1, -1, 1, -1], dtype=float)
    if sagClass == "True equinus":
        d = float(np.min(np.abs(pfke[0:3] - boundaries[0:3])))
    else:
        d = float(np.min(np.abs(pfke - boundaries)))
    return sagClass, d


def pfkeScore(values: np.ndarray, normMean: np.ndarray, normSd: np.ndarray, lower: int, upper: int) -> float:
    """Mean z-score of axis 0 of a cycle over the mid-stance window.

    Args:
        values (np.ndarray): cycle (101, n).
        normMean (np.ndarray): normative mean (101 or 51, >=1).
        normSd (np.ndarray): normative standard deviation, same shape as ``normMean``.
        lower (int): first frame of the window (in % of the cycle).
        upper (int): end of the window (excluded).

    Returns:
        float: ``nanmean`` of the z-scores (NaN if the window holds only NaN).
    """
    if np.asarray(normMean).shape[0] == 51:
        lowerNorm, upperNorm, step = int(lower / 2), int((upper + 1) / 2), 2
    else:
        lowerNorm, upperNorm, step = lower, upper, 1
    values = np.asarray(values, dtype=float)
    z = (values[lower:upper:step, 0] - np.asarray(normMean, dtype=float)[lowerNorm:upperNorm, 0]) \
        / np.asarray(normSd, dtype=float)[lowerNorm:upperNorm, 0]
    if not np.isfinite(z).any():
        return float("nan")
    return float(np.nanmean(z))


class ClassificationProcedure(object):
    """Base class of the classification procedures."""

    def __init__(self):
        pass

    def run(self, group) -> Dict[str, dict]:
        """Return the classification of each side of a condition group."""
        raise NotImplementedError


class PFKEprocedure(ClassificationProcedure):
    """PlantarFlexor-KneeExtensor (PFKE) classification (Sangeux et al., 2015).

    For each side, the knee and ankle flexion (axis 0 of ``{L,R}KneeAngles`` and
    ``{L,R}AnkleAngles``, + ``pointSuffix``) are compared to the normative mean and SD over the
    mid-stance window; the mean z-scores (``KneePFKE``, ``AnklePFKE``) give the class.

    Data types:

    - ``cycle`` (default): score of each cycle present for both labels (same trial and
      ``Cycle{i}``), then the median of the cycle scores;
    - ``mean`` / ``median``: score of the ``nanmean`` / ``nanmedian`` curve of the cycles;
    - ``representative``: score of the representative cycle of the side
      (``mekRepresentative.Sangeux2015Procedure.setDefaultData``, labels + ``pointSuffix``).

    A side with no data (no cycle, no representative cycle, or no finite score) is absent
    from the output, with a warning.

    Deliberate differences from ``pyCGM2.Processing.Classification.classificationProcedures``:

    1. A score of exactly -1 or 1 counts as *within* (the old code left the class undefined
       and raised ``UnboundLocalError``).
    2. An unknown ``midStanceDefinition`` raises ``ValueError`` (old: ``AttributeError`` later).
    3. NaN samples are skipped in the window mean (``nanmean``); in ``cycle`` mode a cycle with
       a non-finite score is left out of the median, with a warning.
    4. New ``representative`` data type; ``NumberOfCycles`` (and ``Trial``, ``Cycle`` in
       representative mode) added to the output.

    Args:
        normativeData: ``NormativeData`` instance (``data["KneeAngles"]``, ``data["AnkleAngles"]``
            with ``mean`` and ``sd``).
        midStanceDefinition (str): ``PFKE`` (20,45), ``Perry`` (10,30) or ``Baker`` (10,50).
        dataType (str): ``cycle``, ``mean``, ``median`` or ``representative``.
        side (str): ``Both``, ``Left`` or ``Right``.
        pointSuffix (Optional[str]): suffix of the model outputs (labels become ``label_suffix``).

    Attributes:
        m_sagPattern (dict): output of the last `run`.
        m_group: group of the last `run`.

    Raises:
        ValueError: If ``midStanceDefinition``, ``dataType`` or ``side`` is unknown.
    """

    def __init__(self, normativeData, midStanceDefinition: str = "PFKE", dataType: str = "cycle",
                 side: str = "Both", pointSuffix: Optional[str] = None):
        super(PFKEprocedure, self).__init__()
        if midStanceDefinition not in MIDSTANCE:
            raise ValueError("[pyCGM2] - midStanceDefinition [%s] unknown: %s expected"
                             % (midStanceDefinition, ", ".join(MIDSTANCE)))
        if dataType not in DATATYPES:
            raise ValueError("[pyCGM2] - dataType [%s] unknown: %s expected" % (dataType, ", ".join(DATATYPES)))
        if side not in SIDES:
            raise ValueError("[pyCGM2] - side [%s] unknown: %s expected" % (side, ", ".join(SIDES)))

        self.m_normativeData = normativeData
        self.m_frameLower, self.m_frameUpper = MIDSTANCE[midStanceDefinition]
        self.m_dataType = dataType
        self.m_side = side
        self.m_pointSuffix = ("_" + pointSuffix) if pointSuffix else ""
        self.m_sagPattern = {}
        self.m_group = None

    def _sides(self) -> List[str]:
        return ["Left", "Right"] if self.m_side == "Both" else [self.m_side]

    def _labels(self, side: str) -> Tuple[str, str]:
        p = _PREFIX[side]
        return p + "KneeAngles" + self.m_pointSuffix, p + "AnkleAngles" + self.m_pointSuffix

    def _score(self, values: np.ndarray, joint: str) -> float:
        norm = self.m_normativeData.data[joint]
        return pfkeScore(values, norm["mean"], norm["sd"], self.m_frameLower, self.m_frameUpper)

    def _representativeKeys(self, group) -> Dict[str, Tuple[str, int]]:
        from pyCGM2.Mek.mek import mekRepresentative  # lazy: only the representative mode needs it
        proc = mekRepresentative.Sangeux2015Procedure()
        proc.setDefaultData()
        if self.m_pointSuffix:
            for context in proc.m_data:
                proc.m_data[context] = [[label + self.m_pointSuffix, axes] for label, axes in proc.m_data[context]]
        return mekRepresentative.RepresentativeCycleFilter(group, proc).run()

    def _scores(self, group, side: str, keys: Dict[str, Tuple[str, int]]) -> Optional[dict]:
        kneeLabel, ankleLabel = self._labels(side)
        knees = {(t, int(i)): np.asarray(v, dtype=float) for t, i, v, _ in mekLib.gatherCyclesByTrial(group, ANGLES, kneeLabel)}
        ankles = {(t, int(i)): np.asarray(v, dtype=float) for t, i, v, _ in mekLib.gatherCyclesByTrial(group, ANGLES, ankleLabel)}
        if not knees or not ankles:
            LOGGER.logger.warning("[pyCGM2] - PFKE %s: no cycle for [%s] or [%s], side skipped"
                                  % (side, kneeLabel, ankleLabel))
            return None

        out = {}
        if self.m_dataType == "cycle":
            pairs = []
            for key in sorted(set(knees) & set(ankles)):
                k, a = self._score(knees[key], "KneeAngles"), self._score(ankles[key], "AnkleAngles")
                if np.isfinite(k) and np.isfinite(a):
                    pairs.append((k, a))
                else:
                    LOGGER.logger.warning("[pyCGM2] - PFKE %s: non-finite score for cycle %s, cycle skipped"
                                          % (side, str(key)))
            if not pairs:
                LOGGER.logger.warning("[pyCGM2] - PFKE %s: no cycle with finite scores, side skipped" % side)
                return None
            knee = float(np.median([p[0] for p in pairs]))
            ankle = float(np.median([p[1] for p in pairs]))
            out["NumberOfCycles"] = len(pairs)
        elif self.m_dataType in ("mean", "median"):
            reduce = np.nanmean if self.m_dataType == "mean" else np.nanmedian
            knee = self._score(reduce(np.stack(list(knees.values())), axis=0), "KneeAngles")
            ankle = self._score(reduce(np.stack(list(ankles.values())), axis=0), "AnkleAngles")
            out["NumberOfCycles"] = len(knees)
        else:
            key = keys.get(side)
            if key is None or key not in knees or key not in ankles:
                LOGGER.logger.warning("[pyCGM2] - PFKE %s: no representative cycle, side skipped" % side)
                return None
            knee = self._score(knees[key], "KneeAngles")
            ankle = self._score(ankles[key], "AnkleAngles")
            out["NumberOfCycles"] = 1
            out["Trial"], out["Cycle"] = key[0], int(key[1])

        if not (np.isfinite(knee) and np.isfinite(ankle)):
            LOGGER.logger.warning("[pyCGM2] - PFKE %s: non-finite score, side skipped" % side)
            return None
        sagClass, d = classifyPFKE(ankle, knee)
        out.update({"Class": sagClass, "d": d, "KneePFKE": knee, "AnklePFKE": ankle})
        return out

    def run(self, group) -> Dict[str, dict]:
        """Classify each side of a condition group.

        Args:
            group: moveck condition group.

        Returns:
            Dict[str, dict]: keyed ``Left`` / ``Right``, each with ``Class``, ``d``, ``KneePFKE``,
            ``AnklePFKE``, ``NumberOfCycles`` (and ``Trial``, ``Cycle`` in representative mode).
        """
        keys = self._representativeKeys(group) if self.m_dataType == "representative" else {}
        result = {}
        for side in self._sides():
            scores = self._scores(group, side, keys)
            if scores is not None:
                result[side] = scores
        self.m_sagPattern = result
        self.m_group = group
        return result


class ClassificationFilter(object):
    """Filter running a classification procedure on a condition group.

    Args:
        procedure (ClassificationProcedure): procedure (e.g. `PFKEprocedure`).
        group: moveck condition group (e.g. ``Session 1/Analysis 1/Condition1``).
    """

    def __init__(self, procedure: ClassificationProcedure, group):
        self.m_procedure = procedure
        self.m_group = group

    def run(self) -> Dict[str, dict]:
        """Return the classification of each side.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(self.m_group)
        return self.m_procedure.run(self.m_group)
