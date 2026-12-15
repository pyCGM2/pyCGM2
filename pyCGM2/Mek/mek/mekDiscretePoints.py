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

# procedure name the old MaxMin swing rows carry (BenedettiProcedure.NAME)
BENEDETTI_NAME = "Benedetti"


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
    """

    def __init__(self, label: str, context: str, gathered: List):
        self.label = label
        self.context = context
        self.trials = [trial for trial, _, _, _ in gathered]
        self.cycles = [int(cycle) for _, cycle, _, _ in gathered]
        self.values = [np.asarray(values) for _, _, values, _ in gathered]
        footOff = [int(attrs["footOff"]) for _, _, _, attrs in gathered]
        self.stancePhase = np.array(footOff, dtype=int)
        self.doubleStance1 = np.array([int(attrs["controlateral_footOff"])
                                       for _, _, _, attrs in gathered], dtype=int)
        self.doubleStance2 = np.array([fo - int(attrs["controlateral_footStrike"])
                                       for fo, (_, _, _, attrs) in zip(footOff, gathered)], dtype=int)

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
        """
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

    def __construcPandasSerie(self, pointLabel, context, axis, trial, cycleIndex,
                              discretePointProcedure, discretePointLabel, discretePointValue,
                              discretePointDescription, comment):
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

    def __getExtrema(self, cs: CycleSet, pointLabel: str, context: str) -> pd.DataFrame:
        # Copied from Processing/DiscretePoints/discretePointProcedures.py, loops and
        # labels included (the max stance / min swing / max swing loops are nested in
        # the min stance loop there, and are kept as is to reproduce its output).
        cycleValues = cs.values
        stanceValues = cs.stancePhase

        series = []

        #---min stance
        label = ["minST", "TminST"]
        axes = ["X", "Y", "Z"]

        for axInd in range(0, len(axes)):

            desc = ["min stance", "frame of min stance"]
            for i in range(0, len(cycleValues)):
                value = np.min(cycleValues[i][0:int(stanceValues[i]) + 1, axInd])
                frame = np.argmin(cycleValues[i][0:int(stanceValues[i]) + 1, axInd])

                series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                         cs.trials[i], cs.cycles[i],
                                                         MaxMinProcedure.NAME,
                                                         label[0], value, desc[0], ""))
                series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                         cs.trials[i], cs.cycles[i],
                                                         MaxMinProcedure.NAME,
                                                         label[1], frame, desc[1], ""))

                #---max stance
                label = ["maxST", "TmaxST"]
                desc = ["max stance", "frame of max stance"]
                for i in range(0, len(cycleValues)):
                    value = np.max(cycleValues[i][0:int(stanceValues[i]) + 1, axInd])
                    frame = np.argmax(cycleValues[i][0:int(stanceValues[i]) + 1, axInd])

                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             MaxMinProcedure.NAME,
                                                             label[0], value, desc[0], ""))
                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             MaxMinProcedure.NAME,
                                                             label[1], frame, desc[1], ""))

                #---min swing
                label = ["minSW", "TminSW"]
                desc = ["min swing", "frame of min swing"]
                for i in range(0, len(cycleValues)):
                    value = np.min(cycleValues[i][int(stanceValues[i]):101, axInd])
                    frame = int(stanceValues[i]) + np.argmin(cycleValues[i][int(stanceValues[i]):101, axInd])

                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             BENEDETTI_NAME,
                                                             label[0], value, desc[0], ""))
                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             BENEDETTI_NAME,
                                                             label[1], frame, desc[1], ""))

                #---max swing
                label = ["maxSW", "TmaxSW"]
                desc = ["max swing", "frame of max swing"]
                for i in range(0, len(cycleValues)):
                    value = np.max(cycleValues[i][int(stanceValues[i]):101, axInd])
                    frame = int(stanceValues[i]) + np.argmax(cycleValues[i][int(stanceValues[i]):101, axInd])

                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             BENEDETTI_NAME,
                                                             label[0], value, desc[0], ""))
                    series.append(self.__construcPandasSerie(pointLabel, context, axes[axInd],
                                                             cs.trials[i], cs.cycles[i],
                                                             BENEDETTI_NAME,
                                                             label[1], frame, desc[1], ""))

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
