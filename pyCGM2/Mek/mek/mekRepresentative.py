"""
This module detects the most representative gait cycle among the normalised cycles of
a moveck data store (``{ipp}-storage.h5``).

It is the Mek port of ``pyCGM2.Processing.Representative``: the filter
`RepresentativeCycleFilter` calls a procedure on a condition group (e.g.
``Session 1/Analysis 1/Condition1``) instead of an ``Analysis`` instance. Cycles are
read under ``Normalize/Kinematics/Angles``, all trials of the condition together, and
the representative cycle of each event context is returned as ``(trial, cycleIndex)``,
i.e. the dataset ``Normalize/Kinematics/Angles/{trial}/{label}/Cycle{cycleIndex}``.

Nothing is written to the data store.

Reference:
    Sangeux, M. (2015). A simple method to choose the most representative stride and
    detect outliers. Gait & Posture, 41(2), 726-730. DOI: 10.1016/j.gaitpost.2015.02.008.
"""
from typing import Dict, List, Tuple

import numpy as np

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.lib import mekLib
from pyCGM2.Mek.mek.mekDiscretePoints import checkConditionGroup

ANGLES = "Kinematics/Angles"

CycleKey = Tuple[str, int]


class RepresentativeProcedure(object):
    """Abstract class of the representative-cycle procedures."""

    def __init__(self):
        pass

    def _run(self, group) -> Dict[str, CycleKey]:
        """Return the representative ``(trial, cycleIndex)`` of each event context.

        Args:
            group: moveck condition group.
        """
        raise NotImplementedError


class Sangeux2015Procedure(RepresentativeProcedure):
    """Representative cycle according to Sangeux (2015).

    For each selected label and axis, the frame-by-frame median deviation (FMD) of each
    cycle from the median cycle is computed; the cycle with the smallest mean FMD is
    the most representative.

    Only the cycles present for every selected label of a context are candidates
    (matched by trial name and ``Cycle{i}`` index). A label absent from the condition
    is ignored; a context with no label available is absent from the output.
    The median of a label is computed over all its cycles (``nanmedian``), candidates or not.
    NaN deviations are skipped in the mean, as in the old module; a cycle with no finite
    deviation is not a candidate. Cycles equally representative (up to rounding) are
    resolved by keeping the first one in ``(trial, cycleIndex)`` order.

    Raises:
        ValueError: If a cycle is not (101, n) or a selected axis is out of range.
    """

    def __init__(self):
        super(Sangeux2015Procedure, self).__init__()
        self.m_data = {"Left": [], "Right": []}

    def setDefaultData(self):
        """Set the outputs and axes of Sangeux (2015)."""
        self.setData('Left', "LPelvisAngles", [0, 1, 2])
        self.setData('Left', "LHipAngles", [0, 1, 2])
        self.setData('Left', "LKneeAngles", [0, 1])
        self.setData('Left', "LAnkleAngles", [0])
        self.setData('Left', "LFootProgressAngles", [2])

        self.setData('Right', "RPelvisAngles", [0, 1, 2])
        self.setData('Right', "RHipAngles", [0, 1, 2])
        self.setData('Right', "RKneeAngles", [0, 1])
        self.setData('Right', "RAnkleAngles", [0])
        self.setData('Right', "RFootProgressAngles", [2])

    def setData(self, EventContext: str, Label: str, indexes: List[int]):
        """Add a label to the procedure.

        Args:
            EventContext (str): Event context (``"Left"`` or ``"Right"``).
            Label (str): Label under ``Normalize/Kinematics/Angles`` (e.g. ``"LHipAngles"``).
            indexes (List[int]): Axis indexes to consider.
        """
        self.m_data[EventContext].append([Label, indexes])

    def _calculateFmd(self, medianeValues: np.ndarray, values: np.ndarray) -> float:
        """Frame-by-frame median deviation of a 101-frame cycle (trapezoidal rule)."""
        return np.divide(np.sum(np.abs(values[1:100] - medianeValues[1:100])) +
                         0.5 * (np.abs(values[0] - medianeValues[0]) +
                                np.abs(values[100] - medianeValues[100])), 100)

    def _runContext(self, group, eventContext: str):
        cyclesByLabel = []
        for label, axes in self.m_data[eventContext]:
            gathered = mekLib.gatherCyclesByTrial(group, ANGLES, label)
            if not gathered:
                LOGGER.logger.warning("[pyCGM2] - %s (%s): no cycle found, label ignored"
                                      % (label, eventContext))
                continue
            cycles = {}
            for trial, index, values, _ in gathered:
                values = np.asarray(values, dtype=float)
                if values.ndim != 2 or values.shape[0] != 101:
                    raise ValueError("[pyCGM2] - %s (%s): cycle %i of [%s] has shape %s, (101, n) expected"
                                     % (label, eventContext, index, trial, values.shape))
                if any(axis >= values.shape[1] for axis in axes):
                    raise ValueError("[pyCGM2] - %s (%s): axes %s out of range for cycle %i of [%s] (%i columns)"
                                     % (label, eventContext, axes, index, trial, values.shape[1]))
                cycles[(trial, int(index))] = values
            # Sangeux: median over all the strides of the label, candidates or not
            mediane = np.nanmedian(np.stack(list(cycles.values()), axis=0), axis=0)
            cyclesByLabel.append((label, axes, cycles, mediane))

        if not cyclesByLabel:
            return None

        allKeys = set().union(*(cycles.keys() for _, _, cycles, _ in cyclesByLabel))
        keys = sorted(set.intersection(*(set(cycles) for _, _, cycles, _ in cyclesByLabel)))
        dropped = sorted(allKeys - set(keys))
        if dropped:
            LOGGER.logger.warning("[pyCGM2] - %s: cycles not available for every label, "
                                  "not candidates: %s" % (eventContext, dropped))
        if not keys:
            return None

        fmds = []  # one row per (label, axis), one column per candidate cycle
        for label, axes, cycles, mediane in cyclesByLabel:
            for axis in axes:
                fmds.append([self._calculateFmd(mediane[:, axis], cycles[key][:, axis]) for key in keys])
        fmds = np.array(fmds, dtype=float).reshape(-1, len(keys))

        # like the old module (pandas mean): NaN FMDs are skipped; a cycle with no finite FMD is not a candidate
        finite = np.isfinite(fmds)
        valid = finite.any(axis=0)
        if not valid.all():
            LOGGER.logger.warning("[pyCGM2] - %s: no finite deviation (NaN values) for cycles %s, not candidates"
                                  % (eventContext, [k for k, v in zip(keys, valid) if not v]))
        if not valid.any():
            return None
        meanFmd = np.full(len(keys), np.inf)
        meanFmd[valid] = np.nansum(fmds[:, valid], axis=0) / finite[:, valid].sum(axis=0)
        # ties (up to rounding, e.g. 2 cycles whose median is their mean): first cycle in (trial, cycle) order
        best = np.flatnonzero(np.isclose(meanFmd, meanFmd.min(), rtol=1e-9, atol=1e-12))
        if len(best) > 1:
            LOGGER.logger.warning("[pyCGM2] - %s: cycles %s are equally representative, %s kept"
                                  % (eventContext, [keys[i] for i in best], keys[best[0]]))
        return keys[int(best[0])]

    def _run(self, group) -> Dict[str, CycleKey]:
        out = {}
        for eventContext in self.m_data:
            key = self._runContext(group, eventContext)
            if key is not None:
                out[eventContext] = key
        return out


class RepresentativeCycleFilter(object):
    """Filter detecting the representative cycle of a condition group.

    Args:
        group: moveck condition group (e.g. ``Session 1/Analysis 1/Condition1``).
        representativeProcedure (RepresentativeProcedure): Procedure to apply.
    """

    def __init__(self, group, representativeProcedure: RepresentativeProcedure):
        self.m_procedure = representativeProcedure
        self.m_group = group

    def run(self) -> Dict[str, CycleKey]:
        """Return the representative cycle of each event context.

        Returns:
            Dict[str, Tuple[str, int]]: e.g. ``{"Left": ("trial.c3d", 2), "Right": ("trial.c3d", 0)}``.

        Raises:
            ValueError: If the group is not a condition group.
        """
        checkConditionGroup(self.m_group)
        return self.m_procedure._run(self.m_group)
