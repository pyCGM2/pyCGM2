# -*- coding: utf-8 -*-
"""High-level functions detecting the representative cycles of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The store is only read.
"""
from typing import Iterator, List, Optional, Tuple

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.mek import mekInit
from pyCGM2.Mek.mek import mekRepresentative

COLUMNS: List[str] = ["Session", "Analysis", "Condition", "EventContext", "Trial", "Cycle"]


def conditionGroups(root, session: Optional[str] = None, analysisId: Optional[int] = None,
                    conditions: Optional[List[str]] = None) -> Iterator[Tuple[str, str, str, object]]:
    """Yield ``(session, analysis, condition, group)`` for every condition group of a store.

    A condition group is a child of an ``Analysis`` group holding a ``Normalize`` group
    (``Poses`` is therefore skipped).

    Args:
        root: moveck root group.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only ``Analysis {analysisId}``.
        conditions (List[str], optional): Keep only these conditions.
    """
    for sessionName in sorted(root.list_group_children_name()):
        if session is not None and sessionName != session:
            continue
        sessionGroup = root.retrieve_group(sessionName)
        for analysisName in sorted(sessionGroup.list_group_children_name()):
            if analysisId is not None and analysisName != f"Analysis {analysisId}":
                continue
            analysisGroup = sessionGroup.retrieve_group(analysisName)
            for conditionName in sorted(analysisGroup.list_group_children_name()):
                if conditions and conditionName not in conditions:
                    continue
                conditionGroup = analysisGroup.retrieve_group(conditionName)
                if conditionGroup.exists_group("Normalize"):
                    yield sessionName, analysisName, conditionName, conditionGroup


def representativeCycles(h5pathFile: str, session: Optional[str] = None,
                         analysisId: Optional[int] = None,
                         conditions: Optional[List[str]] = None) -> pd.DataFrame:
    """Detect the representative cycle (Sangeux 2015) of every condition of a data store.

    The default outputs and axes of ``mekRepresentative.Sangeux2015Procedure.setDefaultData``
    are used.

    Args:
        h5pathFile (str): Path of the ``{ipp}-storage.h5`` file.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only this analysis.
        conditions (List[str], optional): Keep only these conditions.

    Returns:
        pd.DataFrame: One row per condition and event context, columns `COLUMNS`. The
        cycle is ``Normalize/Kinematics/Angles/{Trial}/{label}/Cycle{Cycle}`` of the condition.

    Raises:
        ValueError: If ``session`` is not in the store.
    """
    root = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False).getStorage().root()

    if session is not None and session not in root.list_group_children_name():
        available = ", ".join(sorted(root.list_group_children_name()))
        raise ValueError(f"[pyCGM2] - {session} not found in {h5pathFile}. Available: {available}")

    rows = []
    for sessionName, analysisName, conditionName, group in conditionGroups(root, session, analysisId, conditions):
        LOGGER.logger.info(f"representative cycle: {sessionName} - {analysisName} - {conditionName}")
        procedure = mekRepresentative.Sangeux2015Procedure()
        procedure.setDefaultData()
        out = mekRepresentative.RepresentativeCycleFilter(group, procedure).run()
        for context in ["Left", "Right"]:
            if context in out:
                trial, cycle = out[context]
                rows.append([sessionName, analysisName, conditionName, context, trial, cycle])

    return pd.DataFrame(rows, columns=COLUMNS)
