# -*- coding: utf-8 -*-
"""High-level functions computing the discrete points (Benedetti, MaxMin, Goldberg) of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The store is only read.
"""
from typing import Dict, List, Optional

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.mek import mekInit
from pyCGM2.Mek.mek import mekDiscretePoints
from pyCGM2.Lib.mek.representative import conditionGroups

PROCEDURES = {
    mekDiscretePoints.BenedettiProcedure.NAME: mekDiscretePoints.BenedettiProcedure,
    mekDiscretePoints.MaxMinProcedure.NAME: mekDiscretePoints.MaxMinProcedure,
    mekDiscretePoints.GoldbergProcedure.NAME: mekDiscretePoints.GoldbergProcedure,
}


def discretePoints(h5pathFile: str, procedures: Optional[List[str]] = None, ipp: Optional[str] = None,
                   session: Optional[str] = None, analysisId: Optional[int] = None,
                   conditions: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """Compute the discrete points of every condition of a data store.

    Args:
        h5pathFile (str): Path of the ``{ipp}-storage.h5`` file.
        procedures (List[str], optional): Procedure names (keys of ``PROCEDURES``). Defaults to all.
        ipp (str, optional): Patient identifier, added as an ``Ipp`` column.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only this analysis.
        conditions (List[str], optional): Keep only these conditions.

    Returns:
        Dict[str, pd.DataFrame]: One DataFrame per procedure that found at least one condition,
        with the ``mekDiscretePoints.COLUMNS`` plus ``Ipp`` (if given), ``Session``,
        ``Analysis`` and ``Condition`` columns.

    Raises:
        ValueError: If ``session`` is not in the store, or a procedure name is unknown.
    """
    procedures = list(PROCEDURES.keys()) if not procedures else list(procedures)
    unknown = [name for name in procedures if name not in PROCEDURES]
    if unknown:
        raise ValueError(f"[pyCGM2] - unknown procedure(s) {unknown}. Available: {list(PROCEDURES.keys())}")

    root = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False).getStorage().root()

    if session is not None and session not in root.list_group_children_name():
        available = ", ".join(sorted(root.list_group_children_name()))
        raise ValueError(f"[pyCGM2] - {session} not found in {h5pathFile}. Available: {available}")

    frames = {name: [] for name in procedures}
    subjInfo = {"Ipp": ipp} if ipp is not None else None
    for sessionName, analysisName, conditionName, group in conditionGroups(root, session, analysisId, conditions):
        LOGGER.logger.info(f"discrete points: {sessionName} - {analysisName} - {conditionName}")
        condExpInfo = {"Session": sessionName, "Analysis": analysisName, "Condition": conditionName}
        for name in procedures:
            dpf = mekDiscretePoints.DiscretePointsFilter(PROCEDURES[name](), group,
                                                         subjInfo=subjInfo, condExpInfo=condExpInfo)
            frames[name].append(dpf.getOutput())

    out = {}
    for name, dfs in frames.items():
        if dfs == []:
            LOGGER.logger.warning(f"no condition found for the procedure {name}")
            continue
        out[name] = pd.concat(dfs, ignore_index=True)
    return out
