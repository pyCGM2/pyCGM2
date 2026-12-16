# -*- coding: utf-8 -*-
"""High-level function running the PFKE classification (Sangeux 2015) on a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The store is only read.
"""
from typing import Dict, List, Optional, Tuple

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

# mekClassification imports matplotlib, which must be loaded before moveck (mekInit)
from pyCGM2.Mek.mek import mekClassification
from pyCGM2.Mek.mek import mekInit
from pyCGM2.Lib.mek.representative import conditionGroups
from pyCGM2.Report.normativeDatasets import NormativeData

COLUMNS = ["Side", "Class", "d", "KneePFKE", "AnklePFKE", "NumberOfCycles"]

ConditionKey = Tuple[str, str, str]


def pfke(h5pathFile: str, normativeData: str = "CGM23-msm", modality: str = "Spont",
         midStanceDefinition: str = "PFKE", dataType: str = "cycle", pointSuffix: Optional[str] = None,
         ipp: Optional[str] = None, session: Optional[str] = None, analysisId: Optional[int] = None,
         conditions: Optional[List[str]] = None, figures: bool = True) -> Tuple[pd.DataFrame, Dict[ConditionKey, object]]:
    """Run the PFKE classification on every condition of a data store.

    Args:
        h5pathFile (str): Path of the ``{ipp}-storage.h5`` file.
        normativeData (str): Normative dataset name (e.g. ``"CGM23-msm"``, ``"Schwartz2008"``).
        modality (str): Modality of the normative dataset (e.g. ``"Spont"``, ``"Free"``).
        midStanceDefinition (str): ``PFKE``, ``Perry`` or ``Baker``.
        dataType (str): ``cycle``, ``mean``, ``median`` or ``representative``.
        pointSuffix (str, optional): Suffix of the model outputs.
        ipp (str, optional): Patient identifier, added as an ``Ipp`` column.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only this analysis.
        conditions (List[str], optional): Keep only these conditions.
        figures (bool): If True, build the PFKE figure of each condition.

    Returns:
        Tuple[pd.DataFrame, Dict[Tuple[str, str, str], matplotlib.figure.Figure]]: the table (one row
        per condition and classified side: ``COLUMNS`` (+ ``Trial``, ``Cycle`` in representative mode),
        ``Ipp`` (if given), ``Session``, ``Analysis``, ``Condition``) and the figures keyed
        ``(session, analysis, condition)``. Without any matching condition, the table is empty but
        keeps its columns (a warning is logged).

    Raises:
        ValueError: If ``session`` is not in the store, or an argument of the procedure is unknown.
    """
    # built first: checks the arguments before opening the store
    procedure = mekClassification.PFKEprocedure(NormativeData(normativeData, modality),
                                                midStanceDefinition=midStanceDefinition,
                                                dataType=dataType, pointSuffix=pointSuffix)

    columns = COLUMNS + (["Trial", "Cycle"] if dataType == "representative" else []) \
        + (["Ipp"] if ipp is not None else []) + ["Session", "Analysis", "Condition"]

    root = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False).getStorage().root()
    if session is not None and session not in root.list_group_children_name():
        available = ", ".join(sorted(root.list_group_children_name()))
        raise ValueError(f"[pyCGM2] - {session} not found in {h5pathFile}. Available: {available}")

    rows, figs = [], {}
    for sessionName, analysisName, conditionName, group in conditionGroups(root, session, analysisId, conditions):
        LOGGER.logger.info(f"PFKE: {sessionName} - {analysisName} - {conditionName}")
        result = mekClassification.ClassificationFilter(procedure, group).run()
        for side in ("Left", "Right"):
            if side not in result:
                continue
            row = {"Side": side, **result[side]}
            if ipp is not None:
                row["Ipp"] = ipp
            row.update({"Session": sessionName, "Analysis": analysisName, "Condition": conditionName})
            rows.append(row)
        if figures:
            figs[(sessionName, analysisName, conditionName)] = procedure.plot(
                group, title=f"{sessionName} - {analysisName} - {conditionName}")

    if not rows:
        LOGGER.logger.warning("no condition classified for the PFKE")
    return pd.DataFrame(rows, columns=columns), figs
