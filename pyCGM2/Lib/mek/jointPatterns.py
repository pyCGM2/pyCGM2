# -*- coding: utf-8 -*-
"""High-level function running the joint patterns (Excel rules) on a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The store is only read.
"""
import os
from typing import List, Optional, Tuple

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.mek import mekInit
from pyCGM2.Mek.mek import mekJointPatterns
from pyCGM2.Lib.mek.representative import conditionGroups


def jointPatterns(h5pathFile: str, reference: str = "Nieuwenhuys2017", language: str = "-fr",
                  curve: str = "mean", filterTrue: bool = False, ipp: Optional[str] = None,
                  session: Optional[str] = None, analysisId: Optional[int] = None,
                  conditions: Optional[List[str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run the joint patterns on every condition of a data store.

    Args:
        h5pathFile (str): Path of the ``{ipp}-storage.h5`` file.
        reference (str): Rules file name (without extension) in the ``jointPatterns`` settings folder.
        language (str): Rules file language suffix (e.g. ``"-fr"``, or ``""``).
        curve (str): ``"mean"`` or ``"representative"``.
        filterTrue (bool): If True, keep only the patterns that are not ``FALSE``.
        ipp (str, optional): Patient identifier, added as an ``Ipp`` column.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only this analysis.
        conditions (List[str], optional): Keep only these conditions.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: ``(values, patterns)``, each concatenated over the conditions
        with ``Ipp`` (if given), ``Session``, ``Analysis`` and ``Condition`` columns.

    Raises:
        FileNotFoundError: If the rules file does not exist.
        ValueError: If ``session`` is not in the store, or ``curve`` is unknown.
    """
    xlsFile = os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "jointPatterns", reference + language + ".xlsx")
    if not os.path.isfile(xlsFile):
        raise FileNotFoundError(f"[pyCGM2] - joint pattern rules file not found: {xlsFile}")

    root = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False).getStorage().root()

    if session is not None and session not in root.list_group_children_name():
        available = ", ".join(sorted(root.list_group_children_name()))
        raise ValueError(f"[pyCGM2] - {session} not found in {h5pathFile}. Available: {available}")

    valuesFrames, patternsFrames = [], []
    for sessionName, analysisName, conditionName, group in conditionGroups(root, session, analysisId, conditions):
        LOGGER.logger.info(f"joint patterns: {sessionName} - {analysisName} - {conditionName}")
        procedure = mekJointPatterns.XlsJointPatternProcedure(xlsFile, curve=curve)
        jpf = mekJointPatterns.JointPatternFilter(procedure, group)
        for frames, df in ((valuesFrames, jpf.getValues()), (patternsFrames, jpf.getPatterns(filter=filterTrue))):
            df = df.copy()
            if ipp is not None:
                df["Ipp"] = ipp
            df["Session"] = sessionName
            df["Analysis"] = analysisName
            df["Condition"] = conditionName
            frames.append(df)

    if not valuesFrames:
        LOGGER.logger.warning("no condition found for the joint patterns")
        return pd.DataFrame(), pd.DataFrame()
    return pd.concat(valuesFrames, ignore_index=True), pd.concat(patternsFrames, ignore_index=True)
