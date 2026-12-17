# -*- coding: utf-8 -*-
"""High-level function exporting the ``Normalize`` group of a *mek* data store to Excel.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The store is only read. The layout of the workbook
is described in :mod:`pyCGM2.Mek.mek.mekExport`.
"""
from typing import Dict, List, Optional

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

# pandas and matplotlib (package __init__) are loaded before moveck (mekInit)
from pyCGM2.Mek.mek import mekExport
from pyCGM2.Mek.mek import mekInit


def exportNormalize(h5pathFile: str, outputFile: str, session: Optional[str] = None,
                    analysisId: Optional[int] = None, conditions: Optional[List[str]] = None,
                    spatioTemporal: bool = True) -> Dict[str, pd.DataFrame]:
    """Export the ``Normalize`` group of a ``{ipp}-storage.h5`` file to an Excel workbook.

    One sheet per family of ``Normalize`` (e.g. ``Kinematics-Angles``), one row per cycle and
    axis, the dataset attributes as columns, plus a ``SpatioTemporalParameters`` sheet.

    Args:
        h5pathFile (str): Path of the data store.
        outputFile (str): Path of the ``.xlsx`` file.
        session (str, optional): Keep only this session (e.g. ``"Session 1"``).
        analysisId (int, optional): Keep only ``Analysis {analysisId}``.
        conditions (List[str], optional): Keep only these conditions.
        spatioTemporal (bool): Add the ``SpatioTemporalParameters`` sheet.

    Returns:
        Dict[str, pd.DataFrame]: The exported tables, keyed by sheet name. Empty (and no file
        written) if nothing matches.

    Raises:
        ValueError: If ``session`` is not in the store.
    """
    root = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False).getStorage().root()
    return mekExport.XlsMekExportFilter(root, spatioTemporal=spatioTemporal).export(
        outputFile, session=session, analysisId=analysisId, conditions=conditions)
