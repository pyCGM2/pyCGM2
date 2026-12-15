# coding: utf-8
"""*flow* command exporting the discrete points (Benedetti, MaxMin, Goldberg) of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The points are computed on every condition group
(``Session n/Analysis k/ConditionX``) and written to an Excel workbook (one sheet per
procedure) or to csv files (one file per procedure).

Two ways to select the data store:

- ``-s/--storage``: path of the h5 file. All the sessions of the file are processed, or only
  the one given with ``-sn/--session``.
- ``-u/--userSettings`` (with ``-dp/--data_path``): as the Populate command, the h5 file is
  ``{ipp}-storage.h5`` in the parent folder of the session folder, and only the session of
  the settings (or the one given with ``-sn/--session``) is processed.

Examples::

    python flowMekDiscretePoints.py -s "C:/data/019110886-storage.h5"
    python flowMekDiscretePoints.py -s "C:/data/019110886-storage.h5" -sn 2
    python flowMekDiscretePoints.py -s "C:/data/019110886-storage.h5" -p Benedetti -c Condition1 -o out.csv
    python flowMekDiscretePoints.py -u CGM23_v2 -dp "C:/data/019110886/Session 1/"
"""
import os
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional

warnings.simplefilter(action='ignore', category=FutureWarning)

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

# matplotlib.pyplot must be loaded before moveck: importing it after moveck crashes Python.
# detect_peaks (used by the Benedetti procedure) imports it.
from pyCGM2.Signal.detect_peaks import detect_peaks  # noqa: F401

from pyCGM2.Utils import files

try:
    from pyCGM2.Mek.mek import mekInit
    from pyCGM2.Mek.mek import mekDiscretePoints
except ImportError as e:
    LOGGER.logger.error(f"Error importing Mek modules: {e}. Mek functionalities will not be available.")
    raise e


PROCEDURES = {
    mekDiscretePoints.BenedettiProcedure.NAME: mekDiscretePoints.BenedettiProcedure,
    mekDiscretePoints.MaxMinProcedure.NAME: mekDiscretePoints.MaxMinProcedure,
    mekDiscretePoints.GoldbergProcedure.NAME: mekDiscretePoints.GoldbergProcedure,
}


def _conditionGroups(root, session: Optional[str] = None, analysisId: Optional[int] = None,
                     conditions: Optional[List[str]] = None):
    """Yield ``(session, analysis, condition, group)`` for every condition group of the store.

    A condition group is a child of an ``Analysis`` group that holds a ``Normalize`` group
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


def computeDiscretePoints(h5pathFile: str, procedures: List[str], ipp: Optional[str] = None,
                          session: Optional[str] = None, analysisId: Optional[int] = None,
                          conditions: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
    """Compute the discrete points of a data store.

    Args:
        h5pathFile (str): Path of the ``{ipp}-storage.h5`` file.
        procedures (List[str]): Procedure names (keys of ``PROCEDURES``).
        ipp (str, optional): Patient identifier, added as an ``Ipp`` column.
        session (str, optional): Keep only this session.
        analysisId (int, optional): Keep only this analysis.
        conditions (List[str], optional): Keep only these conditions.

    Returns:
        Dict[str, pd.DataFrame]: One DataFrame per procedure, with the ``Session``,
        ``Analysis`` and ``Condition`` columns (and ``Ipp`` if given).
    """
    storage = mekInit.Storage(storagePathFile=h5pathFile, updateFlag=False)
    root = storage.getStorage().root()

    if session is not None and session not in root.list_group_children_name():
        available = ", ".join(sorted(root.list_group_children_name()))
        raise ValueError(f"[pyCGM2] - {session} not found in {h5pathFile}. Available: {available}")

    frames = {name: [] for name in procedures}
    for sessionName, analysisName, conditionName, group in _conditionGroups(root, session, analysisId, conditions):
        LOGGER.logger.info(f"discrete points: {sessionName} - {analysisName} - {conditionName}")
        condExpInfo = {"Session": sessionName, "Analysis": analysisName, "Condition": conditionName}
        subjInfo = {"Ipp": ipp} if ipp is not None else None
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


def writeOutput(dataframes: Dict[str, pd.DataFrame], outputPathFile: str) -> List[str]:
    """Write the discrete points to an Excel workbook or to csv files.

    Args:
        dataframes (Dict[str, pd.DataFrame]): One DataFrame per procedure.
        outputPathFile (str): ``.xlsx`` file (one sheet per procedure) or ``.csv`` file
            (one file per procedure, suffixed with the procedure name).

    Returns:
        List[str]: The written files.
    """
    outputPath = Path(outputPathFile)
    outputPath.parent.mkdir(parents=True, exist_ok=True)

    if outputPath.suffix.lower() == ".csv":
        written = []
        for name, df in dataframes.items():
            filename = outputPath.with_name(f"{outputPath.stem}-{name}.csv")
            df.to_csv(filename, index=False, sep=";")
            written.append(str(filename))
        return written

    if outputPath.suffix.lower() != ".xlsx":
        raise ValueError(f"[pyCGM2] - unsupported output format ({outputPath.suffix}), use .xlsx or .csv")

    with pd.ExcelWriter(outputPath) as writer:
        for name, df in dataframes.items():
            df.to_excel(writer, sheet_name=name, index=False)
    return [str(outputPath)]


def _dataPathFromNexusOrUi() -> str:
    """Return the data path of the trial loaded in Nexus, or ask for a folder."""
    from pyCGM2.Tools import uiTools
    try:
        from pyCGM2.Nexus import nexus
        nexusCon = nexus.NexusConnection()
        if nexusCon.isConnected():
            data_path, _ = nexusCon.nexusTools.getTrialName(nexusCon.NEXUS)
            return data_path
    except Exception as e:
        LOGGER.logger.warning(f"No trial loaded in Nexus: {e}, fallback to ui selection")
    return uiTools.uiGetDir()


def _sessionName(session: Optional[str]) -> Optional[str]:
    """Return the session group name (``"Session 2"``) from ``"2"`` or ``"Session 2"``."""
    if session is None:
        return None
    session = str(session).strip()
    return f"Session {session}" if session.isdigit() else session


def getParser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description='Export the discrete points of a mek data store (storage.h5)')
    parser.add_argument('-s', '--storage', type=str, default=None,
                        help='path of the storage.h5 file (all its sessions are processed)')
    parser.add_argument('-u', '--userSettings', type=str, default=None,
                        help='userSettings file name, in the data folder (used when --storage is not given)')
    parser.add_argument('-dp', '--data_path', type=str, default=None,
                        help='session folder holding the userSettings file')
    parser.add_argument('-sn', '--session', type=str, default=None,
                        help='session to process, number or group name ("2" or "Session 2"). '
                             'Default: all sessions with --storage, the session of the settings with --userSettings')
    parser.add_argument('-a', '--analysisID', type=int, required=False,
                        help='analysis identification (default: all analyses with --storage, 1 with --userSettings)')
    parser.add_argument('-c', '--conditions', nargs='*', required=False, help='list of conditions')
    parser.add_argument('-p', '--procedures', nargs='*', choices=list(PROCEDURES.keys()),
                        default=list(PROCEDURES.keys()), help='procedures to run (default: all)')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output file, .xlsx (one sheet per procedure) or .csv (one file per procedure). '
                             'Default: {h5 name}-discretePoints.xlsx next to the h5 file')
    return parser


def main(args=None):
    """Run the application: compute and export the discrete points of a data store.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments
            are parsed from the command line.

    Returns:
        List[str]: The written files.
    """
    if args is None:
        args = getParser().parse_args()

    conditions = args.conditions if args.conditions else None
    procedures = args.procedures if args.procedures else list(PROCEDURES.keys())

    if args.storage is not None:
        h5pathFile = os.path.abspath(args.storage)
        ipp = Path(h5pathFile).stem.replace("-storage", "")
        session = _sessionName(getattr(args, "session", None))
        analysisId = args.analysisID
        suffix = f"-{session}" if session is not None else ""
        defaultOutput = str(Path(h5pathFile).with_name(f"{Path(h5pathFile).stem}{suffix}-discretePoints.xlsx"))

    elif args.userSettings is not None:
        data_path = args.data_path if args.data_path is not None else _dataPathFromNexusOrUi()
        if not data_path.endswith(("\\", "/")):
            data_path = data_path + "\\"
        userSettingsFile = args.userSettings if args.userSettings.endswith(".settings") else args.userSettings + ".settings"
        userSettings = files.openFile(data_path, userSettingsFile)

        ipp = str(userSettings["SubjectInfo"]["Ipp"])
        session = _sessionName(getattr(args, "session", None)) or f"Session {userSettings['VisitInfo']['SessionNumber']}"
        analysisId = args.analysisID if args.analysisID is not None else 1
        h5pathFile = files.get_parent_directory(data_path) + f"{ipp}-storage.h5"
        defaultOutput = data_path + f"{ipp}-{session}-discretePoints.xlsx"

    else:
        raise ValueError("[pyCGM2] - give either --storage or --userSettings")

    if not os.path.isfile(h5pathFile):
        raise FileNotFoundError(f"[pyCGM2] - storage file not found: {h5pathFile}")

    dataframes = computeDiscretePoints(h5pathFile, procedures, ipp=ipp, session=session,
                                       analysisId=analysisId, conditions=conditions)
    if dataframes == {}:
        LOGGER.logger.warning("no discrete points computed, nothing written")
        return []

    written = writeOutput(dataframes, args.output if args.output is not None else defaultOutput)
    for filename in written:
        LOGGER.logger.info(f"discrete points written: {filename}")
    return written


if __name__ == "__main__":
    main(args=None)
