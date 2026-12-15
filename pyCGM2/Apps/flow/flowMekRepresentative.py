# coding: utf-8
"""*flow* command detecting the representative cycle (Sangeux 2015) of each condition of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). For every condition group (``Session n/Analysis k/ConditionX``)
and every side, the trial and the ``Cycle{i}`` index of the representative cycle are printed and
written to an Excel workbook or a csv file. The data store is only read.

Two ways to select the data store:

- ``-s/--storage``: path of the h5 file. All the sessions of the file are processed, or only
  the one given with ``-sn/--session``.
- ``-u/--userSettings`` (with ``-dp/--data_path``): as the Populate command, the h5 file is
  ``{ipp}-storage.h5`` in the parent folder of the session folder, and only the session of
  the settings (or the one given with ``-sn/--session``) is processed.

Examples::

    python flowMekRepresentative.py -s "C:/data/019110886-storage.h5"
    python flowMekRepresentative.py -s "C:/data/019110886-storage.h5" -sn 2 -c Condition1 -o out.csv
    python flowMekRepresentative.py -u CGM23_v2 -dp "C:/data/019110886/Session 1/"
"""
import os
import argparse
import warnings
from pathlib import Path
from typing import List

warnings.simplefilter(action='ignore', category=FutureWarning)

import pandas as pd

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Utils import files

try:
    from pyCGM2.Lib.mek import representative
except ImportError as e:
    LOGGER.logger.error(f"Error importing Mek modules: {e}. Mek functionalities will not be available.")
    raise e

from pyCGM2.Apps.flow.flowMekDiscretePoints import _dataPathFromNexusOrUi, _sessionName


def writeOutput(dataframe: pd.DataFrame, outputPathFile: str) -> str:
    """Write the representative cycles to an Excel workbook or a csv file (``;`` separated).

    Args:
        dataframe (pd.DataFrame): Output of ``representative.representativeCycles``.
        outputPathFile (str): ``.xlsx`` or ``.csv`` file.

    Returns:
        str: The written file.
    """
    outputPath = Path(outputPathFile)
    suffix = outputPath.suffix.lower()
    if suffix not in (".xlsx", ".csv"):
        raise ValueError(f"[pyCGM2] - unsupported output format ({outputPath.suffix}), use .xlsx or .csv")
    outputPath.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".csv":
        dataframe.to_csv(outputPath, index=False, sep=";")
    else:
        dataframe.to_excel(outputPath, sheet_name="Representative", index=False)
    return str(outputPath)


def getParser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description='Detect the representative cycle (Sangeux 2015) of each condition of a mek data store (storage.h5)')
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
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output file, .xlsx or .csv. '
                             'Default: {h5 name}-representative.xlsx next to the h5 file')
    return parser


def main(args=None) -> List[str]:
    """Run the application: detect, print and export the representative cycles of a data store.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments
            are parsed from the command line.

    Returns:
        List[str]: The written files (empty if no condition was found).
    """
    if args is None:
        args = getParser().parse_args()

    conditions = args.conditions if args.conditions else None

    if args.storage is not None:
        h5pathFile = os.path.abspath(args.storage)
        session = _sessionName(args.session)
        analysisId = args.analysisID
        suffix = f"-{session}" if session is not None else ""
        defaultOutput = str(Path(h5pathFile).with_name(f"{Path(h5pathFile).stem}{suffix}-representative.xlsx"))

    elif args.userSettings is not None:
        data_path = args.data_path if args.data_path is not None else _dataPathFromNexusOrUi()
        if not data_path.endswith(("\\", "/")):
            data_path = data_path + "\\"
        userSettingsFile = args.userSettings if args.userSettings.endswith(".settings") else args.userSettings + ".settings"
        userSettings = files.openFile(data_path, userSettingsFile)

        ipp = str(userSettings["SubjectInfo"]["Ipp"])
        session = _sessionName(args.session) or f"Session {userSettings['VisitInfo']['SessionNumber']}"
        analysisId = args.analysisID if args.analysisID is not None else 1
        h5pathFile = files.get_parent_directory(data_path) + f"{ipp}-storage.h5"
        defaultOutput = data_path + f"{ipp}-{session}-representative.xlsx"

    else:
        raise ValueError("[pyCGM2] - give either --storage or --userSettings")

    if not os.path.isfile(h5pathFile):
        raise FileNotFoundError(f"[pyCGM2] - storage file not found: {h5pathFile}")

    df = representative.representativeCycles(h5pathFile, session=session,
                                             analysisId=analysisId, conditions=conditions)
    if df.empty:
        LOGGER.logger.warning("no representative cycle found, nothing written")
        return []

    print(df.to_string(index=False))
    written = writeOutput(df, args.output if args.output is not None else defaultOutput)
    LOGGER.logger.info(f"representative cycles written: {written}")
    return [written]


if __name__ == "__main__":
    main(args=None)
