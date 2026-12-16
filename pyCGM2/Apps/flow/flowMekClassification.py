# coding: utf-8
"""*flow* command exporting the PFKE classification (Sangeux 2015) of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). Every condition group (``Session n/Analysis k/ConditionX``)
is classified (plantarflexor-knee extension couple index, compared to a normative dataset).
The outputs are:

- a table (one row per condition and side: ``Class``, ``d``, ``KneePFKE``, ``AnklePFKE``,
  ``NumberOfCycles``), written to an Excel workbook (sheet ``PFKE``) or a csv file;
- the PFKE figure of each condition, a PNG next to the table
  (``{table name}-{Session}-{Analysis}-{Condition}.png``), unless ``--noFigure``.

Two ways to select the data store:

- ``-s/--storage``: path of the h5 file. All the sessions of the file are processed, or only
  the one given with ``-sn/--session``.
- ``-u/--userSettings`` (with ``-dp/--data_path``): as the Populate command, the h5 file is
  ``{ipp}-storage.h5`` in the parent folder of the session folder, and only the session of
  the settings (or the one given with ``-sn/--session``) is processed.

Examples::

    python flowMekClassification.py -s "C:/data/019110886-storage.h5"
    python flowMekClassification.py -s "C:/data/019110886-storage.h5" -sn 2 --dataType representative
    python flowMekClassification.py -s "C:/data/019110886-storage.h5" -nd Schwartz2008 -ndm Free --noFigure
    python flowMekClassification.py -u CGM23_v2 -dp "C:/data/019110886/Session 1/"
"""
import os
import argparse
import warnings
from pathlib import Path

warnings.simplefilter(action='ignore', category=FutureWarning)

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Utils import files
from pyCGM2.Apps.flow.flowMekDiscretePoints import writeOutput, _dataPathFromNexusOrUi, _sessionName

try:
    from pyCGM2.Lib.mek import classification
    from pyCGM2.Mek.mek import mekClassification
except ImportError as e:
    LOGGER.logger.error(f"Error importing Mek modules: {e}. Mek functionalities will not be available.")
    raise e

import matplotlib.pyplot as plt


def getParser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description='Export the PFKE classification of a mek data store (storage.h5)')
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
    parser.add_argument('-nd', '--normativeData', type=str, default="CGM23-msm",
                        help='normative dataset (default: CGM23-msm)')
    parser.add_argument('-ndm', '--modality', type=str, default="Spont",
                        help='modality of the normative dataset (default: Spont)')
    parser.add_argument('--midStance', choices=list(mekClassification.MIDSTANCE), default="PFKE",
                        help='mid-stance window: PFKE (20-45%%, default), Perry (10-30%%) or Baker (10-50%%)')
    parser.add_argument('--dataType', choices=list(mekClassification.DATATYPES), default="cycle",
                        help='scores from each cycle then median (cycle, default), from the mean or median '
                             'curve, or from the representative cycle (Sangeux 2015)')
    parser.add_argument('-ps', '--pointSuffix', type=str, default=None, help='suffix of the model outputs')
    parser.add_argument('--noFigure', action='store_true', help='do not write the PFKE figures')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output file, .xlsx (sheet PFKE) or .csv (suffixed -PFKE). '
                             'Default: {h5 name}-pfke.xlsx next to the h5 file')
    return parser


def main(args=None):
    """Run the application: classify the conditions of a data store and export the results.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments
            are parsed from the command line.

    Returns:
        List[str]: The written files (table, then figures).
    """
    if args is None:
        args = getParser().parse_args()

    conditions = args.conditions if args.conditions else None

    if args.storage is not None:
        h5pathFile = os.path.abspath(args.storage)
        ipp = Path(h5pathFile).stem.replace("-storage", "")
        session = _sessionName(args.session)
        analysisId = args.analysisID
        suffix = f"-{session}" if session is not None else ""
        defaultOutput = str(Path(h5pathFile).with_name(f"{Path(h5pathFile).stem}{suffix}-pfke.xlsx"))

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
        defaultOutput = data_path + f"{ipp}-{session}-pfke.xlsx"

    else:
        raise ValueError("[pyCGM2] - give either --storage or --userSettings")

    if not os.path.isfile(h5pathFile):
        raise FileNotFoundError(f"[pyCGM2] - storage file not found: {h5pathFile}")

    table, figs = classification.pfke(h5pathFile, normativeData=args.normativeData, modality=args.modality,
                                      midStanceDefinition=args.midStance, dataType=args.dataType,
                                      pointSuffix=args.pointSuffix, ipp=ipp, session=session,
                                      analysisId=analysisId, conditions=conditions,
                                      figures=not args.noFigure)
    if table.empty:
        for fig in figs.values():
            plt.close(fig)
        LOGGER.logger.warning("no PFKE classification computed, nothing written")
        return []

    output = Path(args.output if args.output is not None else defaultOutput)
    written = writeOutput({"PFKE": table}, str(output))
    for (sessionName, analysisName, conditionName), fig in figs.items():
        filename = output.with_name(f"{output.stem}-{sessionName}-{analysisName}-{conditionName}.png")
        fig.savefig(filename, dpi=150)
        plt.close(fig)
        written.append(str(filename))

    for filename in written:
        LOGGER.logger.info(f"PFKE written: {filename}")
    return written


if __name__ == "__main__":
    main(args=None)
