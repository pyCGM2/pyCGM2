# coding: utf-8
"""*flow* command exporting the joint patterns (Excel rules, e.g. Nieuwenhuys 2017) of a *mek* data store.

The data store is the ``{ipp}-storage.h5`` file written by the *flow* Populate command
(see ``H5_STORAGE_STRUCTURE.md``). The rules are evaluated on every condition group
(``Session n/Analysis k/ConditionX``), on the mean curve of the cycles (default) or on the
representative cycle (Sangeux 2015). The output holds two tables:

- ``Values``: the rules of the ``data`` sheet with their ``Value`` and ``ValueStatus``;
- ``Patterns``: the patterns with their ``Success`` and ``MissingCriteria``.

They are written to an Excel workbook (two sheets) or to two csv files.

Two ways to select the data store:

- ``-s/--storage``: path of the h5 file. All the sessions of the file are processed, or only
  the one given with ``-sn/--session``.
- ``-u/--userSettings`` (with ``-dp/--data_path``): as the Populate command, the h5 file is
  ``{ipp}-storage.h5`` in the parent folder of the session folder, and only the session of
  the settings (or the one given with ``-sn/--session``) is processed.

Examples::

    python flowMekJointPatterns.py -s "C:/data/019110886-storage.h5"
    python flowMekJointPatterns.py -s "C:/data/019110886-storage.h5" -sn 2 --curve representative
    python flowMekJointPatterns.py -s "C:/data/019110886-storage.h5" -c Condition1 --filter -o out.csv
    python flowMekJointPatterns.py -u CGM23_v2 -dp "C:/data/019110886/Session 1/" -l en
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
    from pyCGM2.Lib.mek import jointPatterns
    from pyCGM2.Mek.mek import mekJointPatterns
except ImportError as e:
    LOGGER.logger.error(f"Error importing Mek modules: {e}. Mek functionalities will not be available.")
    raise e

LANGUAGES = {"fr": "-fr", "en": ""}


def getParser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description='Export the joint patterns of a mek data store (storage.h5)')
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
    parser.add_argument('--curve', choices=sorted(mekJointPatterns.CURVES), default="mean",
                        help='curve the rules are evaluated on: mean of the cycles (default) '
                             'or representative cycle (Sangeux 2015)')
    parser.add_argument('-r', '--reference', type=str, default="Nieuwenhuys2017",
                        help='rules file name, without extension, in the jointPatterns settings folder '
                             '(default: Nieuwenhuys2017)')
    parser.add_argument('-l', '--language', choices=list(LANGUAGES.keys()), default="fr",
                        help='language of the rules file (default: fr)')
    parser.add_argument('--filter', action='store_true',
                        help='keep only the detected patterns (TRUE, partial-primary, partial-secondary)')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='output file, .xlsx (sheets Values and Patterns) or .csv (two files, '
                             'suffixed -Values and -Patterns). Default: {h5 name}-jointPatterns.xlsx next to the h5 file')
    return parser


def main(args=None):
    """Run the application: compute and export the joint patterns of a data store.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments
            are parsed from the command line.

    Returns:
        List[str]: The written files.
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
        defaultOutput = str(Path(h5pathFile).with_name(f"{Path(h5pathFile).stem}{suffix}-jointPatterns.xlsx"))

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
        defaultOutput = data_path + f"{ipp}-{session}-jointPatterns.xlsx"

    else:
        raise ValueError("[pyCGM2] - give either --storage or --userSettings")

    if not os.path.isfile(h5pathFile):
        raise FileNotFoundError(f"[pyCGM2] - storage file not found: {h5pathFile}")

    values, patterns = jointPatterns.jointPatterns(h5pathFile, reference=args.reference,
                                                   language=LANGUAGES[args.language], curve=args.curve,
                                                   filterTrue=args.filter, ipp=ipp, session=session,
                                                   analysisId=analysisId, conditions=conditions)
    if values.empty:
        LOGGER.logger.warning("no joint pattern computed, nothing written")
        return []

    written = writeOutput({"Values": values, "Patterns": patterns},
                          args.output if args.output is not None else defaultOutput)
    for filename in written:
        LOGGER.logger.info(f"joint patterns written: {filename}")
    return written


if __name__ == "__main__":
    main(args=None)
