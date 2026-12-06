# -*- coding: utf-8 -*-
"""Check, before a QTM session is processed, that its files fit in the Windows path limit.

Windows limits a path to 260 characters (MAX_PATH), unless long paths are enabled. QTM session
folders are deep (``<project>\\Data\\<subject>\\<date>\\<session>``) and the files written by
pyCGM2 and OpenSim have long names: beyond the limit, a step fails in the middle of the run
(``FileNotFoundError [WinError 3]``, or OpenSim silently not writing its results).

:func:`check_session_paths` predicts the longest paths of the run from the trial names:

* **errors**: files read or written without any workaround (c3d, OpenSim setups, IK results, logs,
  report figures); the run would fail,
* **warnings**: OpenSim MuscleAnalysis results, written through a short temporary folder, but which
  most programs (Explorer, Excel, Python without ``\\\\?\\``) cannot open beyond the limit.
"""
import os
import re
from pathlib import Path
from typing import Iterable, List, Tuple

MAX_PATH = 259  # 260 characters, the terminating NUL included
_MODEL = "CGM2X"  # model tag of the OpenSim file names (CGM22, CGM23...): always 5 characters
_LONGEST_QUANTITY = "PassiveFiberForceAlongTendon"  # longest MuscleAnalysis output

# files written by the session, relative to the session folder ({gait}/{static}: trial name without extension)
SESSION_FILES = [
    "pyCGM2-QTM-CGM2-Processing-console.log",
    "pyCGM2-QTM-CGM2-Modelling-opensim.log",
    "gaitReport.docx",
]
STATIC_FILES = ["{static}.c3d", "{static}-pyCGM2.model"]
GAIT_FILES = ["{gait}.c3d"]
TYPE_FILES = ["pyCGM2-report-figures\\{type} - 00.png"]
OPENSIM_SESSION_FILES = [
    f"{_MODEL}-Pose[standstill]-analysesTool-setup.xml",
    "musculoskeletal_modelling\\pose_standstill\\standstill.mot",
]
OPENSIM_STATIC_FILES = ["{static}-%s-ScaleToolSetup.xml" % _MODEL, "{static}-%s-ScaledModel.osim" % _MODEL]
OPENSIM_GAIT_FILES = [
    "musculoskeletal_modelling\\{gait}_ik_model_marker_locations.sto",
    "{gait}-%s-analysesTool-setup.xml" % _MODEL,
]
# written through a short temporary folder (opensimAnalysesInterfaceProcedure): warnings only
MUSCLE_ANALYSIS_FILES = [
    f"musculoskeletal_modelling\\pose_standstill\\{_MODEL}-Pose[standstill]_MuscleAnalysis_{_LONGEST_QUANTITY}.sto",
    "musculoskeletal_modelling\\{gait}-%s-analyses_MuscleAnalysis_%s.sto" % (_MODEL, _LONGEST_QUANTITY),
]


def long_path(path) -> str:
    r"""``path`` as a string, with the ``\\?\`` prefix if it exceeds the limit (Python file functions)."""
    path = str(Path(path).resolve())
    return "\\\\?\\" + path if len(path) > MAX_PATH and not path.startswith("\\\\") else path


def uses_opensim(model_name: str) -> bool:
    """True for the CGM versions run with OpenSim (CGM2.2 and later)."""
    match = re.search(r"CGM\s*(\d)\.(\d)", model_name or "")
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= (2, 2)


def _expand(patterns, **names) -> List[str]:
    key, values = next(iter(names.items())) if names else (None, [None])
    if key is None:
        return list(patterns)
    return [p.format(**{key: v}) for p in patterns for v in values]


def _stem(filename: str) -> str:
    return os.path.splitext(filename)[0]


def check_session_paths(session_folder, static_files: Iterable[str], gait_files: Iterable[str],
                        types: Iterable[str], model_name: str) -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
    """Predict the paths of the run exceeding the Windows limit.

    Args:
        session_folder: Session folder.
        static_files: c3d file names of the static trials.
        gait_files: c3d file names of the gait trials.
        types: Measurement types of the session (report sections).
        model_name: CGM version of the session (e.g. ``"CGM2.3"``).

    Returns:
        (errors, warnings): lists of (path length, path relative to the session folder), longest first.
    """
    statics = [_stem(f) for f in static_files]
    gaits = [_stem(f) for f in gait_files]
    opensim = uses_opensim(model_name)

    required = (SESSION_FILES + _expand(STATIC_FILES, static=statics) + _expand(GAIT_FILES, gait=gaits)
                + _expand(TYPE_FILES, type=list(types)))
    optional = []
    if opensim:
        required += (OPENSIM_SESSION_FILES + _expand(OPENSIM_STATIC_FILES, static=statics)
                     + _expand(OPENSIM_GAIT_FILES, gait=gaits))
        optional = [MUSCLE_ANALYSIS_FILES[0]] + _expand(MUSCLE_ANALYSIS_FILES[1:], gait=gaits)

    folder = str(Path(session_folder).resolve())

    def _too_long(names):
        lengths = {name: len(os.path.join(folder, name)) for name in names}
        return sorted(((n, name) for name, n in lengths.items() if n > MAX_PATH), reverse=True)

    return _too_long(required), _too_long(optional)


def log_session_paths(logger, session_folder, static_files, gait_files, types, model_name) -> bool:
    """Log the result of :func:`check_session_paths`.

    Returns:
        bool: True if the run can go on, False if a required file would exceed the limit.
    """
    errors, warnings = check_session_paths(session_folder, static_files, gait_files, types, model_name)
    folder_length = len(str(Path(session_folder).resolve()))
    advice = (f"session folder: {folder_length} characters - move the QTM project to a shorter folder "
              f"(e.g. C:\\QTM\\<project>) or shorten the trial names")
    if errors:
        length, name = errors[0]
        logger.error(f"path too long for Windows ({length} characters, limit {MAX_PATH}): {name} "
                     f"({len(errors)} file(s) affected) - nothing processed. {advice}")
        for length, name in errors[1:]:
            logger.debug(f"path too long ({length}): {name}")
        return False
    if warnings:
        length, name = warnings[0]
        logger.warning(f"OpenSim MuscleAnalysis files beyond the Windows path limit "
                       f"(up to {length} characters, e.g. {name}): written, but most programs cannot open them. "
                       f"{advice}")
    return True
