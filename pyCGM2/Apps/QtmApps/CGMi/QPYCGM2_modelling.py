# -*- coding: utf-8 -*-
"""QTM application running the CGM calibration and fitting of a session.

Run by the QTM Processing (project automation, ``Templates/pyCGM2-modelling.bat``) in the
session folder, after *Generate Session* (session.xml and c3d export):

1. calibration on the static trial of the session (and functional knee calibration for CGM2.6),
   the model being saved as ``<static>-pyCGM2.model``,
2. fitting of every gait trial, with the filters, force plate assignment, frame range and
   IK accuracy of its Measurement section,
3. the c3d files are overwritten with the model outputs.

The CGM itself is run by :class:`~pyCGM2.Apps.QtmApps.CGMi.cgmRunner.QtmCgmSession`.
"""

import argparse
import os
import traceback
import warnings
from pathlib import Path

import pyCGM2
from pyCGM2.Apps.QtmApps.CGMi.cgmRunner import QtmCgmSession
from pyCGM2.QTM import qtmTools
from pyCGM2.Tools import btkTools

LOGGER = pyCGM2.LOGGER

warnings.simplefilter(action='ignore', category=FutureWarning)

LOG_FILENAME = "pyCGM2-QTM-CGM2-Modelling.log"


def main(args=None) -> int:
    """Run the application: CGM modelling of the QTM session.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments are
            parsed from the command line.

    Returns:
        int: 0 if every trial was modelled without anomaly, 1 otherwise.
    """
    if args is None:
        args = get_parser().parse_args()

    sessionFolder = Path(getattr(args, "session_path", None) or os.getcwd()).resolve()
    sessionFilename = getattr(args, "sessionFile", None) or "session.xml"

    LOGGER.set_file_handler(str(sessionFolder / LOG_FILENAME))
    LOGGER.setLevel("debug" if getattr(args, "debug", False) else "info")
    LOGGER.logger.info("------------QTM - pyCGM2 Modelling---------------")
    LOGGER.logger.info(f"session folder: {sessionFolder}")

    session = QtmCgmSession(sessionFolder, sessionFilename)
    LOGGER.logger.info(f"----> {session.model_name} <------")
    if not session.spec.knee_calibration and (qtmTools.findKneeCalibration(session.xml, "Left") is not None
                                              or qtmTools.findKneeCalibration(session.xml, "Right") is not None):
        LOGGER.logger.warning(f"{session.model_name} does not use the functional knee calibration trials")

    # --------------------------MODEL CALIBRATION -----------------------
    staticFilename = qtmTools.getFilename(qtmTools.findStatic(session.xml))
    model, acqStatic, detectAnomaly = session.calibrate(staticFilename)
    btkTools.cleanAcq(acqStatic)
    btkTools.smartWriter(acqStatic, session.DATA_PATH + staticFilename)
    LOGGER.logger.info(f"----- CALIBRATION - static file [{staticFilename}] -----> DONE")

    # --------------------------MODEL FITTING ----------------------------------
    for measurement in qtmTools.findDynamic(session.xml):
        filename = qtmTools.getFilename(measurement)
        try:
            acqGait, anomaly = session.fit(model, filename)
        except Exception:  # one failing trial must not stop the session
            LOGGER.logger.error(f"----Processing of [{filename}] failed\n{traceback.format_exc()}")
            detectAnomaly = True
            continue
        detectAnomaly = detectAnomaly or bool(anomaly)
        btkTools.cleanAcq(acqGait)
        btkTools.smartWriter(acqGait, session.DATA_PATH + filename)
        LOGGER.logger.info(f"----Processing of [{filename}] -----> DONE")

    LOGGER.logger.info("-------------------------------------------------------")
    if detectAnomaly:
        LOGGER.logger.error(
            "Anomalies has been detected - Find Error messages, then check warning message in the log file")
    else:
        LOGGER.logger.info("workflow return with no detected anomalies")
    return 1 if detectAnomaly else 0


def add_arguments(parser: argparse.ArgumentParser):
    """Options of the modelling, shared with the ``pyCGM2 QTM CGM Modelling`` command."""
    parser.add_argument("--sessionFile", default="session.xml", help="session file exported by QTM")
    parser.add_argument("--session-path", dest="session_path", default=None,
                        help="session folder (default: current folder, as run by QTM)")


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QTM CGM modelling: calibration and fitting of the session")
    add_arguments(parser)
    parser.add_argument("--debug", action="store_true", help="set logger as debug mode")
    return parser


if __name__ == '__main__':
    raise SystemExit(main())
