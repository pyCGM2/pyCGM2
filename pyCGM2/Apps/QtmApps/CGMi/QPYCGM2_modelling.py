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
from pyCGM2.Model.Opensim.opensimLog import opensim_log
from pyCGM2.QTM import qtmTools
from pyCGM2.QTM.qtmMessages import add_qtm_message_handler
from pyCGM2.QTM.qtmPaths import log_session_paths
from pyCGM2.QTM.qtmPaths import long_path
from pyCGM2.Tools import btkTools

LOGGER = pyCGM2.LOGGER

warnings.simplefilter(action='ignore', category=FutureWarning)

LOG_FILENAME = "pyCGM2-QTM-CGM2-Modelling.log"
OPENSIM_LOG_FILENAME = "pyCGM2-QTM-CGM2-Modelling-opensim.log"
GENERATE_SESSION_ADVICE = ("check that the session was generated: run the 'Generate Session' analysis "
                           "(or 'CGM2 Full workflow') of the QTM Processing, which exports session.xml "
                           "and the c3d files of the session")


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

    # messages also shown in the Messages window of QTM (every line, through a relay process)
    handler = add_qtm_message_handler(LOGGER.logger, "pyCGM2 Modelling")
    sessionFolder = Path(getattr(args, "session_path", None) or os.getcwd()).resolve()
    try:
        # OpenSim messages in a log of their own (reset), then summarised in the pyCGM2 log
        # (and sent live to QTM, e.g. the inverse kinematics frame by frame)
        with opensim_log(sessionFolder / OPENSIM_LOG_FILENAME, LOGGER.logger,
                         live=lambda msg: handler.send(msg, title="OpenSim")):
            return _run(args)
    except Exception:
        LOGGER.logger.exception("failed")
        raise
    finally:
        LOGGER.logger.removeHandler(handler)
        handler.close()


def _run(args) -> int:
    sessionFolder = Path(getattr(args, "session_path", None) or os.getcwd()).resolve()
    sessionFilename = getattr(args, "sessionFile", None) or "session.xml"

    LOGGER.set_file_handler(long_path(sessionFolder / LOG_FILENAME))  # even in a too deep folder
    LOGGER.setLevel("debug" if getattr(args, "debug", False) else "info")
    LOGGER.logger.info("------------QTM - pyCGM2 Modelling---------------")
    LOGGER.logger.info(f"session folder: {sessionFolder}")

    if not (sessionFolder / sessionFilename).is_file():
        LOGGER.logger.error(f"{sessionFilename} not found in the session folder - {GENERATE_SESSION_ADVICE}")
        return 1
    session = QtmCgmSession(sessionFolder, sessionFilename)
    LOGGER.logger.info(f"----> {session.model_name} <------")
    if not check_paths(sessionFolder, session.xml, session.model_name):
        return 1
    if not check_c3d_files(sessionFolder, session.xml):
        return 1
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


def check_c3d_files(sessionFolder, sessionXML) -> bool:
    """False (error logged) if a c3d file of session.xml is missing (session not generated)."""
    measurements = [qtmTools.findStatic(sessionXML), *qtmTools.findDynamic(sessionXML),
                    qtmTools.findKneeCalibration(sessionXML, "Left"),
                    qtmTools.findKneeCalibration(sessionXML, "Right")]
    filenames = [qtmTools.getFilename(m) for m in measurements if m is not None]
    missing = [f for f in filenames if not os.path.isfile(long_path(Path(sessionFolder) / f))]
    if missing:
        LOGGER.logger.error(f"c3d file(s) not found: {', '.join(missing)} - {GENERATE_SESSION_ADVICE}")
        return False
    return True


def check_paths(sessionFolder, sessionXML, model_name) -> bool:
    """False (error logged) if a file of the run would exceed the Windows path limit."""
    static = qtmTools.findStatic(sessionXML)
    return log_session_paths(LOGGER.logger, sessionFolder,
                             [qtmTools.getFilename(static)] if static is not None else [],
                             [qtmTools.getFilename(m) for m in qtmTools.findDynamic(sessionXML)],
                             qtmTools.detectMeasurementType(sessionXML), model_name)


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
