# -*- coding: utf-8 -*-
"""QTM application processing the modelled trials: gait cycle analysis and Word report.

Run by the QTM Processing (project automation, ``Templates/pyCGM2-processing.bat``) in the
session folder, after *Generate Session* (session.xml and c3d export) and *CGM2 Modelling*.

For each measurement type of the session (e.g. ``Gait - CGM2``):

1. the QTM gait events are converted to pyCGM2 events, without duplicates,
2. the trials with model outputs and valid gait events are kept,
3. the gait cycle analysis is plotted (spatio-temporal, kinematics, kinetics, ground reaction,
   MAP, plantar flexor - knee extensor) against the normative dataset of the session,

then the figures go into a Word report (``gaitReport.docx`` in the session folder, listed by
QTM), built from a docx template as the *flow* report does.
"""

import argparse
import os
import shutil
import tempfile
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

import warnings

import matplotlib
matplotlib.use("Agg")  # figures are only exported: no window from a QTM batch

import pyCGM2
from pyCGM2.Anomaly import anomalyDetectionProcedures, anomalyFilters
from pyCGM2.Lib import analysis, plot
from pyCGM2.QTM import qtmTools
from pyCGM2.QTM.qtmMessages import add_qtm_message_handler
from pyCGM2.Apps.QtmApps.CGMi.QPYCGM2_modelling import (GENERATE_SESSION_ADVICE, check_c3d_files,
                                                          check_paths)
from pyCGM2.QTM.qtmPaths import long_path
from pyCGM2.Report import normativeDatasets, report
from pyCGM2.Tools import btkTools
from pyCGM2.Tools.btkTools import btk
from pyCGM2.Utils import files, utils

LOGGER = pyCGM2.LOGGER

warnings.simplefilter(action='ignore', category=FutureWarning)

LOG_FILENAME = "pyCGM2-QTM-CGM2-Processing.log"
FIGURES_DIRNAME = "pyCGM2-report-figures"
# Word templates of pyCGM2: gaitreport_EN.docxtpl (English, no header, the default),
# gaitreport_Nantes.docxtpl (French, header of the Nantes lab)
PYCGM2_TEMPLATES = os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "templates")
DEFAULT_TEMPLATE = os.path.join(PYCGM2_TEMPLATES, "gaitreport_EN.docxtpl")
# Templates folder of the QTM project, set by pyCGM2-processing.bat
TEMPLATES_DIR_ENV = "PYCGM2_QTM_TEMPLATES"

# QTM event label -> pyCGM2 (label, context, id)
QTM_EVENTS = {"Left Foot Strike": ("Foot Strike", "Left", 1),
              "Left Foot Off": ("Foot Off", "Left", 2),
              "Right Foot Strike": ("Foot Strike", "Right", 1),
              "Right Foot Off": ("Foot Off", "Right", 2)}

# "Normative data" field of the session -> pyCGM2 normative dataset (json file, modality)
NORMATIVE_DATASETS = {"Default": ("CGM23-msm", "Spont"),
                      "Adults": ("CGM23-msm", "Spont"),
                      "Children (all)": ("Schwartz2008", "Free"),
                      "Children (5-8 years)": ("Schwartz2008", "Free"),
                      "Children (9-11 years)": ("Schwartz2008", "Free"),
                      "Children (12-15 years)": ("Schwartz2008", "Free"),
                      "Children (16-18 years)": ("Schwartz2008", "Free")}

# report pages: (page title, needs kinetic cycles, plot function(DATA_PATH, analysis, nds, **export) -> (fig, png))
PAGES = [
    ("Spatio-temporal", False,
     lambda path, ana, nds, **kw: plot.plot_spatioTemporal(path, ana, **kw)),
    ("Kinematics", False,
     lambda path, ana, nds, **kw: plot.plot_DescriptiveKinematic(path, ana, "LowerLimb", nds, **kw)),
    ("Kinetics", True,
     lambda path, ana, nds, **kw: plot.plot_DescriptiveKinetic(path, ana, "LowerLimb", nds, **kw)),
    ("Kinetics - ground reaction", True,
     lambda path, ana, nds, **kw: plot.plot_DescriptiveGRF(path, ana, None, **kw)),
    ("Scores (MAP)", False,
     lambda path, ana, nds, **kw: plot.plot_MAP(path, ana, nds, **kw)),
    ("Plantar flexors - knee extensors", True,
     lambda path, ana, nds, **kw: plot.plotPFKE(path, ana, nds, **kw)),
]


# --------------------------------------------------------------------------- session.xml
def _text(section, tag: str) -> str:
    """Text of a session.xml field, "" if absent."""
    node = section.find(tag) if section is not None else None
    return node.text.strip() if node is not None and node.text else ""


def _age(birth: str, at: str) -> str:
    try:
        b, d = date.fromisoformat(birth), date.fromisoformat(at)
    except ValueError:
        return ""
    return str(d.year - b.year - ((d.month, d.day) < (b.month, b.day)))


def report_infos(sessionXML, types: List[str], dynamicMeasurements) -> Dict:
    """Information shown by the docx template (same structure as the *flow* settings)."""
    subject, session, subsession = sessionXML.Subject, sessionXML.Session, sessionXML.Subsession
    sessionDate = _text(session, "Session_date") or _text(session, "Creation_date")
    ipp = _text(subject, "Patient_ID")
    conditions = []
    for type_ in types:
        first = next(m for m in dynamicMeasurements if qtmTools.isType(m, type_))
        field = lambda tag: _text(first, tag) or _text(subsession, tag)  # noqa: E731
        conditions.append({"ConditionID": type_,
                           "Context": field("Test_condition"),
                           "Task": field("Task"),
                           "Shoes": field("Shoes"),
                           "Orthosis": field("Prothesis_Orthosis"),
                           "ExternalAid": field("External_aid")})
    return {"Ipp": ipp, "Date": sessionDate,
            "SubjectInfo": {"Ipp": ipp,
                            "Age": _age(_text(subject, "Date_of_birth"), sessionDate),
                            "Date": sessionDate,
                            "SessionNumber": _text(session, "Case_ID") or subsession.attrs.get("Filename", "")},
            "Protocol": {"Conditions": conditions}}


def normative_dataset(sessionXML, override: Optional[str] = None) -> normativeDatasets.NormativeData:
    """Normative dataset from ``--normative file:modality`` or the "Normative data" field."""
    if override:
        name, modality = override.split(":")
    else:
        choice = _text(sessionXML.Session, "Normative_data") or "Default"
        if choice not in NORMATIVE_DATASETS:
            LOGGER.logger.warning(f"normative data [{choice}] not available in pyCGM2: default dataset used")
            choice = "Default"
        name, modality = NORMATIVE_DATASETS[choice]
    LOGGER.logger.info(f"normative dataset: {name} ({modality})")
    return normativeDatasets.NormativeData(name, modality)


# --------------------------------------------------------------------------- trials
def convert_qtm_events(acq) -> int:
    """Add the pyCGM2 events matching the QTM gait events, skipping those already there.

    The time of the QTM event is copied as is: btkTools.smartCreateEvent computes the time as
    frame / frequency, so the frame read back from the written c3d would be one frame later.

    Returns the number of events added (0 when the trial is processed again).
    """
    qtmEvents = [ev for ev in btk.Iterate(acq.GetEvents())
                 if ev.GetContext() == "" and ev.GetLabel() in QTM_EVENTS]
    added = 0
    for ev in qtmEvents:
        label, context, id_ = QTM_EVENTS[ev.GetLabel()]
        if ev.GetFrame() in btkTools.smartGetEvents(acq, label, context):
            continue
        new = btk.btkEvent(label, ev.GetTime(), context, btk.btkEvent.Manual, ev.GetSubject(), "")
        new.SetFrame(ev.GetFrame())
        new.SetId(id_)
        acq.AppendEvent(new)
        added += 1
    return added


def is_modelled(acq) -> bool:
    return any(acq.GetPoint(i).GetLabel().endswith("Angles") for i in range(acq.GetPointNumber()))


def select_trials(DATA_PATH: str, measurements) -> List[str]:
    """Trials of a measurement type usable for the analysis: modelled, with valid gait events."""
    trials = []
    for measurement in measurements:
        filename = qtmTools.getFilename(measurement)
        acq = btkTools.smartReader(DATA_PATH + filename)
        if not is_modelled(acq):
            LOGGER.logger.warning(f"[{filename}] excluded: no model output (run CGM2 Modelling)")
            continue
        procedure = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, filename, procedure).run()
        if anomaly["ErrorState"]:
            LOGGER.logger.warning(f"[{filename}] excluded: bad gait events")
            continue
        trials.append(filename)
    return trials


# --------------------------------------------------------------------------- report
def template_folders(sessionFolder: Path) -> List[Path]:
    """Folders where a template given by its name is looked for, in this order:

    the Templates folder of the QTM project (given by pyCGM2-processing.bat, else found above the
    session folder, next to ``Settings.paf``, when run outside QTM), then the templates of pyCGM2.
    """
    folders = [Path(os.environ[TEMPLATES_DIR_ENV])] if os.environ.get(TEMPLATES_DIR_ENV) else []
    folders += [parent / "Templates" for parent in sessionFolder.parents if (parent / "Settings.paf").is_file()]
    return folders + [Path(PYCGM2_TEMPLATES)]


def find_template(sessionFolder: Path, sessionXML, override: Optional[str] = None) -> Optional[str]:
    """Word template of the report: ``--template``, else the "Report template" field of the session.

    The value is a full path, or a file name looked for in :func:`template_folders`. Without value
    (session made before the field existed), the default template of pyCGM2.

    Returns None if the template is not found.
    """
    name = override or _text(sessionXML.Subsession, "Report_template")
    if not name:
        return DEFAULT_TEMPLATE
    if os.path.isabs(name):
        return name if os.path.isfile(name) else None
    for folder in template_folders(sessionFolder):
        if (folder / name).is_file():
            return str(folder / name)
    return None


def add_section(gaitReport: report.Report, index: int, DATA_PATH: str, figures_path: str,
                type_: str, trials: List[str], nds) -> int:
    """Analyse the trials of a measurement type and add its pages to the report.

    Returns the number of pages added.
    """
    gaitReport.add_analysisSection(f"{type_} ({len(trials)} trial(s))")
    analysisInstance = analysis.makeAnalysis(DATA_PATH, trials, eventType="Gait")
    export = dict(OUT_PATH=figures_path, exportPng=True, outputName=type_, show=False)
    # kinetic cycles = cycles with a foot on a force plate (Left-FP / Right-FP events of the fitting)
    kinetics = bool(analysisInstance.kineticStats.data)
    if not kinetics:
        LOGGER.logger.warning(f"{type_}: no cycle with a foot on a force plate - kinetic pages skipped")
    pages = 0
    for title, needsKinetics, plotter in PAGES:
        if needsKinetics and not kinetics:
            continue
        try:
            _, png = plotter(DATA_PATH, analysisInstance, nds, **export)
        except Exception as error:  # e.g. no force plate: no kinetics, the report goes on
            LOGGER.logger.warning(f"{type_} - {title}: figure not generated ({error})")
            continue
        # short name: the pyCGM2 names (some ignore outputName) exceed the Windows path limit
        # (260 characters) in the deep QTM session folders
        short = f"{type_} - {pages + 1:02d}.png"
        os.replace(figures_path + png, figures_path + short)
        png = short
        gaitReport.add_pageToAnalysis(index, png, title)
        pages += 1
    LOGGER.logger.info(f"{type_}: {pages} page(s) from {len(trials)} trial(s)")
    return pages


def main(args=None):
    """Run the application: gait analysis and Word report of the QTM session.

    Args:
        args (argparse.Namespace, optional): Parsed command-line arguments. If None, arguments are
            parsed from the command line.

    Returns:
        int: 0 if the report was generated without anomaly, 1 otherwise.
    """
    if args is None:
        args = get_parser().parse_args()

    # messages also shown in the Messages window of QTM (every line, through a relay process)
    handler = add_qtm_message_handler(LOGGER.logger, "pyCGM2 Processing")
    try:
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
    DATA_PATH = str(sessionFolder) + "\\"

    LOGGER.set_file_handler(long_path(sessionFolder / LOG_FILENAME))  # even in a too deep folder
    LOGGER.setLevel("debug" if getattr(args, "debug", False) else "info")
    LOGGER.logger.info("------------QTM - pyCGM2 CGM Processing---------------")
    LOGGER.logger.info(f"session folder: {sessionFolder}")

    if not (sessionFolder / sessionFilename).is_file():
        LOGGER.logger.error(f"{sessionFilename} not found in the session folder - {GENERATE_SESSION_ADVICE}")
        return 1
    sessionXML = files.readXml(DATA_PATH, sessionFilename)
    LOGGER.logger.info(f"----> {_text(sessionXML.Subsession, 'CGM2_Model')} <------")
    if not check_paths(sessionFolder, sessionXML, _text(sessionXML.Subsession, "CGM2_Model")):
        return 1
    if not check_c3d_files(sessionFolder, sessionXML):
        return 1
    detectAnomaly = False

    # QTM events -> pyCGM2 events, written in the c3d
    dynamicMeasurements = qtmTools.findDynamic(sessionXML)
    for measurement in dynamicMeasurements:
        filename = qtmTools.getFilename(measurement)
        acq = btkTools.smartReader(DATA_PATH + filename)
        added = convert_qtm_events(acq)
        if added:
            btkTools.smartWriter(acq, DATA_PATH + filename)
        LOGGER.logger.info(f"[{filename}] {added} QTM event(s) converted")

    # "Create PDF report": same field in the sessions made before "Create Word report"
    createReport = utils.toBool(_text(sessionXML.Subsession, "Create_Word_report")
                                or _text(sessionXML.Subsession, "Create_PDF_report") or "True")
    if not createReport:
        LOGGER.logger.info("Word report not requested (session field 'Create Word report')")
        return 0

    nds = normative_dataset(sessionXML, getattr(args, "normative", None))
    # figures made in a short temporary folder (Windows path limit), then copied in the session folder
    figures_path = tempfile.mkdtemp(prefix="pyCGM2-") + "\\"

    gaitReport = report.Report()
    reportedTypes = []
    for type_ in qtmTools.detectMeasurementType(sessionXML):
        measurements = [m for m in dynamicMeasurements if qtmTools.isType(m, type_)]
        trials = select_trials(DATA_PATH, measurements)
        if len(trials) < len(measurements):
            detectAnomaly = True
        if not trials:
            LOGGER.logger.error(f"{type_}: no usable trial, section skipped")
            continue
        add_section(gaitReport, len(reportedTypes) + 1, DATA_PATH, figures_path, type_, trials, nds)
        reportedTypes.append(type_)

    if reportedTypes:
        template = find_template(sessionFolder, sessionXML, getattr(args, "template", None))
        if template is None:
            detectAnomaly = True
            name = getattr(args, "template", None) or _text(sessionXML.Subsession, "Report_template")
            searched = ", ".join(str(f) for f in template_folders(sessionFolder))
            LOGGER.logger.error(f"Word template [{name}] not found (searched in: {searched}) - default template used")
            template = DEFAULT_TEMPLATE
        LOGGER.logger.info(f"Word template: {template}")
        infos = report_infos(sessionXML, reportedTypes, dynamicMeasurements)
        gaitReport.generateWord(template, DATA_PATH, figures_path, processedInfos=infos)
        shutil.rmtree(DATA_PATH + FIGURES_DIRNAME, ignore_errors=True)  # figures of this report only
        shutil.copytree(figures_path, DATA_PATH + FIGURES_DIRNAME)
        docx = DATA_PATH + "gaitReport.docx"
        LOGGER.logger.info(f"Word report: {docx}")
        if not getattr(args, "no_open", False):
            os.startfile(docx)
    else:
        detectAnomaly = True
        LOGGER.logger.error("no report generated: no usable trial")
    shutil.rmtree(figures_path, ignore_errors=True)

    LOGGER.logger.info("-------------------------------------------------------")
    if detectAnomaly:
        LOGGER.logger.error(
            "Anomalies has been detected - Find Error messages, then check warning message in the log file")
    else:
        LOGGER.logger.info("workflow return with NO detected anomalies")
    return 1 if detectAnomaly else 0


def add_arguments(parser: argparse.ArgumentParser):
    """Options of the processing, shared with the ``pyCGM2 QTM CGM Processing`` command."""
    parser.add_argument("--sessionFile", default="session.xml", help="session file exported by QTM")
    parser.add_argument("--session-path", dest="session_path", default=None,
                        help="session folder (default: current folder, as run by QTM)")
    parser.add_argument("--normative", default=None,
                        help="normative dataset as file:modality (default: from the session), "
                             "e.g. Schwartz2008:Free")
    parser.add_argument("--template", default=None,
                        help="docx template of the report, full path or file name of the Templates "
                             "folder of the QTM project or of pyCGM2 (default: 'Report template' "
                             "field of the session)")
    parser.add_argument("--no-open", dest="no_open", action="store_true",
                        help="do not open the report in Word")


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QTM CGM processing: gait analysis and Word report")
    add_arguments(parser)
    parser.add_argument("--debug", action="store_true", help="set logger as debug mode")
    return parser


if __name__ == '__main__':
    raise SystemExit(main())
