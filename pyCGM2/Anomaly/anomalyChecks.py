"""
High-level anomaly checks run by the CGM pipelines (``pyCGM2.Lib.CGM``).

Each check chains the detection procedures of
:mod:`pyCGM2.Anomaly.anomalyDetectionProcedures` and returns a report:

.. code-block:: python

    {"ErrorState": bool,            # True if at least one anomaly was detected
     "Anthropometry": dict,         # static only - output of AnthropoDataAnomalyProcedure
     "MarkerPresence": {"In": [...], "Out": [...]},
     "MarkerOutliers": {marker: [frames]},
     "ForcePlates": ...}            # dynamic only, if force plates exist
"""
import btk

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Tools import btkTools
from pyCGM2.Anomaly import anomalyFilters
from pyCGM2.Anomaly import anomalyDetectionProcedures

from typing import List, Dict, Optional

STATIC_ROLLING_WINDOW = 4
DYNAMIC_ROLLING_WINDOW = 5


def _checkMarkers(acq: btk.btkAcquisition, filename: str, markersets: List[List[str]],
                  window: int, frameRange: Optional[List[int]], report: Dict):
    """Marker presence then rolling outlier detection, markerset by markerset."""
    for markerset in markersets:
        mpdp = anomalyDetectionProcedures.MarkerPresenceDetectionProcedure(markerset)
        presence = anomalyFilters.AnomalyDetectionFilter(acq, filename, mpdp).run()["Output"]
        report["MarkerPresence"]["In"] += presence["In"]
        report["MarkerPresence"]["Out"] += presence["Out"]

        if presence["In"] != []:
            madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure(
                presence["In"], plot=False, window=window)
            options = {} if frameRange is None else {"frameRange": frameRange}
            anomaly = anomalyFilters.AnomalyDetectionFilter(acq, filename, madp, **options).run()
            report["MarkerOutliers"].update(anomaly["Output"])
            if anomaly["ErrorState"]:
                report["ErrorState"] = True


def checkStaticAnomalies(acq: btk.btkAcquisition, filename: str, mp: Dict,
                         markersets: List[List[str]]) -> Dict:
    """Anomaly checks of a static (calibration) trial.

    Checks the anthropometric parameters, the presence of the markers and
    the marker trajectories (rolling detector over the whole trial).

    Args:
        acq (btk.btkAcquisition): Static acquisition.
        filename (str): Filename of the static trial (used in log messages).
        mp (Dict): Anthropometric parameters required by the model.
        markersets (List[List[str]]): Marker sets to check (e.g. lower limb, thorax, upper limb tracking markers).

    Returns:
        Dict: Anomaly report (see module docstring).
    """
    report = {"ErrorState": False,
              "Anthropometry": None,
              "MarkerPresence": {"In": [], "Out": []},
              "MarkerOutliers": {}}

    adap = anomalyDetectionProcedures.AnthropoDataAnomalyProcedure(mp)
    mpAnomaly = anomalyFilters.AnomalyDetectionFilter(None, None, adap).run()
    report["Anthropometry"] = mpAnomaly["Output"]
    if mpAnomaly["ErrorState"]:
        report["ErrorState"] = True

    _checkMarkers(acq, filename, markersets, STATIC_ROLLING_WINDOW, None, report)

    return report


def checkDynamicAnomalies(acq: btk.btkAcquisition, filename: str,
                          markersets: List[List[str]], frameRange: List[int]) -> Dict:
    """Anomaly checks of a dynamic (fitting) trial.

    Checks the presence of the markers, the marker trajectories (rolling detector)
    and, if force plates exist, the force plate signals (saturation) within ``frameRange``.

    Args:
        acq (btk.btkAcquisition): Dynamic acquisition.
        filename (str): Filename of the dynamic trial (used in log messages).
        markersets (List[List[str]]): Marker sets to check.
        frameRange (List[int]): ``[firstFrame, lastFrame]`` analysed.

    Returns:
        Dict: Anomaly report (see module docstring).
    """
    report = {"ErrorState": False,
              "MarkerPresence": {"In": [], "Out": []},
              "MarkerOutliers": {},
              "ForcePlates": None}

    _checkMarkers(acq, filename, markersets, DYNAMIC_ROLLING_WINDOW, frameRange, report)

    if btkTools.checkForcePlateExist(acq):
        afpp = anomalyDetectionProcedures.ForcePlateAnomalyProcedure()
        fpAnomaly = anomalyFilters.AnomalyDetectionFilter(acq, filename, afpp, frameRange=frameRange).run()
        report["ForcePlates"] = fpAnomaly["Output"]
        if fpAnomaly["ErrorState"]:
            report["ErrorState"] = True

    return report
