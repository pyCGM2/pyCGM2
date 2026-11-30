"""
Deprecated module - kept for backward compatibility.

Use :class:`pyCGM2.Anomaly.anomalyFilters.AnomalyDetectionFilter` instead.
"""
import warnings

import btk

from pyCGM2.Anomaly.anomalyDetectionProcedures import AnomalyDetectionProcedure

warnings.warn(
    "pyCGM2.Inspector is deprecated, use pyCGM2.Anomaly.anomalyFilters instead",
    DeprecationWarning, stacklevel=2)


class InspectorFilter(object):
    """Deprecated - returns the raw output of ``procedure.run`` (e.g. ``{"In": [...], "Out": [...]}``).

    Args:
        acq (btk.btkAcquisition): The btk acquisition to be inspected.
        filename (str): Filename of the C3D file associated with the acquisition.
        procedure (AnomalyDetectionProcedure): The procedure to run.
    """
    def __init__(self, acq: btk.btkAcquisition, filename: str, procedure: AnomalyDetectionProcedure, **kwargs):
        self.m_procedure = procedure
        self.m_acq = acq
        self.m_filename = filename
        self.options = kwargs

    def run(self):
        return self.m_procedure.run(self.m_acq, self.m_filename, self.options)
