"""
Deprecated module - kept for backward compatibility.

The marker presence check now lives in :mod:`pyCGM2.Anomaly.anomalyDetectionProcedures`.
Use :class:`pyCGM2.Anomaly.anomalyDetectionProcedures.MarkerPresenceDetectionProcedure`
with :class:`pyCGM2.Anomaly.anomalyFilters.AnomalyDetectionFilter` instead.
"""
import warnings

from pyCGM2.Anomaly.anomalyDetectionProcedures import AnomalyDetectionProcedure as InspectorProcedure
from pyCGM2.Anomaly.anomalyDetectionProcedures import MarkerPresenceDetectionProcedure

warnings.warn(
    "pyCGM2.Inspector is deprecated, use pyCGM2.Anomaly.anomalyDetectionProcedures instead",
    DeprecationWarning, stacklevel=2)

__all__ = ["InspectorProcedure", "MarkerPresenceDetectionProcedure"]
