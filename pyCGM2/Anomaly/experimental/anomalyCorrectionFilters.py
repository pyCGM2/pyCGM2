"""Experimental - filter running an anomaly correction procedure.

Not used by the CGM pipelines.
"""
import btk
import pyCGM2
LOGGER = pyCGM2.LOGGER
from pyCGM2.Anomaly.experimental.anomalyCorrectionProcedures import AnomalyCorrectionProcedure


class AnomalyCorrectionFilter(object):
    """Anomaly correction filter.

    This filter interfaces with an anomaly correction procedure to correct identified anomalies in biomechanical data.

    Args:
        acq (btk.btkAcquisition): A BTK acquisition instance containing biomechanical data.
        filename (str): The name of the file associated with the BTK acquisition data.
        procedure (AnomalyCorrectionProcedure): An instance of a subclass of AnomalyCorrectionProcedure used for correcting anomalies.

    """

    def __init__(self, acq:btk.btkAcquisition, filename:str, procedure:AnomalyCorrectionProcedure):
        """Initializes the AnomalyCorrectionFilter with the given acquisition data, file name, and procedure."""
        self.m_procedure = procedure
        self.m_acq = acq
        self.m_filename = filename

    def run(self):
        """Executes the anomaly correction filter.

        Runs the specified anomaly correction procedure on the acquisition data and returns the corrected data.

        Returns:
            Any: The result of the anomaly correction procedure, typically an updated acquisition instance or similar.
        """
        out = self.m_procedure.run(self.m_acq, self.m_filename)

        return out
