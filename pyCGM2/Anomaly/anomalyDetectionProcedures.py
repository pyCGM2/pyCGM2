""" This module gathers anomaly detectors on markers, events, force plate signals and anthropometric data

check out the script : `\\Tests\\test_anomalies.py` for example

"""

from pyCGM2.Signal import anomaly
from pyCGM2.Tools import btkTools
from pyCGM2.Utils import utils

import numpy as np

import pyCGM2
LOGGER = pyCGM2.LOGGER

from typing import List, Tuple, Dict, Optional, Union

import btk

class AnomalyDetectionProcedure(object):
    """Abstract base class for anomaly detection procedures.

    This class provides a basic structure for implementing different anomaly detection techniques.
    It should be extended to add specific functionalities for various types of anomaly detection.
    """

    def __init__(self):
        """Initializes the AnomalyDetectionProcedure class."""
        self.anomaly = {"Output": None,
                        "ErrorState": False}

    def run(self, acq:btk.btkAcquisition, filename:str, options:Dict):
        """Abstract method to run the anomaly detection procedure.

        Args:
            acq (btk.btkAcquisition): An instance of a btk acquisition object.
            filename (str): The filename of the data to be processed.
            options (Dict): A dictionary of options specific to the detection procedure.
        """
        pass

    def getAnomaly(self):
        """Returns the detected anomaly.

        Returns:
            dict: A dictionary containing the anomaly output and error state.
        """
        return self.anomaly


class MarkerPresenceDetectionProcedure(AnomalyDetectionProcedure):
    """Check the presence of markers in an acquisition.

    A marker is considered absent if it does not exist in the acquisition or if it is
    a phantom (all residuals equal to -1).

    The ``Output`` of the anomaly dictionary is ``{"In": [...], "Out": [...]}``.
    Missing markers are only logged: ``ErrorState`` stays ``False``.

    Args:
        markers (Optional[List]): Marker labels to check. Defaults to None.
    """

    def __init__(self, markers: Optional[List] = None):
        super(MarkerPresenceDetectionProcedure, self).__init__()
        self.markers = markers

    def run(self, acq: btk.btkAcquisition, filename: str, options: Dict) -> Dict:
        """Run the marker presence check.

        Args:
            acq (btk.btkAcquisition): A btk acquisition instance.
            filename (str): Filename of the data being processed.
            options (Dict): Additional options passed from the filter (not used).

        Returns:
            Dict: ``{"In": present markers, "Out": absent markers}``.
        """
        markersIn = []
        markersOut = []

        for marker in self.markers:
            try:
                acq.GetPoint(marker)
            except RuntimeError:
                markersOut.append(marker)
            else:
                if btkTools.isPhantom(acq, marker):
                    markersOut.append(marker)
                else:
                    markersIn.append(marker)

        if markersOut != []:
            if markersIn == []:
                LOGGER.logger.info("[pyCGM2-Anomaly]  none of the markers %s exists in the file [%s]" % (markersOut, filename))
            else:
                for markerOut in markersOut:
                    LOGGER.logger.info("[pyCGM2-Anomaly]  marker [%s] - not exist in the file [%s]" % (markerOut, filename))

        out = {"In": markersIn, "Out": markersOut}
        self.anomaly["Output"] = out
        self.anomaly["ErrorState"] = False
        return out


class MarkerGapDetectionProcedure(AnomalyDetectionProcedure):
    """Detect the gaps (occluded frames, residual -1) of marker trajectories.

    A marker without any valid frame (phantom) is reported as absent, not as a gap.

    The ``Output`` of the anomaly dictionary is::

        {"Gaps": {marker: [[firstFrame, lastFrame], ...]},   # absolute c3d frames
         "GapFrames": {marker: number of occluded frames},
         "Absent": [markers without any valid frame],
         "Checked": [markers checked]}

    ``ErrorState`` is ``True`` if at least one marker has a gap.

    Args:
        markers (Optional[List]): Marker labels to check. Defaults to None, all the markers
            of the acquisition (``btkTools.GetMarkerNames``).

    Kwargs (of the filter):
        frameRange (List[int]): ``[firstFrame, lastFrame]`` (absolute c3d frames) to check.
    """

    def __init__(self, markers: Optional[List] = None):
        super(MarkerGapDetectionProcedure, self).__init__()
        self.markers = markers

    @staticmethod
    def _gap_segments(occluded: np.ndarray, first_frame: int) -> List[List[int]]:
        """Contiguous runs of occluded frames, as [first, last] absolute frames."""
        segments = []
        start = None
        for i, flag in enumerate(occluded):
            if flag and start is None:
                start = i
            elif not flag and start is not None:
                segments.append([first_frame + start, first_frame + i - 1])
                start = None
        if start is not None:
            segments.append([first_frame + start, first_frame + len(occluded) - 1])
        return segments

    def run(self, acq: btk.btkAcquisition, filename: str, options: Dict) -> Dict:
        """Run the gap detection.

        Args:
            acq (btk.btkAcquisition): A btk acquisition instance.
            filename (str): Filename of the data being processed.
            options (Dict): Filter options (``frameRange``).

        Returns:
            Dict: see the class docstring.
        """
        markers = self.markers if self.markers is not None else btkTools.GetMarkerNames(acq)
        first_frame = acq.GetFirstFrame()
        begin, end = 0, acq.GetPointFrameNumber()
        if options.get("frameRange") is not None:
            begin = options["frameRange"][0] - first_frame
            end = options["frameRange"][1] - first_frame + 1

        gaps, gap_frames, absent, checked = {}, {}, [], []
        for marker in markers:
            if not btkTools.isPointExist(acq, marker, ignorePhantom=False):
                absent.append(marker)
                continue
            occluded = acq.GetPoint(marker).GetResiduals().ravel()[begin:end] < 0
            if occluded.size == 0 or occluded.all():
                absent.append(marker)
                continue
            checked.append(marker)
            if occluded.any():
                gaps[marker] = self._gap_segments(occluded, first_frame + begin)
                gap_frames[marker] = int(occluded.sum())

        if gaps:
            LOGGER.logger.info("[pyCGM2-Anomaly] file [%s] - %i marker(s) with gaps: %s"
                               % (filename, len(gaps),
                                  ", ".join(f"{m} ({n} frames)" for m, n in gap_frames.items())))

        out = {"Gaps": gaps, "GapFrames": gap_frames, "Absent": absent, "Checked": checked}
        self.anomaly["Output"] = out
        self.anomaly["ErrorState"] = bool(gaps)
        return out


class MarkerAnomalyDetectionRollingProcedure(AnomalyDetectionProcedure):
    """Marker anomaly detection using rolling statistics.

    Each coordinate (X, Y, Z) of a marker trajectory is compared to its rolling
    median (or mean) with :func:`pyCGM2.Signal.anomaly.anomaly_rolling`.
    A frame is an anomaly if at least one coordinate is flagged (union of the 3 axes).

    The ``Output`` of the anomaly dictionary is ``{marker: [frames]}``, with frames
    expressed in the acquisition frame numbering.

    Attributes:
        m_markers (List): List of marker labels.
        _plot (bool): Flag indicating whether to enable plotting.
        _aprioriError (float): A priori error on the marker trajectory.
        _window (int): Size of the rolling windows.
        _threshold (float): Detector threshold.
        _method (str): Method to use for rolling statistics, either 'mean' or 'median'.
    """

    def __init__(self, markers:List, plot:bool=False, **kwargs):
        """
        Initialize the MarkerAnomalyDetectionRollingProcedure class with given parameters.

        Args:
            markers (List): List of marker labels.
            plot (bool, optional): Flag indicating whether to enable plotting. Defaults to False.
            **kwargs: aprioriError (default 3), window (default 10), threshold (default 3)
                and method (default 'median'). The legacy spelling ``treshold`` is still accepted.
        """

        super(MarkerAnomalyDetectionRollingProcedure, self).__init__()

        if type(markers) == str:
            markers = [markers]

        self.m_markers = markers
        self._plot = plot

        self._aprioriError = kwargs.get("aprioriError", 3)
        self._window = kwargs.get("window", 10)
        self._threshold = kwargs.get("threshold", kwargs.get("treshold", 3))
        self._method = kwargs.get("method", "median")

    def run(self, acq:btk.btkAcquisition, filename:str, options:Dict):
        """Run the marker anomaly detection procedure.

        Args:
            acq (btk.btkAcquisition): A btk acquisition instance.
            filename (str): Filename of the data being processed.
            options (Dict): Additional options passed from the filter. It can include
                'frameRange' ([firstFrame, lastFrame]) to restrict the analysis.
        """

        errorState = False

        out = {}

        ff = acq.GetFirstFrame()
        lf = acq.GetLastFrame()

        if "frameRange" in options.keys():
            frameInit = options["frameRange"][0]-ff
            frameEnd = options["frameRange"][1]-ff+1
        else:
            frameInit = 0
            frameEnd = lf-ff+1

        # index i of the analysed slice corresponds to the acquisition frame ff + frameInit + i
        frameOffset = ff + frameInit

        for marker in self.m_markers:
            pointValues = acq.GetPoint(marker).GetValues()[frameInit:frameEnd, :]

            anomalyFrames = set()
            for axis in range(3):
                indices = anomaly.anomaly_rolling(pointValues[:, axis],
                                                  aprioriError=self._aprioriError,
                                                  label=marker + " ["+filename+"]",
                                                  window=self._window,
                                                  threshold=self._threshold,
                                                  method=self._method,
                                                  plot=self._plot,
                                                  referenceValues=None)
                anomalyFrames.update(int(it) + frameOffset for it in indices)

            anomalyFrames = sorted(anomalyFrames)

            if anomalyFrames != []:
                LOGGER.logger.warning("[pyCGM2-Anomaly]  marker %s [file : %s]- anomalies found at %s" % (
                    marker, filename, anomalyFrames))
                errorState = True
            out[marker] = anomalyFrames

        self.anomaly["Output"] = out
        self.anomaly["ErrorState"] = errorState


class GaitEventAnomalyProcedure(AnomalyDetectionProcedure):
    """Gait event anomaly detector.

    This class implements a procedure for detecting anomalies in gait events.

    Inherits from AnomalyDetectionProcedure.
    """

    def __init__(self):
        """Initializes the GaitEventAnomalyProcedure class."""
        super(GaitEventAnomalyProcedure, self).__init__()

    def run(self, acq:btk.btkAcquisition, filename:str, options:Dict):
        """Run the gait event anomaly detection procedure.

        This method analyzes gait events and detects any anomalies, such as two consecutive identical events.

        Args:
            acq (btk.btkAcquisition): An instance of a btk acquisition object.
            filename (str): The filename of the data being processed.
            options (Dict): Additional options passed from the filter.
        """

        errorState = False

        events = acq.GetEvents()
        if events.GetItemNumber() != 0:

            contexts = [ev.GetContext() for ev in btk.Iterate(events)]
            hasLeft = "Left" in contexts
            hasRight = "Right" in contexts

            if hasLeft and hasRight:
                if self._checkSequence(events, ["Left", "Right"], filename, ""):
                    errorState = True

            if hasLeft:
                if self._checkSequence(events, ["Left"], filename, "Wrong Left Event - ", "left"):
                    errorState = True

            if hasRight:
                if self._checkSequence(events, ["Right"], filename, "Wrong Right Event - ", "right"):
                    errorState = True

        else:
            LOGGER.logger.warning(
                "[pyCGM2-Anomaly] No gait events are in the trial (%s)" % (filename))
            self.anomaly["Output"] = "No gait events"

        self.anomaly["ErrorState"] = errorState
        return errorState

    @staticmethod
    def _checkSequence(events, contexts: List[str], filename: str, prefix: str, side: Optional[str] = None) -> bool:
        """Check that Foot Strike and Foot Off events alternate for the given contexts.

        Returns:
            bool: True if two consecutive identical events are found.
        """
        pairs = sorted((it.GetFrame(), it.GetLabel()) for it in btk.Iterate(events)
                       if it.GetLabel() in ["Foot Strike", "Foot Off"] and it.GetContext() in contexts)

        if len(pairs) < 2:
            if side is not None:
                LOGGER.logger.warning("[pyCGM2-Anomaly] Only one %s events" % (side))
            return False

        errorState = False
        for (_, previous), (frame, label) in zip(pairs[:-1], pairs[1:]):
            if label == previous:
                LOGGER.logger.warning(
                    "[pyCGM2-Anomaly] file (%s) - %stwo consecutive (%s) detected at frame (%i)" % (filename, prefix, label, frame))
                errorState = True
        return errorState


class ForcePlateAnomalyProcedure(AnomalyDetectionProcedure):
    """Force plate anomaly detector.

    This class is designed to detect anomalies in force plate data, such as saturated signals.

    The vertical force Fz is considered saturated when its maximum value is held over a
    plateau of consecutive analog samples lasting at least ``minPlateauDuration``
    (and at least ``MIN_PLATEAU_SAMPLES`` samples). Two equal samples at the peak are not a saturation.

    Args:
        minPlateauDuration (float, optional): Minimal duration (s) of the plateau at the maximum. Defaults to 0.005.

    Inherits from AnomalyDetectionProcedure.
    """

    MIN_PLATEAU_SAMPLES = 3

    def __init__(self, minPlateauDuration: float = 0.005):
        """Initializes the ForcePlateAnomalyProcedure class."""
        super(ForcePlateAnomalyProcedure, self).__init__()
        self.m_minPlateauDuration = minPlateauDuration

    @staticmethod
    def _longestRun(indexes: np.ndarray) -> np.ndarray:
        """Return the longest run of consecutive indexes."""
        runs = np.split(indexes, np.where(np.diff(indexes) != 1)[0] + 1)
        return max(runs, key=len)

    def run(self, acq:btk.btkAcquisition, filename:str, options:Dict):

        """Run the force plate anomaly detection procedure.

        This method checks force plate signals for anomalies like saturation. The analysis can be customized using the `options` dictionary.

        Args:
            acq (btk.btkAcquisition): A btk acquisition instance.
            filename (str): Filename of the data being processed.
            options (Dict): Additional options passed from the filter. It can include:
                - 'frameRange' (List[int, int]): A list of two integers specifying the start and end frames for the analysis.
                If not provided, the analysis uses the full range of frames available in the acquisition data.

        Note: Other options may be included in the dictionary, but they are not currently used in this implementation.

        The ``Output`` of the anomaly dictionary is ``{forcePlateNumber: [frames]}`` for the
        saturated force plates, with frames expressed in the acquisition (point) frame numbering.
        """

        ff = acq.GetFirstFrame()
        lf = acq.GetLastFrame()

        if "frameRange" in options.keys():
            frameInit = options["frameRange"][0]-ff
            frameEnd = options["frameRange"][1]-ff+1
        else:
            frameInit = ff-ff
            frameEnd = lf-ff+1

        # ground reaction forces are sampled at the analog rate
        ratio = acq.GetNumberAnalogSamplePerFrame()

        minPlateauSamples = max(self.MIN_PLATEAU_SAMPLES,
                                int(round(self.m_minPlateauDuration * acq.GetAnalogFrequency())))

        errorState = False
        saturatedFrames = {}

        # --- ground reaction force wrench ---
        pfe = btk.btkForcePlatformsExtractor()
        grwf = btk.btkGroundReactionWrenchFilter()
        pfe.SetInput(acq)
        pfc = pfe.GetOutput()
        grwf.SetInput(pfc)
        grwc = grwf.GetOutput()
        grwc.Update()

        fp_counter = 1
        for fpIt in btk.Iterate(grwc):
            force_Z = fpIt.GetForce().GetValues()[frameInit*ratio:frameEnd*ratio, 2]

            maxFz = np.max(force_Z)
            if maxFz != 0:
                plateau = self._longestRun(np.where(force_Z == maxFz)[0])

                if plateau.shape[0] >= minPlateauSamples:
                    LOGGER.logger.warning(
                        "[pyCGM2-Anomaly] - check Force plate (%s) of file [%s] - signal Fz seems saturated (%i samples at %.1f N)" % (
                            str(fp_counter), filename, plateau.shape[0], maxFz))
                    errorState = True
                    # analog samples -> acquisition (point) frames
                    saturatedFrames[fp_counter] = sorted(set(int(it)//ratio + ff + frameInit for it in plateau))

            fp_counter += 1

        self.anomaly["Output"] = saturatedFrames
        self.anomaly["ErrorState"] = errorState


class AnthropoDataAnomalyProcedure(AnomalyDetectionProcedure):
    """Anthropometric data anomaly detector.

    This class implements a procedure for detecting anomalies in anthropometric data, such as implausible body measurements.

    Inherits from AnomalyDetectionProcedure.

    Attributes:
        mp (Dict): A dictionary containing anthropometric measurements.
    """

    def __init__(self, mp):
        """
        Initializes the AnthropoDataAnomalyProcedure class with given anthropometric measurements.

        Args:
            mp (Dict): A dictionary containing anthropometric measurements.
        """
        super(AnthropoDataAnomalyProcedure, self).__init__()

        self.mp = mp

    def run(self, acq:btk.btkAcquisition, filename:str, options:Dict):
        """Run the anthropometric data anomaly detection procedure.

        This method checks for anomalies in anthropometric data, such as extremely low body mass or disproportionate limb measurements. The `options` parameter is included for future extensibility but is not currently used in the implementation.

        Args:
            acq (btk.btkAcquisition): A btk acquisition instance.
            filename (str): Filename of the data being processed.
            options (Dict): Additional options passed from the filter. Currently, this parameter is not used in the implementation.

        Note: Future versions of this method may use the `options` dictionary to provide additional customization and functionality.
        """

        errorState = False

        if self.mp["Bodymass"] < 15:
            LOGGER.logger.warning("[pyCGM2-Anomaly] Bodymass < 15 kg ")
            errorState = True
        if self.mp["RightLegLength"] < 400:
            LOGGER.logger.warning("[pyCGM2-Anomaly] Right Leg Length < 400 mm")
            errorState = True
        if self.mp["LeftLegLength"] < 400:
            LOGGER.logger.warning("[pyCGM2-Anomaly] Left Leg Length < 400 mm")
            errorState = True
        if self.mp["RightKneeWidth"] < self.mp["RightAnkleWidth"]:
            LOGGER.logger.error(
                "[pyCGM2-Anomaly] Right ankle width > knee width ")
            errorState = True
        if self.mp["LeftKneeWidth"] < self.mp["LeftAnkleWidth"]:
            LOGGER.logger.error(
                "[pyCGM2-Anomaly] Left ankle width > knee width ")
            errorState = True
        if self.mp["RightKneeWidth"] > self.mp["RightLegLength"]:
            LOGGER.logger.error(
                "[pyCGM2-Anomaly]  Right knee width > leg length ")
            errorState = True
        if self.mp["LeftKneeWidth"] > self.mp["LeftLegLength"]:
            LOGGER.logger.error(
                " [pyCGM2-Anomaly] Left knee width > leg length ")
            errorState = True

        if not utils.isInRange(self.mp["RightKneeWidth"],
                               self.mp["LeftKneeWidth"]-0.3
                               * self.mp["LeftKneeWidth"],
                               self.mp["LeftKneeWidth"]+0.3*self.mp["LeftKneeWidth"]):
            LOGGER.logger.warning(
                "[pyCGM2-Anomaly] Knee widths differed by more than 30%")
            errorState = True

        if not utils.isInRange(self.mp["RightAnkleWidth"],
                               self.mp["LeftAnkleWidth"]-0.3
                               * self.mp["LeftAnkleWidth"],
                               self.mp["LeftAnkleWidth"]+0.3*self.mp["LeftAnkleWidth"]):
            LOGGER.logger.warning(
                "[pyCGM2-Anomaly] Ankle widths differed by more than 30%")
            errorState = True

        if not utils.isInRange(self.mp["RightLegLength"],
                               self.mp["LeftLegLength"]-0.3
                               * self.mp["LeftLegLength"],
                               self.mp["LeftLegLength"]+0.3*self.mp["LeftLegLength"]):
            LOGGER.logger.warning(
                "[pyCGM2-Anomaly] Leg lengths differed by more than 30%")
            errorState = True

        # self.anomaly["Output"] =
        self.anomaly["ErrorState"] = errorState
