"""CGM calibration and fitting of the trials of a *flow* user settings.

The CGM version and global options come from ``Global``, the anthropometric parameters from ``MP``,
each static trial (flat foot options, translators, IK weights) from a ``Calibration`` item and each
dynamic trial from its ``Fitting`` item, whose ``CalibrationID`` selects the calibration.
"""
import copy
from pathlib import Path

import pyCGM2
from pyCGM2 import enums
from pyCGM2.Tools import btkTools
from pyCGM2.Utils import files
from pyCGM2.Lib.CGM import cgm1, cgm1_1, cgm2_1, cgm2_4, cgm2_5
from pyCGM2.Lib.CGM.musculoskeletal import cgm2_2, cgm2_3
from pyCGM2.flow import settingsHandler

LOGGER = pyCGM2.LOGGER

# ModelVersion -> (lib, model settings file, family, extra fitting kwargs)
CGM_VERSIONS = {
    "CGM1.0": (cgm1, "CGM1-pyCGM2.settings", "cgm1", {}),
    "CGM1.1": (cgm1_1, "CGM1_1-pyCGM2.settings", "cgm1", {}),
    "CGM2.1": (cgm2_1, "CGM2_1-pyCGM2.settings", "hjc", {}),
    "CGM2.2": (cgm2_2, "CGM2_2-pyCGM2.settings", "ik", {}),
    "CGM2.3": (cgm2_3, "CGM2_3-pyCGM2.settings", "ik", {"muscleLength": True}),
    "CGM2.4": (cgm2_4, "CGM2_4-pyCGM2.settings", "ik", {}),
    "CGM2.5": (cgm2_5, "CGM2_5-pyCGM2.settings", "ik", {}),
}

MOMENT_PROJECTIONS = {
    "Distal": enums.MomentProjection.Distal,
    "Proximal": enums.MomentProjection.Proximal,
    "Global": enums.MomentProjection.Global,
    "JCS": enums.MomentProjection.JCS,
    "JSC": enums.MomentProjection.JCS,  # spelling of the flow settings template
}


def _empty(value):
    return value is None or (isinstance(value, str) and value.strip() in ("", "None"))


def _bool(value, default=False):
    if _empty(value):
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes")
    return bool(value)


def static_model_name(static_filename):
    """Model file name (without the ``-pyCGM2.model`` suffix) of a static trial."""
    return Path(static_filename).stem


class FlowCgmProcessing:
    """CGM calibration and fitting driven by a flow user settings.

    Args:
        settings (dict): flow user settings.
        data_path (str): folder of the c3d files to process (outputs are written in place).
    """

    def __init__(self, settings, data_path):
        self.userSettings = settings
        self.DATA_PATH = data_path

        glob = settings["Global"]
        self.modelVersion = glob.get("ModelVersion", "CGM1.0")
        if self.modelVersion not in CGM_VERSIONS:
            raise Exception(f"[pyCGM2] ModelVersion [{self.modelVersion}] not handled. "
                            f"Choice: {', '.join(CGM_VERSIONS)}")
        self.lib, modelSettingsFile, self.family, self.fittingKwargs = CGM_VERSIONS[self.modelVersion]
        self.modelSettings = files.loadModelSettings(data_path, modelSettingsFile)

        self.markerDiameter = float(glob.get("MarkerDiameter") or 14)
        self.pointSuffix = None if _empty(glob.get("PointSuffix")) else glob.get("PointSuffix")
        projection = glob.get("Moment Projection") or self.modelSettings["Fitting"]["Moment Projection"]
        if projection not in MOMENT_PROJECTIONS:
            raise Exception(f"[pyCGM2] Moment projection [{projection}] not recognised")
        self.momentProjection = MOMENT_PROJECTIONS[projection]
        self.ikFlag = _bool(glob.get("EnableIK"), default=True)
        self.ikAccuracy = float(glob.get("IkAccuracy") or 1e-8)

        self.required_mp, self.optional_mp = files.getMp(settings, resetFlag=False)
        self.models = {}

    # ---------------------------------------------------------------- helpers
    def _translators(self, userTranslators):
        """Default translators of the model, overloaded by the non-empty user translators."""
        translators = copy.deepcopy(self.modelSettings["Translators"])
        for key, value in (userTranslators or {}).items():
            if not _empty(value):
                translators[key] = value
        return translators

    def _weights(self, userWeights):
        """IK weights: user weights if defined, otherwise the ones of the model settings."""
        if userWeights:
            return copy.deepcopy(userWeights)
        return copy.deepcopy(self.modelSettings["Fitting"]["Weight"])

    # ------------------------------------------------------------ calibration
    def calibrate(self, calibration_id):
        """Calibrate the model on the static trial of a ``Calibration`` item.

        The calibrated static trial is written in place and the model saved as
        ``<static>-pyCGM2.model`` in the data folder.

        Args:
            calibration_id: ``ID`` of the ``Calibration`` item.

        Returns:
            Model: The calibrated model.
        """
        item = settingsHandler.get_calibration(self.userSettings, calibration_id)
        staticFilename = item["StaticTrial"]
        if _empty(staticFilename):
            raise Exception(f"[pyCGM2] No StaticTrial for the calibration [{calibration_id}]")

        LOGGER.logger.info(f"---- {self.modelVersion} calibration [ID {calibration_id}] - static [{staticFilename}] ----")

        translators = self._translators(item.get("Translators"))
        flags = (_bool(item.get("LeftFlatFoot")), _bool(item.get("RightFlatFoot")),
                 _bool(item.get("HeadFlat"), default=True), self.markerDiameter)
        mp = (self.required_mp, self.optional_mp)

        if self.family == "cgm1":
            model, acqStatic, anomaly = self.lib.calibrate(
                self.DATA_PATH, staticFilename, translators, *mp, *flags, self.pointSuffix)
        elif self.family == "hjc":
            model, acqStatic, anomaly = self.lib.calibrate(
                self.DATA_PATH, staticFilename, translators, *mp, *flags,
                self.modelSettings["Calibration"]["HJC"], self.pointSuffix)
        else:
            model, acqStatic, anomaly = self.lib.calibrate(
                self.DATA_PATH, staticFilename, translators, self._weights(item.get("Weight")), *mp,
                self.ikFlag, *flags, self.modelSettings["Calibration"]["HJC"], self.pointSuffix)

        btkTools.smartWriter(acqStatic, self.DATA_PATH + staticFilename)
        files.saveModel(model, self.DATA_PATH, static_model_name(staticFilename))
        self.models[str(calibration_id)] = model
        return model

    # ---------------------------------------------------------------- fitting
    def fit(self, filename):
        """Fit a dynamic trial with the model of its ``CalibrationID``.

        The model is calibrated first if not done yet. The fitted trial is written in place.

        Args:
            filename (str): trial filename of a ``Fitting`` item.

        Returns:
            btk.btkAcquisition: The fitted acquisition.
        """
        item = settingsHandler.get_fitting_trial(self.userSettings, filename)
        calibration_id = item.get("CalibrationID")
        if _empty(calibration_id):
            raise Exception(f"[pyCGM2] No CalibrationID for the fitting trial [{filename}]")

        model = self.models.get(str(calibration_id))
        if model is None:
            model = self.calibrate(calibration_id)

        calibration = settingsHandler.get_calibration(self.userSettings, calibration_id)
        translators = self._translators(item.get("Translators") or calibration.get("Translators"))
        mfpa = None if _empty(item.get("Mfpa")) else str(item.get("Mfpa"))

        model.mp_computed["LeftThighRotationOffset"] = self.optional_mp["LeftThighRotation"]
        model.mp_computed["RightThighRotationOffset"] = self.optional_mp["RightThighRotation"]

        LOGGER.logger.info(f"---- {self.modelVersion} fitting [{filename}] - calibration ID {calibration_id} "
                           f"(static [{calibration['StaticTrial']}]) - mfpa {mfpa} ----")

        if self.family in ("cgm1", "hjc"):
            acq, anomaly = self.lib.fitting(
                model, self.DATA_PATH, filename, translators, self.markerDiameter,
                self.pointSuffix, mfpa, self.momentProjection)
        else:
            weights = self._weights(item.get("Weight") or calibration.get("Weight"))
            acq, anomaly = self.lib.fitting(
                model, self.DATA_PATH, filename, translators, weights, self.ikFlag,
                self.markerDiameter, self.pointSuffix, mfpa, self.momentProjection,
                ikAccuracy=self.ikAccuracy, **self.fittingKwargs)

        btkTools.smartWriter(acq, self.DATA_PATH + filename)
        return acq
