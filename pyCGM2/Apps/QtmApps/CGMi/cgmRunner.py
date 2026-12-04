# -*- coding: utf-8 -*-
"""CGM calibration and fitting of QTM trials, configured by the QTM session.xml.

Engine of :mod:`pyCGM2.Apps.QtmApps.CGMi.QPYCGM2_modelling` (QTM Processing): one registry
of the CGM versions instead of one branch per version, and every setting of a trial read
from its Measurement section (filters, force plate assignment, frame range, IK accuracy).
"""
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Dict, List, Optional, Tuple

import btk
import numpy as np

import pyCGM2
from pyCGM2 import enums
from pyCGM2.ForcePlates import forceplates
from pyCGM2.Tools import btkTools
from pyCGM2.Lib.CGM import cgm1, cgm1_1, cgm2_1, cgm2_4, cgm2_5, kneeCalibration
from pyCGM2.Lib.CGM.musculoskeletal import cgm2_2, cgm2_3
from pyCGM2.QTM import qtmTools
from pyCGM2.Utils import files, utils

LOGGER = pyCGM2.LOGGER

# one model per static trial: "<static name>-pyCGM2.model" in the session folder
MODEL_SUFFIX = "-pyCGM2.model"
MODEL_CGM_ATTRIBUTE = "qtmCgmModel"        # CGM version used at calibration
MODEL_STATIC_ATTRIBUTE = "qtmStaticFile"   # static trial of the calibration


def model_path(data_path: Path, static_filename: str) -> Path:
    """Model file of a static trial."""
    return Path(data_path) / (Path(static_filename).stem + MODEL_SUFFIX)


def find_models(data_path: Path):
    """Calibrated models of a session folder, sorted by name."""
    return sorted(Path(data_path).glob("*" + MODEL_SUFFIX))


@dataclass(frozen=True)
class CgmSpec:
    """How to call one CGM version.

    Attributes:
        lib: pyCGM2.Lib module exposing ``calibrate`` and ``fitting``.
        settings: model settings filename.
        translators: translators filename.
        ikw: IK weight filename, None for the non-IK models.
        family: "cgm1" (CGM1.x), "hjc" (CGM2.1) or "ik" (CGM2.2 and later).
        knee_calibration: run the functional knee calibration after the static calibration.
        fitting_kwargs: extra keyword arguments of the fitting call.
    """
    lib: ModuleType
    settings: str
    translators: str
    ikw: Optional[str]
    family: str
    knee_calibration: bool = False
    fitting_kwargs: Tuple[Tuple[str, object], ...] = ()


CGM_SPECS: Dict[str, CgmSpec] = {
    "CGM1.0": CgmSpec(cgm1, "CGM1-pyCGM2.settings", "CGM1.translators", None, "cgm1"),
    "CGM1.1": CgmSpec(cgm1_1, "CGM1_1-pyCGM2.settings", "CGM1_1.translators", None, "cgm1"),
    "CGM2.1-HJC": CgmSpec(cgm2_1, "CGM2_1-pyCGM2.settings", "CGM2_1.translators", None, "hjc"),
    "CGM2.2-IK": CgmSpec(cgm2_2, "CGM2_2-pyCGM2.settings", "CGM2_2.translators", "CGM2_2.ikw", "ik"),
    "CGM2.3-skinClusters": CgmSpec(cgm2_3, "CGM2_3-pyCGM2.settings", "CGM2_3.translators", "CGM2_3.ikw", "ik",
                                   fitting_kwargs=(("muscleLength", True),)),
    "CGM2.4-ForeFoot": CgmSpec(cgm2_4, "CGM2_4-pyCGM2.settings", "CGM2_4.translators", "CGM2_4.ikw", "ik"),
    "CGM2.5-UpperLimb": CgmSpec(cgm2_5, "CGM2_5-pyCGM2.settings", "CGM2_5.translators", "CGM2_5.ikw", "ik"),
    "CGM2.6-Knee Calibration": CgmSpec(cgm2_5, "CGM2_5-pyCGM2.settings", "CGM2_5.translators", "CGM2_5.ikw", "ik",
                                       knee_calibration=True),
}

MOMENT_PROJECTIONS = {
    "Distal": enums.MomentProjection.Distal,
    "Proximal": enums.MomentProjection.Proximal,
    "Global": enums.MomentProjection.Global,
    "JCS": enums.MomentProjection.JCS,
}

# positional arguments after (model, DATA_PATH, filename, translators, side):
# beginFrame, endFrame (+ jointRange for calibration2Dof)
KNEE_METHODS: Dict[str, Tuple[Callable, tuple]] = {
    "Calibration2Dof": (kneeCalibration.calibration2Dof, (None, None, None)),
    "SARA": (kneeCalibration.sara, (None, None)),
}


def _text_or_none(node) -> Optional[str]:
    if node is None or node.text is None or node.text.strip() == "":
        return None
    return node.text.strip()


def _number(measurement, tag: str, cast, default=None, warn: bool = False):
    """Numeric field of a Measurement section; ``default`` if absent or empty.

    QTM writes numbers as "4.000000000", hence the float conversion before ``cast``.
    """
    text = _text_or_none(measurement.find(tag))
    if text is None:
        if warn:
            LOGGER.logger.warning(f"session.xml: {tag} missing for "
                                  f"[{measurement.attrs.get('Filename')}] - default {default} used")
        return default
    return cast(float(text))


def _filter_text(fc: float, order: int) -> str:
    return f"low-pass {fc:g} Hz, order {order}" if fc else "none"


FOOT_NAMES = {"L": "Left", "R": "Right", "X": "not used"}


def force_plate_outputs(acq, xml_values: List[str], mfpa: str, model=None) -> List[Dict]:
    """Per force plate of a fitted acquisition: session.xml value, foot retained, peak vertical force.

    The foot retained is the pyCGM2 assignment (automatic detection corrected by ``mfpa``),
    i.e. the one used for the inverse dynamics.

    Returns:
        List[Dict]: ``[{"plate", "xml", "foot", "fz_max", "fz_max_bw"}, ...]`` (empty without force plate).
    """
    if not btkTools.checkForcePlateExist(acq):
        return []
    try:
        mapped = forceplates.matchingFootSideOnForceplate(acq, mfpa=mfpa)
    except Exception as error:  # e.g. missing heel/toe markers: report the forces anyway
        LOGGER.logger.warning(f"force plate assignment not recomputed: {error}")
        mapped = ""

    pfe = btk.btkForcePlatformsExtractor()
    grwf = btk.btkGroundReactionWrenchFilter()
    pfe.SetInput(acq)
    grwf.SetInput(pfe.GetOutput())
    grwc = grwf.GetOutput()
    grwc.Update()

    bodymass = None
    if model is not None and getattr(model, "mp", None):
        bodymass = model.mp.get("Bodymass")

    outputs = []
    for i in range(grwc.GetItemNumber()):
        fz_max = float(np.nanmax(np.abs(grwc.GetItem(i).GetForce().GetValues()[:, 2])))
        letter = mapped[i] if i < len(mapped) else "?"
        out = {"plate": i + 1,
               "xml": xml_values[i] if i < len(xml_values) else "",
               "foot": FOOT_NAMES.get(letter, letter),
               "fz_max": round(fz_max, 1),
               "fz_max_bw": round(100 * fz_max / (bodymass * 9.81), 1) if bodymass and bodymass > 1 else None}
        outputs.append(out)
        bw = f" ({out['fz_max_bw']} %BW)" if out["fz_max_bw"] is not None else ""
        LOGGER.logger.info(f"  force plate {i + 1}      : {out['xml'] or '?'} -> {out['foot']}, "
                           f"Fz max {out['fz_max']} N{bw}")
    return outputs


class QtmCgmSession:
    """CGM configuration of a QTM session folder, read from its session.xml.

    Args:
        data_path: session folder (contains session.xml and the exported c3d files).
        session_filename: name of the session file.
    """

    def __init__(self, data_path: Path, session_filename: str = "session.xml"):
        self.data_path = Path(data_path)
        self.DATA_PATH = str(self.data_path) + "\\"
        if not (self.data_path / session_filename).is_file():
            raise FileNotFoundError(
                f"{session_filename} not found in {self.data_path}. "
                "Run the QTM project automation once to create it.")
        self.xml = files.readXml(self.DATA_PATH, session_filename)

        model_name = self.xml.Subsession.CGM2_Model.text
        if "CGM2.6" in model_name:
            model_name = "CGM2.6-Knee Calibration"
        self._configure(model_name)

        self.required_mp, self.optional_mp = qtmTools.SubjectMp(self.xml)
        self.left_flat_foot = utils.toBool(self.xml.Left_foot_normalised_to_static_trial.text)
        self.right_flat_foot = utils.toBool(self.xml.Right_foot_normalised_to_static_trial.text)
        self.head_flat = utils.toBool(self.xml.Head_normalised_to_static_trial.text)
        self.marker_diameter = float(self.xml.Marker_diameter.text) * 1000.0
        self.point_suffix = None
        self.anomaly_exception = False

    def _configure(self, model_name: str):
        """Select the CGM version and load its settings, translators and IK weights."""
        if model_name not in CGM_SPECS:
            raise ValueError(f"Unknown CGM model: {model_name}")
        self.model_name = model_name
        self.spec = CGM_SPECS[model_name]

        self.settings = files.loadModelSettings(self.DATA_PATH, self.spec.settings)
        self.translators = (files.getTranslators(self.DATA_PATH, self.spec.translators)
                            or self.settings["Translators"])
        if self.spec.ikw is not None:
            self.weights = files.getIKweightSet(self.DATA_PATH, self.spec.ikw) or self.settings
        else:
            self.weights = None

    # ------------------------------------------------------------------ helpers
    def find_measurement(self, c3d_filename: str):
        """Return the session.xml Measurement section of a trial, or None.

        The match is done on the file stem, so the .qtm and .c3d names are equivalent.
        """
        stem = Path(c3d_filename).stem
        for measurement in self.xml.find_all("Measurement"):
            if Path(measurement.attrs["Filename"]).stem == stem:
                return measurement
        return None

    def _moment_projection(self):
        text = self.xml.Moment_Projection.text
        if text == "Default":
            text = self.settings["Fitting"]["Moment Projection"]
        return MOMENT_PROJECTIONS[text]

    # -------------------------------------------------------------- calibration
    def calibrate(self, static_filename: str):
        """Calibrate the model on the static trial (and the knee trials for CGM2.6).

        Args:
            static_filename: c3d filename of the static trial, in the session folder.

        Returns:
            Tuple[Model, btk.btkAcquisition, bool]: model, static acquisition, anomaly flag.
        """
        spec = self.spec
        LOGGER.logger.info(f"---- {self.model_name} calibration - static [{static_filename}] ----")
        # the static is averaged over its frames: pyCGM2 applies no marker filter and
        # uses no force plate at calibration (session.xml has no such field for it)
        LOGGER.logger.info(f"  marker diameter {self.marker_diameter:g} mm | flat foot L/R "
                           f"{self.left_flat_foot}/{self.right_flat_foot} | head flat {self.head_flat}")

        common_mp = (self.required_mp, self.optional_mp)
        flags = (self.left_flat_foot, self.right_flat_foot, self.head_flat, self.marker_diameter)

        if spec.family == "cgm1":
            model, acq_static, anomaly = spec.lib.calibrate(
                self.DATA_PATH, static_filename, self.translators, *common_mp, *flags,
                self.point_suffix, anomalyException=self.anomaly_exception)
        elif spec.family == "hjc":
            model, acq_static, anomaly = spec.lib.calibrate(
                self.DATA_PATH, static_filename, self.translators, *common_mp, *flags,
                self.settings["Calibration"]["HJC"], self.point_suffix,
                anomalyException=self.anomaly_exception)
        else:
            model, acq_static, anomaly = spec.lib.calibrate(
                self.DATA_PATH, static_filename, self.translators, self.weights, *common_mp,
                False, *flags, self.settings["Calibration"]["HJC"], self.point_suffix,
                anomalyException=self.anomaly_exception)

        if spec.knee_calibration:
            model = self._knee_calibration(model)

        # the fitting must use the CGM version of the calibration, whatever session.xml says then
        setattr(model, MODEL_CGM_ATTRIBUTE, self.model_name)
        setattr(model, MODEL_STATIC_ATTRIBUTE, static_filename)
        files.saveModel(model, self.DATA_PATH, Path(static_filename).stem)
        LOGGER.logger.info(f"model saved in {model_path(self.data_path, static_filename)}")
        return model, acq_static, anomaly

    def _knee_calibration(self, model):
        for side in ("Left", "Right"):
            measurement = qtmTools.findKneeCalibration(self.xml, side)
            if measurement is None:
                continue
            method = qtmTools.getKneeFunctionCalibMethod(measurement)
            if method not in KNEE_METHODS:
                LOGGER.logger.warning(f"{side} knee: unknown calibration method [{method}] - skipped")
                continue
            filename = qtmTools.getFilename(measurement)
            function, frame_args = KNEE_METHODS[method]
            fc = _number(measurement, "Marker_lowpass_filter_frequency", float, 0.0, warn=True)
            order = _number(measurement, "Marker_lowpass_filter_order", int, 4)
            LOGGER.logger.info(f"{side} knee [{filename}] - {method} - marker filter: {_filter_text(fc, order)}")
            model, _, _ = function(
                model, self.DATA_PATH, filename, self.translators, side, *frame_args,
                fc_lowPass_marker=fc, order_lowPass_marker=order)
            LOGGER.logger.info(f"{side} knee functional calibration ({method}) ----> done")
        return model

    # ------------------------------------------------------------------ fitting
    def load_model(self, path: Optional[Path] = None):
        """Load a model saved by :meth:`calibrate`.

        Args:
            path: model file. If None, the single ``*-pyCGM2.model`` of the session folder.

        Raises:
            ValueError: no model, or several models and no path given.
        """
        if path is None:
            models = find_models(self.data_path)
            if not models:
                raise ValueError("No calibrated model in the session folder: run CGM calibration first")
            if len(models) > 1:
                raise ValueError("Several calibrated models, choose one: "
                                 + ", ".join(m.name for m in models))
            path = models[0]
        path = Path(path)
        model = files.loadModel(str(path.parent) + "\\", path.name[:-len(MODEL_SUFFIX)])
        LOGGER.logger.info(f"model: {path.name} (static: {getattr(model, MODEL_STATIC_ATTRIBUTE, '?')}, "
                           f"{getattr(model, MODEL_CGM_ATTRIBUTE, '?')})")
        return model

    def fit(self, model, filename: str):
        """Fit the calibrated model on a dynamic trial.

        Filters, force plate assignment, frame range and IK accuracy come from the
        trial's Measurement section of the session.xml.

        Args:
            model: calibrated model.
            filename: c3d filename of the trial, in the session folder.

        Returns:
            Tuple[btk.btkAcquisition, bool]: fitted acquisition, anomaly flag.
        """
        calibrated_cgm = getattr(model, MODEL_CGM_ATTRIBUTE, None)
        if calibrated_cgm is not None and calibrated_cgm != self.model_name:
            LOGGER.logger.warning(f"session.xml says {self.model_name} but the model was calibrated "
                                  f"with {calibrated_cgm}: fitting with {calibrated_cgm}")
            self._configure(calibrated_cgm)
        spec = self.spec
        measurement = self.find_measurement(filename)
        if measurement is None:
            raise ValueError(f"{filename} is not referenced in session.xml")

        LOGGER.logger.info(f"---- {self.model_name} fitting - [{filename}] ----")

        first = _number(measurement, "First_frame_to_process", int)
        last = _number(measurement, "Last_frame_to_process", int)
        # a missing cut-off frequency is passed as 0: no filtering in pyCGM2
        fc_marker = _number(measurement, "Marker_lowpass_filter_frequency", float, 0.0, warn=True)
        order_marker = _number(measurement, "Marker_lowpass_filter_order", int, 4)
        fc_fp = _number(measurement, "Forceplate_lowpass_filter_frequency", float, 0.0, warn=True)
        order_fp = _number(measurement, "Forceplate_lowpass_filter_order", int, 4)
        kwargs = dict(
            fc_lowPass_marker=fc_marker,
            order_lowPass_marker=order_marker,
            fc_lowPass_forcePlate=fc_fp,
            order_lowPass_forcePlate=order_fp,
            anomalyException=self.anomaly_exception,
            frameInit=first,
            frameEnd=last,
        )
        mfpa = qtmTools.getForcePlateAssigment(measurement)
        projection = self._moment_projection()

        plates = [(measurement.find(f"Forceplate{i}").text or "").strip()
                  for i in range(1, len(mfpa) + 1) if measurement.find(f"Forceplate{i}") is not None]
        LOGGER.logger.info("session.xml parameters of the fitting:")
        LOGGER.logger.info(f"  marker filter      : {_filter_text(fc_marker, order_marker)}")
        LOGGER.logger.info(f"  force plate filter : {_filter_text(fc_fp, order_fp)}")
        LOGGER.logger.info(f"  force plates       : {', '.join(plates) or 'not set'} -> [{mfpa}] "
                           "(A auto, L left, R right, X not used)")
        LOGGER.logger.info(f"  frames             : {first or 'first'} -> {last or 'last'}")
        LOGGER.logger.info(f"  moment projection  : {projection.name if hasattr(projection, 'name') else projection}")

        if spec.family in ("cgm1", "hjc"):
            acq, anomaly = spec.lib.fitting(
                model, self.DATA_PATH, filename, self.translators, self.marker_diameter,
                self.point_suffix, mfpa, projection, **kwargs)
        else:
            kwargs["ikAccuracy"] = _number(measurement, "IkAccuracy", float, 1e-8, warn=True)
            LOGGER.logger.info(f"  IK accuracy        : {kwargs['ikAccuracy']}")
            kwargs.update(dict(spec.fitting_kwargs))
            acq, anomaly = spec.lib.fitting(
                model, self.DATA_PATH, filename, self.translators, self.weights, True,
                self.marker_diameter, self.point_suffix, mfpa, projection, **kwargs)

        self.fit_report = {
            "marker_filter": _filter_text(fc_marker, order_marker),
            "forceplate_filter": _filter_text(fc_fp, order_fp),
            "frames": [first, last],
            "projection": projection.name if hasattr(projection, "name") else str(projection),
            "forceplates": force_plate_outputs(acq, plates, mfpa, model),
        }
        return acq, anomaly
