# -*- coding: utf-8 -*-
"""pyCGM2 worker of the QTM menu.

QTM runs its scripts with its own embedded Python, which cannot import pyCGM2. The QTM
menu (``qtm-scripting/pycgm2-scripting.py``) therefore exports the opened measurement to
c3d and calls this module with the pyCGM2 interpreter::

    python -m pyCGM2.Apps.QtmApps.QtmMenu.qtmMenuWorker <action> --c3d <file.c3d> --out <result.json>

Actions: ``gapfill`` (kalman | gloersen), ``rigidfill``, ``events`` (zeni | oconnor | intellevent)
and ``overview --folder`` (processing state of all the c3d files). Each processing action is
recorded in the folder journal (:mod:`qtmJournal`).

The worker never reads session.xml: CGM calibration and fitting run through the QTM
Processing (project automation), which owns the session.xml.

The result json is the only channel back to QTM::

    {
      "status": "ok" | "error",
      "message": str,                       # shown in QTM
      "log": str,                           # log file path
      "anomaly": bool,
      "frequency": float,
      "trajectory_mode": "fill" | "replace",# fill = only frames missing in QTM
      "trajectories": {label: [[x, y, z] | null, ...]},  # one item per c3d frame
      "first_frame": int,                   # 1-based number of the first c3d frame
      "events": [{"label": str, "frame": int, "time": float}]  # absolute frame, time from capture start (s)
    }
"""
import argparse
import json
import traceback
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

import pyCGM2
from pyCGM2.Anomaly import anomalyDetectionProcedures, anomalyFilters
from pyCGM2.Apps.QtmApps.QtmMenu import qtmJournal, qtmOverview
from pyCGM2.Gap import gapFillingProcedures, gapFilters
from pyCGM2.Lib import eventDetector
from pyCGM2.Model.Models import singleBody
from pyCGM2.Tools import btkTools

LOGGER = pyCGM2.LOGGER

# the worker output is streamed to the QTM terminal: keep it to the pyCGM2 log lines
warnings.simplefilter("ignore", category=FutureWarning)
warnings.simplefilter("ignore", category=DeprecationWarning)

LOG_FILENAME = "pyCGM2-QTM-menu.log"

QTM_EVENT_LABELS = {("Foot Strike", "Left"): "Left Foot Strike",
                    ("Foot Off", "Left"): "Left Foot Off",
                    ("Foot Strike", "Right"): "Right Foot Strike",
                    ("Foot Off", "Right"): "Right Foot Off"}

# method: (display name, detector(acq, **kwargs) -> (acq, state))
EVENT_METHODS = {
    "zeni": ("Zeni", eventDetector.zeni),
    "oconnor": ("O'Connor", eventDetector.oconnor),
    "intellevent": ("IntellEvent", lambda acq, **kwargs: eventDetector.intellEvent(acq)),
}

GAP_PROCEDURES = {"kalman": gapFillingProcedures.Burke2016KalmanGapFillingProcedure,
                  "gloersen": gapFillingProcedures.Gloersen2016GapFillingProcedure}


# --------------------------------------------------------------------------- helpers
def _trajectory(acq, label: str) -> List[Optional[List[float]]]:
    """Return a point as a list of [x, y, z], None for occluded frames."""
    point = acq.GetPoint(label)
    values = point.GetValues()
    residuals = point.GetResiduals().ravel()
    out = []
    for xyz, res in zip(values, residuals):
        if res < 0 or not np.any(xyz):
            out.append(None)
        else:
            out.append([float(v) for v in xyz])
    return out


def _trajectories(acq, labels: Iterable[str]) -> Dict[str, list]:
    """Trajectories of the existing points, skipping points without any valid frame."""
    out = {}
    for label in labels:
        if btkTools.isPointExist(acq, label):
            samples = _trajectory(acq, label)
            if any(xyz is not None for xyz in samples):
                out[label] = samples
    return out


def _result(acq=None, **kwargs) -> Dict:
    out = {"status": "ok", "message": "", "anomaly": False,
           "trajectory_mode": "fill", "trajectories": {}, "events": []}
    if acq is not None:
        out["frequency"] = acq.GetPointFrequency()
        # 1-based number of the first c3d frame: QTM writes the start of the (cropped)
        # measurement range there, so sample i of a trajectory is QTM sample first_frame - 1 + i
        out["first_frame"] = acq.GetFirstFrame()
    out.update(kwargs)
    return out


# --------------------------------------------------------------------------- actions
def gapfill(args) -> Dict:
    """Fill gaps of all (or selected) markers with a pyCGM2 gap filling procedure."""
    acq = btkTools.smartReader(str(args.c3d))
    gff = gapFilters.GapFillingFilter(GAP_PROCEDURES[args.method](), acq)
    gff.fill(markers=args.markers or None)
    filled = gff.getFilledMarkers()
    LOGGER.logger.info(f"{args.method} gap filling - filled markers: {filled}")
    # the c3d mirrors what QTM receives (only missing frames are written), so a later
    # scan sees the remaining gaps without waiting for a new export from QTM
    btkTools.smartWriter(gff.getFilledAcq(), str(args.c3d))
    qtmJournal.record(args.c3d.parent, args.c3d.name, "gapfill",
                      {"method": args.method, "markers": list(filled)})
    return _result(gff.getFilledAcq(),
                   message=f"{args.method}: {len(filled)} marker(s) filled",
                   trajectories=_trajectories(gff.getFilledAcq(), filled))


def rigidfill(args) -> Dict:
    """Reconstruct a marker from 3 markers of the same rigid segment, calibrated on the static."""
    static = args.static
    acq_static = btkTools.smartReader(str(static))
    acq = btkTools.smartReader(str(args.c3d))

    tracking = args.tracking
    if len(tracking) != 3:
        raise ValueError("rigid gap filling needs exactly 3 tracking markers")
    for label in tracking + [args.target]:
        if not btkTools.isPointExist(acq_static, label):
            raise ValueError(f"{label} is missing in the static trial {Path(static).name}")

    body = singleBody.SingleBody([*tracking, tracking[0], args.target], tracking)
    body.calibrate(acq_static)
    body.fit(acq)
    values = np.array(body.getTrajectory(args.target), dtype=float)
    reconstructed = np.any(values != 0, axis=1)
    if btkTools.isPointExist(acq, args.target, ignorePhantom=False):
        # fill only the missing frames, as QTM will do ("fill" mode)
        point = acq.GetPoint(args.target)
        residuals = point.GetResiduals().ravel().copy()
        to_fill = (residuals < 0) & reconstructed
        merged = point.GetValues().copy()
        merged[to_fill] = values[to_fill]
        residuals[to_fill] = 0.0
        point.SetValues(merged)  # set in place: smartAppendPoint would duplicate a phantom point
        point.SetResiduals(residuals.reshape(-1, 1))
    else:
        to_fill = reconstructed
        btkTools.smartAppendPoint(acq, args.target, values,
                                  residuals=np.where(reconstructed, 0.0, -1.0))
    btkTools.smartWriter(acq, str(args.c3d))
    LOGGER.logger.info(f"rigid gap filling of {args.target} from {tracking}: {int(to_fill.sum())} frame(s)")
    qtmJournal.record(args.c3d.parent, args.c3d.name, "gapfill",
                      {"method": "rigid", "markers": [args.target], "tracking": list(tracking)})
    return _result(acq, message=f"{args.target} reconstructed from {', '.join(tracking)}",
                   trajectories=_trajectories(acq, [args.target]))


def events(args) -> Dict:
    """Detect gait events with a pyCGM2 event detector and check them."""
    acq = btkTools.smartReader(str(args.c3d))
    kwargs = {}
    if args.method in ("zeni", "oconnor"):  # kinematic methods: optional marker low-pass filter
        if args.fc:
            kwargs = dict(fc_lowPass_marker=args.fc, order_lowPass_marker=args.order)
        LOGGER.logger.info(f"marker filter: {f'low-pass {args.fc} Hz, order {args.order}' if args.fc else 'none'}")
    if args.method == "zeni":
        kwargs.update(footStrikeOffset=args.footStrikeOffset, footOffOffset=args.footOffOffset)

    LOGGER.logger.info(f"event detection: {EVENT_METHODS[args.method][0]}")
    acq.ClearEvents()
    acq, state = EVENT_METHODS[args.method][1](acq, **kwargs)
    if not state:
        LOGGER.logger.warning("the event detector returned a failure state")

    # btk event frames are absolute c3d frame numbers (1-based, cropping included),
    # QTM event times start at the first frame of the capture
    freq = acq.GetPointFrequency()
    LOGGER.logger.info(f"c3d first frame: {acq.GetFirstFrame()} ({freq} Hz)")
    out_events = []
    for (label, context), qtm_label in QTM_EVENT_LABELS.items():
        for frame in btkTools.smartGetEvents(acq, label, context):
            out_events.append({"label": qtm_label, "frame": frame, "time": (frame - 1) / freq})

    geap = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
    anomaly = anomalyFilters.AnomalyDetectionFilter(acq, args.c3d.name, geap).run()
    qtmJournal.record(args.c3d.parent, args.c3d.name, "events",
                      {"method": EVENT_METHODS[args.method][0], "count": len(out_events),
                       "anomaly": bool(anomaly["ErrorState"])})
    return _result(acq, events=out_events, anomaly=bool(anomaly["ErrorState"]),
                   message=f"{EVENT_METHODS[args.method][0]}: {len(out_events)} event(s) detected")


def overview(args) -> Dict:
    """Scan the c3d files of the folder: model outputs, gap filling, events."""
    rows = qtmOverview.scan(args.folder)
    page = qtmOverview.to_html(rows, args.folder)
    return _result(message=f"{len(rows)} c3d file(s) scanned",
                   table=qtmOverview.to_text(rows), html=str(page))


ACTIONS = {"gapfill": gapfill, "rigidfill": rigidfill, "events": events, "overview": overview}


# --------------------------------------------------------------------------- cli
def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="pyCGM2 worker of the QTM menu")
    sub = parser.add_subparsers(dest="action", required=True)

    def add(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--c3d", type=Path, required=True, help="c3d exported from QTM")
        p.add_argument("--out", type=Path, required=True, help="result json")
        p.add_argument("--debug", action="store_true")
        return p

    p = add("gapfill", "fill marker gaps")
    p.add_argument("--method", choices=list(GAP_PROCEDURES), default="kalman")
    p.add_argument("--markers", nargs="*", help="markers to fill (default: all)")

    p = add("rigidfill", "reconstruct a marker from 3 markers of its segment")
    p.add_argument("--target", required=True)
    p.add_argument("--tracking", nargs=3, required=True)
    p.add_argument("--static", type=Path, required=True, help="static c3d (segment calibration)")

    p = add("events", "gait event detection")
    p.add_argument("--method", choices=list(EVENT_METHODS), default="zeni")
    p.add_argument("--footStrikeOffset", type=int, default=0, help="Zeni: foot strike offset (frames)")
    p.add_argument("--footOffOffset", type=int, default=0, help="Zeni: foot off offset (frames)")
    p.add_argument("--fc", type=float, default=0.0,
                   help="Zeni/O'Connor: marker low-pass cut-off (Hz), 0 = no filter")
    p.add_argument("--order", type=int, default=4, help="Zeni/O'Connor: marker low-pass order")

    p = sub.add_parser("overview", help="table of the processing state of the c3d files of a folder")
    p.add_argument("--folder", type=Path, required=True, help="session folder")
    p.add_argument("--out", type=Path, required=True, help="result json")
    p.add_argument("--debug", action="store_true")
    return parser


def main(argv=None) -> int:
    args = get_parser().parse_args(argv)
    if getattr(args, "c3d", None) is not None:
        args.c3d = args.c3d.resolve()
        args.folder = args.c3d.parent
        target = args.c3d.name
    else:
        args.folder = args.folder.resolve()
        target = args.folder.name
    log = args.folder / LOG_FILENAME
    LOGGER.set_file_handler(str(log))
    LOGGER.setLevel("debug" if args.debug else "info")
    LOGGER.logger.info(f"------------ QTM menu - {args.action} - {target} ------------")

    LOGGER.logger.info(f"folder: {args.folder}")
    try:
        result = ACTIONS[args.action](args)
        LOGGER.logger.info(f"result: {result['message']}")
        if result["trajectories"]:
            LOGGER.logger.info(f"trajectories sent to QTM: {', '.join(result['trajectories'])}")
        if result["events"]:
            LOGGER.logger.info(f"events sent to QTM: {len(result['events'])}")
    except Exception as error:  # reported to QTM instead of a silent subprocess failure
        LOGGER.logger.error(traceback.format_exc())
        result = _result(status="error", message=f"{type(error).__name__}: {error}")
    result["log"] = str(log)

    args.out.write_text(json.dumps(result), encoding="utf-8")
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
