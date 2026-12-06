# -*- coding: utf-8 -*-
"""OpenSim log of a pyCGM2 run, reported in the pyCGM2 log.

By default OpenSim appends its messages to ``opensim.log`` of the current folder, for ever.
:func:`opensim_log` writes them in a file of their own, reset at every run, then reports in the
pyCGM2 logger a summary and every distinct OpenSim warning and error (so they also reach the
handlers of the logger, e.g. the QTM Messages window).
"""
import os
import re
from collections import Counter
from contextlib import contextmanager

_LINE = re.compile(r"^\[[^\]]*\] \[(\w+)\] (.*)$")
# one file per output quantity (e.g. ..._MuscleAnalysis_TendonForce.sto): grouped in the report
_QUANTITY_FILE = re.compile(r"_[A-Za-z]+(\.(sto|mot))")
_GEOMETRY = re.compile(r"Couldn't find file '.*\.(vtp|obj|stl)'")  # display meshes only
MAX_REPORTED = 20


def read_opensim_log(path):
    """Messages of an OpenSim log file: list of (level, message), multi-line messages joined."""
    messages = []
    with open(path, encoding="utf-8", errors="replace") as file:
        for line in file:
            line = line.rstrip("\n")
            match = _LINE.match(line)
            if match:
                messages.append([match.group(1), match.group(2)])
            elif messages and line.strip():
                messages[-1][1] += "\n" + line
    return [tuple(m) for m in messages]


def report_opensim_log(path, logger):
    """Log a summary of the OpenSim log file and its distinct warnings and errors."""
    if not os.path.isfile(path):
        return
    messages = read_opensim_log(path)
    levels = Counter(level for level, _ in messages)
    if not messages:
        return
    logger.info(f"OpenSim: {levels['warning']} warning(s), {levels['error'] + levels['critical']} error(s) "
                f"- log: {os.path.basename(path)}")
    geometry = sum(1 for _, msg in messages if _GEOMETRY.search(msg))
    if geometry:
        logger.debug(f"OpenSim: {geometry} display geometry file(s) not found (display only)")

    distinct = Counter((level, _QUANTITY_FILE.sub(r"_*\1", msg)) for level, msg in messages
                       if level in ("warning", "error", "critical") and not _GEOMETRY.search(msg))
    for i, ((level, msg), count) in enumerate(distinct.items()):
        if i == MAX_REPORTED:
            logger.warning(f"OpenSim: {len(distinct) - MAX_REPORTED} other message(s) - see {os.path.basename(path)}")
            break
        text = f"OpenSim: {msg}" + (f" (x{count})" if count > 1 else "")
        (logger.warning if level == "warning" else logger.error)(text)


def _live_sink(opensim, live):
    """OpenSim log sink calling ``live(message)`` for every message (the level is not given)."""

    class _LiveSink(opensim.LogSink):
        def sinkImpl(self, msg):
            try:
                if not _GEOMETRY.search(msg):
                    live(msg)
            except Exception:  # never raise into OpenSim
                pass

        def flushImpl(self):
            pass

    return _LiveSink()


@contextmanager
def opensim_log(path, logger, live=None):
    """Write the OpenSim messages of the block in ``path`` (reset), then report them in ``logger``.

    Args:
        path: OpenSim log file of the run.
        logger: pyCGM2 logger receiving the report.
        live (callable, optional): called with every OpenSim message as it comes (e.g. inverse
            kinematics frame by frame), display geometry warnings excepted.
    """
    try:
        import opensim
    except ImportError:
        yield
        return
    if os.path.isfile(path):
        os.remove(path)  # the OpenSim file sink appends
    opensim.Logger.removeFileSink()
    opensim.Logger.addFileSink(str(path))
    sink = None
    if live is not None:
        sink = _live_sink(opensim, live)
        opensim.Logger.addSink(sink)
    try:
        yield
    finally:
        if sink is not None:
            opensim.Logger.removeSink(sink)
        opensim.Logger.removeFileSink()
        try:
            report_opensim_log(str(path), logger)
        except Exception as error:  # the report must never break the processing
            logger.warning(f"OpenSim log not read ({error})")
