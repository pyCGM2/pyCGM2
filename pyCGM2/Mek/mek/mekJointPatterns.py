"""
This module evaluates the joint-pattern rules (Excel files such as ``Nieuwenhuys2017``)
on the condition groups of a moveck data store (``{ipp}-storage.h5``).

It is the Mek port of ``pyCGM2.Processing.JointPatterns``. This first part holds the pure
helpers: the cycle phases, the frame limits of a ``CyclePeriod``, the methods applied to a
curve and the status of a value.

The phases the old module reads from ``Analysis.*Stats.pst`` come from the attributes of
each cycle (in % of the cycle):

- ``stancePhase`` = ``footOff``
- ``doubleStance1`` = ``controlateral_footOff``
- ``doubleStance2`` = ``footOff - controlateral_footStrike``
- ``simpleStance`` = ``controlateral_footStrike - controlateral_footOff``
- ``swingPhase`` = ``100 - footOff``

References:
    Nieuwenhuys, A.; Papageorgiou, E.; Desloovere, K.; Molenaers, G.; De Laet, T. (2017)
    Statistical Parametric Mapping to Identify Differences between Consensus-Based Joint
    Patterns during Gait in Children with Cerebral Palsy. PLoS ONE, 12(1): e0169834.
"""
from typing import Dict, List, Optional, Union

import numpy as np

import pyCGM2
LOGGER = pyCGM2.LOGGER

_CONTRALATERAL_PHASES = ("DS1", "SS", "eSS", "mSS", "lSS", "DS2")


def _attr(attrs: dict, name: str) -> float:
    """Return an attribute as float; a missing attribute reads as 0."""
    if name not in attrs:
        return 0.0
    return float(np.asarray(attrs[name]).reshape(-1)[0])


def cyclePhaseValues(attrs: dict) -> Dict[str, Union[float, bool]]:
    """Compute the phase values of a cycle from its attributes.

    Args:
        attrs (dict): cycle attributes (``footOff``, ``controlateral_footOff``,
            ``controlateral_footStrike``); a missing attribute reads as 0.

    Returns:
        dict: ``stancePhase``, ``doubleStance1``, ``doubleStance2``, ``simpleStance``,
        ``swingPhase`` (% of the cycle) and ``contralateralValid`` (bool).
    """
    fo = _attr(attrs, "footOff")
    cfo = _attr(attrs, "controlateral_footOff")
    cfs = _attr(attrs, "controlateral_footStrike")
    return {
        "stancePhase": fo,
        "doubleStance1": cfo,
        "doubleStance2": fo - cfs,
        "simpleStance": cfs - cfo,
        "swingPhase": 100.0 - fo,
        "contralateralValid": bool(0 < cfo < cfs < fo < 100),
    }


def phasesFromValues(stance: float, ds1: Optional[float], ds2: Optional[float],
                     ss: Optional[float], swing: float) -> Dict[str, List[int]]:
    """Compute the phase windows (formulas of ``analysisHandler.getPhases``, ``int()`` truncation).

    Args:
        stance (float): stance phase.
        ds1 (Optional[float]): first double stance; None when contralateral events are unknown.
        ds2 (Optional[float]): second double stance; None when contralateral events are unknown.
        ss (Optional[float]): simple stance; None when contralateral events are unknown.
        swing (float): swing phase.

    Returns:
        dict: windows ``[start, end]`` keyed ``ST, SW, DS1, SS, eSS, mSS, lSS, DS2, eSW, mSW, lSW``.
        The keys needing ``ds1``/``ds2``/``ss`` are absent when one of them is None.
    """
    phases: Dict[str, List[int]] = {}
    phases["ST"] = [0, int(stance)]
    phases["SW"] = [int(stance), 100]

    if ds1 is not None and ds2 is not None and ss is not None:
        phases["DS1"] = [0, int(ds1)]
        phases["SS"] = [int(ds1), int(stance - ds2)]
        phases["eSS"] = [int(ds1), int(ds1 + 1 / 3.0 * ss)]
        phases["mSS"] = [int(ds1 + 1 / 3.0 * ss), int(ds1 + 2 / 3.0 * ss)]
        phases["lSS"] = [int(ds1 + 2 / 3.0 * ss), int(stance - ds2)]
        phases["DS2"] = [int(stance - ds2), int(stance)]

    phases["eSW"] = [int(stance), int(stance + 1 / 3.0 * swing)]
    phases["mSW"] = [int(stance + 1 / 3.0 * swing), int(stance + 2 / 3.0 * swing)]
    phases["lSW"] = [int(stance + 2 / 3.0 * swing), 100]
    return phases


def frameLimits(cyclePeriod: str, phases: Dict[str, List[int]]) -> Optional[List[int]]:
    """Return the frame limits of a ``CyclePeriod``.

    Args:
        cyclePeriod (str): ``CYCLE``, a phase name, or a range ``a->b``.
        phases (dict): output of `phasesFromValues`.

    Returns:
        Optional[List[int]]: ``[0, 100]`` for ``CYCLE``; ``phases[p]`` for a phase;
        ``[phases[a][0], phases[b][1]]`` for ``a->b``; None when a phase is unknown or missing.
    """
    if cyclePeriod == "CYCLE":
        return [0, 100]
    if "->" in cyclePeriod:
        before, after = cyclePeriod.split("->", 1)
        if before in phases and after in phases:
            return [phases[before][0], phases[after][1]]
        return None
    if cyclePeriod in phases:
        return list(phases[cyclePeriod])
    return None


def applyMethod(values: np.ndarray, method: str, args, frame0: int):
    """Apply a rule method to a curve.

    Same methods as ``XlsJointPatternProcedure._applyMethod``, except ``threshold`` where
    the percentage is ``count / n * 100``.

    Args:
        values (np.ndarray): curve samples of the cycle period.
        method (str): method name.
        args: method argument (string of the rules file).
        frame0 (int): first frame of the cycle period.

    Returns:
        a number, ``"True"``/``"False"`` or ``"NA"``.
    """
    if method == "mean":
        val = np.mean(values)
    elif method == "range":
        val = np.abs(np.max(values) - np.min(values))
    elif method == "min":
        val = np.min(values)
    elif method == "max":
        val = np.max(values)
    elif method == "timing-find":
        arg = float(args)
        idx = np.argwhere(np.diff(np.sign(values - np.ones(len(values)) * arg)) != 0).reshape(-1)
        val = "NA" if idx.shape[0] == 0 else frame0 + idx[0]
    elif method == "threshold":
        a = str(args).split(",")
        thr = float(a[0])
        n = len(values)
        if a[1] == "greater":
            count = int(np.sum(np.asarray(values) > thr))
        elif a[1] == "lesser":
            count = int(np.sum(np.asarray(values) < thr))
        else:
            count = 0
        percentage = count / n * 100
        val = "True" if percentage >= float(a[2]) else "False"
    elif method == "getValue":
        val = values[int(args)]
    elif method == "timing-min":
        val = frame0 + np.argmin(values)
    elif method == "timing-max":
        val = frame0 + np.argmax(values)
    elif method == "slope":
        val = values[-1] - values[0]
    elif method == "peak":
        from pyCGM2.Signal.detect_peaks import detect_peaks  # lazy: pulls matplotlib
        a = str(args).split(",")
        indexes = detect_peaks(values, mph=float(a[0]), mpd=float(a[1]), show=False, valley=False)
        val = "True" if indexes.shape[0] > 0 else "False"
    else:
        val = "NA"
    return val


def applyStatus(value: float, limits: str, status: str) -> str:
    """Return the status of a value against ``"lo,hi"`` limits.

    ``value < lo`` gives the first status (lesser), ``lo <= value <= hi`` the second
    (within), ``value > hi`` the third (greater).

    Args:
        value (float): value.
        limits (str): ``"lo,hi"``.
        status (str): ``"lesser,within,greater"`` (strings of the rules file).
    """
    lim = limits.split(",")
    st = status.split(",")
    lo, hi = float(lim[0]), float(lim[1])
    if value < lo:
        return st[0]
    if value > hi:
        return st[2]
    return st[1]
