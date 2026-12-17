# -*- coding: utf-8 -*-
"""Export the normalised cycles of a *mek* data store to an Excel workbook.

Only the ``Normalize`` group of each condition is exported, with one sheet per
family of outputs (the groups between ``Normalize`` and the trial groups)::

    {session}/{analysis}/{condition}/Normalize/{family...}/{trial}/{label}/Cycle{i}

    Normalize/Kinematics/Angles/...  -> sheet "Kinematics-Angles"
    Normalize/EMG/rectify/...        -> sheet "EMG-rectify"

Each sheet has one row per cycle and component (axis)::

    Session | Analysis | Condition | Trial | Label | EventContext | Cycle | Axis |
    {dataset attributes...} | Frame0 ... Frame100

The attributes of each cycle dataset (e.g. ``footOff``) become columns.

No descriptive statistics are exported, and the spatio-temporal parameters are not
merged into the cycle sheets: they go in a separate ``SpatioTemporalParameters``
sheet (read from ``Preparation/SpatioTemporalParameters``), with one row per cycle.
Join both sheets on ``Session, Analysis, Condition, Trial, EventContext, Cycle``.

Example (from a ``{ipp}-storage.h5`` file, see :func:`pyCGM2.Lib.mek.export.exportNormalize`)::

    from pyCGM2.Lib.mek import export
    export.exportNormalize("019110886-storage.h5", "019110886-normalize.xlsx")
"""
import re
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd  # loaded before moveck (mekInit)

import pyCGM2
LOGGER = pyCGM2.LOGGER

from pyCGM2.Mek.mek import mekTools
from pyCGM2.Mek.mek.mekQuery import unwrap_scalar

CONDITION_COLUMNS = ["Session", "Analysis", "Condition"]
CYCLE_COLUMNS = ["Trial", "Label", "EventContext", "Cycle", "Axis"]
STP_COLUMNS = ["Trial", "EventContext", "Cycle"]
STP_SHEET = "SpatioTemporalParameters"
STP_PATH = "Preparation/SpatioTemporalParameters"

AXES = ["X", "Y", "Z"]
_CYCLE_NAME = re.compile(r"^Cycle(\d+)$")
_SHEET_FORBIDDEN = re.compile(r"[\[\]\:\*\?\/\\]")
_SHEET_MAX_LENGTH = 31


# ---------------------------------------------------------------- helpers

def framesHeader(nFrames: int) -> List[str]:
    """Return the frame column names (same convention as ``Processing.exporter``).

    Args:
        nFrames (int): Number of frames (101 for normalised cycles).
    """
    return ["Frame0"] + ["Frame{:03}".format(i) for i in range(1, nFrames)]


def eventContext(label: str) -> str:
    """Return the side (``Left``/``Right``) of a label, else ``""``.

    Recognises the OpenSim suffix (``soleus_l[MuscleLength]``) and the CGM prefix
    (``LKneeAngles``, ``LSOLEUS``).
    """
    base = label.split("[", 1)[0]
    if base.endswith("_l"):
        return "Left"
    if base.endswith("_r"):
        return "Right"
    if label[:1] == "L":
        return "Left"
    if label[:1] == "R":
        return "Right"
    return ""


def cycleIndex(setName: str) -> Optional[int]:
    """Return the index of a ``Cycle{i}`` dataset name, None if the name does not match."""
    match = _CYCLE_NAME.match(setName)
    return int(match.group(1)) if match else None


def sheetName(family: str, used: Optional[set] = None) -> str:
    """Build a valid Excel sheet name from a family path (``Kinematics/Angles``).

    Forbidden characters are replaced, the name is cut to 31 characters and made
    unique against ``used`` (which is updated).
    """
    name = _SHEET_FORBIDDEN.sub("-", family.strip("/")) or "Normalize"
    name = name[:_SHEET_MAX_LENGTH]
    if used is not None:
        base, i = name, 1
        while name in used:
            suffix = f"_{i}"
            name = base[:_SHEET_MAX_LENGTH - len(suffix)] + suffix
            i += 1
        used.add(name)
    return name


def attributeValue(value):
    """Convert an attribute value into a value an Excel cell can hold."""
    value = unwrap_scalar(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        return str(value.tolist())
    if isinstance(value, (list, tuple, dict)):
        return str(value)
    return value


def _attributeColumn(name: str, reserved: set) -> str:
    """Prefix an attribute name clashing with a base column."""
    return "attr_" + name if name in reserved else name


# ---------------------------------------------------------------- readers

def iterNormalizedCycles(normalizeGroup) -> Iterator[Tuple[str, str, str, int, np.ndarray, dict]]:
    """Iterate over the cycle datasets of a ``Normalize`` group.

    Args:
        normalizeGroup: moveck ``Normalize`` group of a condition.

    Yields:
        Tuple[str, str, str, int, np.ndarray, dict]: ``(family, trial, label, cycle, values, attributes)``
        where ``family`` is the path between ``Normalize`` and the trial (e.g. ``Kinematics/Angles``).
        Datasets out of the ``{family}/{trial}/{label}/Cycle{i}`` pattern are skipped (debug log).
    """
    for path, setObj in mekTools.iter_sets(normalizeGroup):
        parts = path.strip("/").split("/")
        cycle = cycleIndex(parts[-1])
        if len(parts) < 4 or cycle is None:
            LOGGER.logger.debug(f"[pyCGM2] mekExport - skipped dataset (unexpected path): {path}")
            continue
        family = "/".join(parts[:-3])
        trial, label = parts[-3], parts[-2]
        yield family, trial, label, cycle, np.asarray(setObj.read()), mekTools.mekAttributesToDict(setObj)


def cycleRows(trial: str, label: str, cycle: int, values: np.ndarray, attributes: dict) -> pd.DataFrame:
    """Build the rows of one cycle: one row per component, frames as columns.

    Args:
        trial (str): Trial (c3d) name.
        label (str): Output label (e.g. ``LKneeAngles``).
        cycle (int): Cycle index.
        values (np.ndarray): Cycle values, (frames,) or (frames, components).
        attributes (dict): Dataset attributes, added as columns.
    """
    values = values.reshape(values.shape[0], -1) if values.ndim > 1 else values.reshape(-1, 1)
    nFrames, nComponents = values.shape

    df = pd.DataFrame(values.T, columns=framesHeader(nFrames))
    df.insert(0, "Trial", trial)
    df.insert(1, "Label", label)
    df.insert(2, "EventContext", eventContext(label))
    df.insert(3, "Cycle", cycle)
    df.insert(4, "Axis", AXES[:nComponents] if nComponents <= len(AXES) else [str(i) for i in range(nComponents)])

    reserved = set(df.columns) | set(CONDITION_COLUMNS)
    for i, (name, value) in enumerate(attributes.items()):
        df.insert(5 + i, _attributeColumn(name, reserved), attributeValue(value))
    return df


def normalizedCycles(conditionGroup) -> Dict[str, pd.DataFrame]:
    """Build the cycle tables of the ``Normalize`` group of a condition.

    Args:
        conditionGroup: moveck condition group (the one holding ``Normalize``).

    Returns:
        Dict[str, pd.DataFrame]: tables keyed by family (e.g. ``Kinematics/Angles``), with the
        ``CYCLE_COLUMNS``, the attribute columns, then the frame columns. Rows are sorted by
        trial, label and cycle. Empty if the condition has no ``Normalize`` group.
    """
    if not conditionGroup.exists_group("Normalize"):
        return {}

    collections: Dict[str, List[pd.DataFrame]] = {}
    for family, trial, label, cycle, values, attributes in iterNormalizedCycles(conditionGroup.retrieve_group("Normalize")):
        collections.setdefault(family, []).append(cycleRows(trial, label, cycle, values, attributes))

    out = {}
    for family, dfs in collections.items():
        df = pd.concat(dfs, ignore_index=True)
        out[family] = _orderColumns(df.sort_values(["Trial", "Label", "Cycle"], kind="stable")
                                    .reset_index(drop=True))
    return out


def spatioTemporalParameters(conditionGroup) -> pd.DataFrame:
    """Build the spatio-temporal parameter table of a condition (one row per cycle).

    Reads ``Preparation/SpatioTemporalParameters/{trial}/{L|R}{parameter}/Cycle{i}``.

    Args:
        conditionGroup: moveck condition group.

    Returns:
        pd.DataFrame: ``Trial``, ``EventContext``, ``Cycle``, then one column per parameter
        (side prefix removed, e.g. ``cadence``). Empty if the group is missing.
    """
    if not conditionGroup.exists_group(STP_PATH):
        return pd.DataFrame(columns=STP_COLUMNS)

    records = []
    for path, setObj in mekTools.iter_sets(conditionGroup.retrieve_group(STP_PATH)):
        parts = path.strip("/").split("/")
        cycle = cycleIndex(parts[-1])
        if len(parts) != 3 or cycle is None:
            LOGGER.logger.debug(f"[pyCGM2] mekExport - skipped stp dataset (unexpected path): {path}")
            continue
        trial, label = parts[0], parts[1]
        context = eventContext(label)
        parameter = label[1:] if context else label
        value = np.asarray(setObj.read()).ravel()
        records.append({"Trial": trial, "EventContext": context, "Cycle": cycle,
                        "Parameter": parameter, "Value": value[0] if value.size == 1 else str(value.tolist())})

    if not records:
        return pd.DataFrame(columns=STP_COLUMNS)

    df = pd.DataFrame(records)
    parameters = list(dict.fromkeys(df["Parameter"]))  # order of the store
    wide = df.pivot_table(index=STP_COLUMNS, columns="Parameter", values="Value", aggfunc="first")
    wide = wide.reindex(columns=parameters).reset_index()
    wide.columns.name = None
    return wide.sort_values(["Trial", "EventContext", "Cycle"], kind="stable").reset_index(drop=True)


def _orderColumns(df: pd.DataFrame) -> pd.DataFrame:
    """Put identification columns first, then attributes, then frames."""
    ids = [c for c in CONDITION_COLUMNS + CYCLE_COLUMNS if c in df.columns]
    frames = [c for c in df.columns if c.startswith("Frame") and c[5:].isdigit()]
    others = [c for c in df.columns if c not in ids and c not in frames]
    return df[ids + others + frames]


# ---------------------------------------------------------------- filter

class XlsMekExportFilter(object):
    """Export the ``Normalize`` group of the conditions of a moveck data store to Excel.

    Conditions are gathered in the same sheets, identified by the ``Session``,
    ``Analysis`` and ``Condition`` columns.

    Args:
        root: moveck root group of the data store.
        spatioTemporal (bool): Add the ``SpatioTemporalParameters`` sheet.
    """

    def __init__(self, root, spatioTemporal: bool = True):
        self.m_root = root
        self.m_spatioTemporal = spatioTemporal

    def build(self, session: Optional[str] = None, analysisId: Optional[int] = None,
              conditions: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """Build the tables, keyed by sheet name.

        Args:
            session (str, optional): Keep only this session (e.g. ``"Session 1"``).
            analysisId (int, optional): Keep only ``Analysis {analysisId}``.
            conditions (List[str], optional): Keep only these conditions.

        Raises:
            ValueError: If ``session`` is not in the store.
        """
        available = self.m_root.list_group_children_name()
        if session is not None and session not in available:
            raise ValueError(f"[pyCGM2] - {session} not found. Available: {', '.join(sorted(available))}")

        families: Dict[str, List[pd.DataFrame]] = {}
        stps: List[pd.DataFrame] = []
        for sessionName, analysisName, conditionName, group in self._conditionGroups(session, analysisId, conditions):
            LOGGER.logger.info(f"[pyCGM2] mekExport: {sessionName} - {analysisName} - {conditionName}")
            ids = {"Session": sessionName, "Analysis": analysisName, "Condition": conditionName}
            for family, df in normalizedCycles(group).items():
                families.setdefault(family, []).append(_withIds(df, ids))
            if self.m_spatioTemporal:
                stp = spatioTemporalParameters(group)
                if not stp.empty:
                    stps.append(_withIds(stp, ids))

        sheets: Dict[str, pd.DataFrame] = {}
        used = {STP_SHEET}
        for family in sorted(families):
            sheets[sheetName(family, used)] = _orderColumns(pd.concat(families[family], ignore_index=True))
        if stps:
            sheets[STP_SHEET] = pd.concat(stps, ignore_index=True)

        if not sheets:
            LOGGER.logger.warning("[pyCGM2] mekExport - nothing to export")
        return sheets

    def export(self, outputFile: str, session: Optional[str] = None, analysisId: Optional[int] = None,
               conditions: Optional[List[str]] = None) -> Dict[str, pd.DataFrame]:
        """Write the workbook (see :meth:`build` for the arguments).

        Args:
            outputFile (str): Path of the ``.xlsx`` file.

        Returns:
            Dict[str, pd.DataFrame]: The exported tables, keyed by sheet name.
        """
        sheets = self.build(session=session, analysisId=analysisId, conditions=conditions)
        if not sheets:
            return sheets
        with pd.ExcelWriter(outputFile) as writer:
            for name, df in sheets.items():
                df.to_excel(writer, sheet_name=name, index=False)
        LOGGER.logger.info(f"[pyCGM2] mekExport - workbook written: {outputFile}")
        return sheets

    def _conditionGroups(self, session, analysisId, conditions):
        """Yield ``(session, analysis, condition, group)`` of the condition groups holding ``Normalize``."""
        for sessionName in sorted(self.m_root.list_group_children_name()):
            if session is not None and sessionName != session:
                continue
            sessionGroup = self.m_root.retrieve_group(sessionName)
            for analysisName in sorted(sessionGroup.list_group_children_name()):
                if analysisId is not None and analysisName != f"Analysis {analysisId}":
                    continue
                analysisGroup = sessionGroup.retrieve_group(analysisName)
                for conditionName in sorted(analysisGroup.list_group_children_name()):
                    if conditions and conditionName not in conditions:
                        continue
                    conditionGroup = analysisGroup.retrieve_group(conditionName)
                    if conditionGroup.exists_group("Normalize"):
                        yield sessionName, analysisName, conditionName, conditionGroup


def _withIds(df: pd.DataFrame, ids: dict) -> pd.DataFrame:
    """Return a copy of ``df`` with the condition columns inserted first."""
    df = df.copy()
    for i, (name, value) in enumerate(ids.items()):
        df.insert(i, name, value)
    return df
