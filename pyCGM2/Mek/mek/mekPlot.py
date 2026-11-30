"""Plot procedures and filter for *mek* data stores.

A plot is described by a **layout** (see the ``.layouts`` files in
``pyCGM2/Mek/layout``): a grid of axes, each axis drawing one or several
curves. A **procedure** knows how to read the data store and draw the layout;
the :class:`mekPlotFilter` runs the procedure.

Layout keys::

    myLayout:
      rows: 5
      cols: 3
      sup_title: Time-normalized Lower Limb Kinematics
      dataGroup: Normalize/Kinematics/Angles   # relative to the condition group
      plots:
        - title: Hip Flexion
          position: [1, 0]
          ylabel: Deg
          ylim: [-20, 70]                      # "-inf"/"inf" or null = automatic
          dataGroup: ...                       # optional, overrides the layout one
          curves:
            - data: LHipAngles.0               # <label>.<component>
              legendLabel: Left
              eventContext: Left               # Left (red) or Right (blue)
              dataGroup: ...                   # optional, overrides the plot one

Normalized cycles are read from
``<condition group>/<dataGroup>/<trial>/<label>/Cycle<i>``: only datasets
exactly at that depth are gathered, so ``Normalize/EMG/rectify`` does not pick
up the cycles of ``Normalize/EMG/rectify/Envelop``.

Example (one session, or several sessions compared)::

    layout = mekPlot.loadLayout("normalizedKinematics.layouts", "lowerLimbKinematics")

    proc = mekPlot.mekPlotNormalizedLayoutProcedure(layout)
    proc.setData([groupSession1, groupSession2], legends=["S1", "S2"])
    mekPlot.mekPlotFilter(proc).run()
"""
import copy
import os

import numpy as np
import matplotlib.pyplot as plt

import pyCGM2
from pyCGM2 import Cycles
from pyCGM2.EMG import normalActivation
from pyCGM2.Mek.mek.mekQuery import MekQuery, unwrap_scalar
from pyCGM2.Utils import files

LOGGER = pyCGM2.LOGGER

LAYOUT_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "layout") + os.sep

CONTEXT_COLORS = {"Left": "red", "Right": "blue"}
CONTEXT_COLORMAPS = {"Left": plt.cm.Reds, "Right": plt.cm.Blues}
DEFAULT_COLOR = "black"


# ---------------------------------------------------------------------------- helpers

def loadLayout(filename, name=None, path=None):
    """Load a layout file.

    Args:
        filename (str): Layout file (e.g. ``"normalizedKinematics.layouts"``).
        name (str, optional): Layout to return (e.g. ``"lowerLimbKinematics"``).
            If None, the whole file content is returned.
        path (str, optional): Folder of the file. Defaults to ``pyCGM2/Mek/layout``.

    Returns:
        dict: A deep copy of the layout (it can be modified freely).
    """
    content = files.openFile(path if path is not None else LAYOUT_PATH, filename)
    if content is None:
        raise FileNotFoundError(f"layout file [{filename}] not found")
    if name is None:
        return copy.deepcopy(content)
    if name not in content:
        raise KeyError(f"layout [{name}] not found in [{filename}]. Available: {list(content.keys())}")
    return copy.deepcopy(content[name])


def fillEmgLayout(layout, userSettings, conditionId):
    """Fill an EMG layout (``EMG1_16``, ``EMG1_10``...) from the flow user settings.

    Each configured muscle is assigned to a plot, in the order of the EMG
    channels. Plots beyond the number of muscles are removed.

    Args:
        layout (dict): EMG layout (modified in place and returned).
        userSettings (dict): flow user settings (e.g. read with ``mekLib.readYamlAttribute``).
        conditionId (str): Condition identifier (e.g. ``"Condition1"``).

    Returns:
        dict: The filled layout.
    """
    from pyCGM2.flow import settingsHandler

    labels, muscles, contexts, normalActivities = settingsHandler.get_emg_configuration(userSettings, conditionId)
    emgs = [(muscle, context, normal)
            for muscle, context, normal in zip(muscles, contexts, normalActivities)
            if muscle not in (None, "None") and context in ("Left", "Right")]

    plots = layout["plots"]
    if len(emgs) > len(plots):
        LOGGER.logger.warning(f"[pyCGM2] {len(emgs)} muscles but only {len(plots)} plots in the layout. "
                              f"Muscles {[m for m, c, n in emgs[len(plots):]]} are not plotted")

    for plotCfg, (muscle, context, normal) in zip(plots, emgs):
        plotCfg["title"] = f"{context[0]}{muscle}"
        plotCfg["normalActivation"] = None if normal in (None, "None", "NA") else normal
        plotCfg["curves"] = [{"data": f"{context[0]}{muscle}",
                              "legendLabel": context,
                              "eventContext": context}]
    layout["plots"] = plots[:len(emgs)]
    return layout


def _parseData(dataLabel):
    """Split ``"LHipAngles.0"`` into ``("LHipAngles", 0)``."""
    if "." in dataLabel:
        label, axis = dataLabel.rsplit(".", 1)
        return label, int(axis)
    return dataLabel, 0


def _parseLimit(value):
    """Convert a layout limit (``"-inf"``, ``"inf"``, ``None`` or a number) to a number or None."""
    if value is None:
        return None
    if isinstance(value, str):
        return None if value.strip().lower() in ("-inf", "inf", "+inf", "auto", "") else float(value)
    value = float(value)
    return None if np.isinf(value) else value


def gatherNormalizedCycles(conditionGroup, dataGroup, label):
    """Gather the normalized cycles of a label.

    Args:
        conditionGroup: moveck group of a condition (e.g. ``Session 1/Analysis 1/Condition1``).
        dataGroup (str): Sub-group holding the trials (e.g. ``"Normalize/Kinematics/Angles"``).
        label (str): Variable label (e.g. ``"LHipAngles"``).

    Returns:
        Tuple[np.ndarray, List[dict]] or Tuple[None, list]: Cycle values
        (cycles x frames x components) and the cycle attributes
        (``footOff``, ``controlateral_footOff``, ``controlateral_footStrike``),
        or ``(None, [])`` if no cycle is found.
    """
    try:
        query = MekQuery(conditionGroup).under(dataGroup).sets().depth(min=3, max=3)
        nodes = [node for node in query
                 if node.name.startswith("Cycle") and node.parent_path.rsplit("/", 1)[-1] == label]
    except KeyError:
        return None, []

    if not nodes:
        return None, []

    values = []
    attrs = []
    for node in nodes:
        array = np.asarray(node.read(), dtype=float)
        if array.ndim == 1:
            array = array[:, np.newaxis]
        values.append(array)
        attrs.append({k: unwrap_scalar(v) for k, v in node.attributes.items()})

    nframes = {v.shape[0] for v in values}
    if len(nframes) > 1:
        LOGGER.logger.warning(f"[pyCGM2] cycles of [{label}] have different lengths {nframes}. Cycles not plotted")
        return None, []

    return np.stack(values, axis=0), attrs


def _eventArray(attrs, key):
    """Values of a cycle event attribute (e.g. ``footOff``) over the cycles.

    Cycles without the attribute, or with an empty / non-numeric / NaN value, are
    skipped, so an empty array is returned when the event is missing from the h5
    file: the curves are then plotted without the event lines.
    """
    values = []
    for a in attrs:
        value = a.get(key)
        if value is None:
            continue
        try:
            value = np.asarray(value, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if value.size == 1 and np.isfinite(value[0]):
            values.append(float(value[0]))
    return np.array(values, dtype=float)


# ---------------------------------------------------------------------------- procedures

class AbstractMekPlotProcedure(object):
    """Abstract class of *mek* plot procedures.

    Args:
        layout (dict): Layout of the figure.
        figsize (tuple, optional): Figure size in inches. Defaults to A4 portrait.
    """

    def __init__(self, layout=None, figsize=(8.27, 11.69)):
        self.m_layout = copy.deepcopy(layout)
        self.m_figsize = figsize
        self.m_fig = None
        self.m_axes = None

    # --------------------------------------------------------------- layout tools
    def filterEventContext(self, eventContext=None):
        """Keep only the curves of an event context.

        Args:
            eventContext (str, optional): ``"Left"`` or ``"Right"``. None keeps all the curves.
        """
        if eventContext not in ("Left", "Right"):
            return
        for plotCfg in self.m_layout.get("plots", []):
            plotCfg["curves"] = [c for c in plotCfg.get("curves", []) or []
                                 if c.get("eventContext") in (eventContext, None)]

    def _createFigure(self):
        rows = self.m_layout["rows"]
        cols = self.m_layout["cols"]
        self.m_fig, axes = plt.subplots(rows, cols, figsize=self.m_figsize, dpi=100,
                                        facecolor="white", squeeze=False)
        self.m_axes = axes
        self.m_fig.suptitle(self.m_layout.get("sup_title", ""), fontsize=14)

        for ax in axes.flat:
            ax.tick_params(axis="both", which="major", labelsize=6)
            ax.set_visible(False)  # shown when a plot uses it

    def _axis(self, plotCfg):
        row, col = plotCfg["position"]
        rows, cols = self.m_axes.shape
        if not (0 <= row < rows and 0 <= col < cols):
            raise ValueError(f"plot [{plotCfg.get('title')}]: position {plotCfg['position']} "
                             f"outside the {rows}x{cols} grid")
        ax = self.m_axes[row][col]
        ax.set_visible(True)
        return ax

    def _dataGroup(self, plotCfg, curve):
        dataGroup = curve.get("dataGroup") or plotCfg.get("dataGroup") or self.m_layout.get("dataGroup")
        if dataGroup is None:
            raise ValueError(f"plot [{plotCfg.get('title')}]: no dataGroup in the layout, plot or curve")
        return dataGroup

    def _decorateAxis(self, ax, plotCfg):
        ax.set_title(plotCfg.get("title", ""), size=8)
        ax.set_ylabel(plotCfg.get("ylabel") or "", size=8)
        ylim = plotCfg.get("ylim")
        if ylim is not None:
            ax.set_ylim(bottom=_parseLimit(ylim[0]), top=_parseLimit(ylim[1]))

    def _finalize(self):
        rows = self.m_axes.shape[0]
        for ax in self.m_axes.flat:
            if ax.get_visible() and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=6, loc="upper right")
                break
        plt.tight_layout(rect=(0, 0, 1, 0.97))

    def plot(self):
        """Build the figure.

        Returns:
            matplotlib.figure.Figure: The figure.
        """
        raise NotImplementedError


class mekPlotNormalizedLayoutProcedure(AbstractMekPlotProcedure):
    """Plot time-normalized cycles of one or several condition groups according to a layout.

    With one group, curves are coloured by event context (Left red, Right blue).
    With several groups (e.g. sessions to compare), each group gets a shade of
    the context colour and the legend shows ``<legendLabel> - <group legend>``.

    Args:
        layout (dict): Layout of the figure.
        consistency (bool, optional): Plot every cycle instead of mean +/- std. Defaults to False.
        figsize (tuple, optional): Figure size in inches.
    """

    def __init__(self, layout=None, consistency=False, figsize=(8.27, 11.69)):
        super(mekPlotNormalizedLayoutProcedure, self).__init__(layout, figsize=figsize)
        self.m_consistency = consistency
        self.m_groups = []
        self.m_legends = None
        self.m_xlabel = "Cycle (%)"

    def setData(self, groups, legends=None):
        """Set the condition groups to plot.

        Args:
            groups: moveck condition group, or list of groups to compare.
            legends (list of str, optional): One legend per group (needed to tell groups apart).
        """
        self.m_groups = list(groups) if isinstance(groups, (list, tuple)) else [groups]
        if legends:
            if len(legends) != len(self.m_groups):
                raise ValueError("Length of legends must match length of groups.")
            self.m_legends = list(legends)
        else:
            self.m_legends = None

    # --------------------------------------------------------------- colours / legends
    def _color(self, eventContext, groupIndex):
        if len(self.m_groups) == 1 or eventContext not in CONTEXT_COLORMAPS:
            return CONTEXT_COLORS.get(eventContext, DEFAULT_COLOR)
        shades = np.linspace(0.45, 1.0, len(self.m_groups))
        return CONTEXT_COLORMAPS[eventContext](shades[groupIndex])

    def _legend(self, curve, groupIndex):
        label = curve.get("legendLabel") or curve.get("data")
        if self.m_legends is not None:
            return f"{label} - {self.m_legends[groupIndex]}"
        return label

    # --------------------------------------------------------------- drawing
    def _transformValues(self, values, plotCfg, curve):
        """Hook to transform the cycle values before plotting (identity)."""
        return values

    def _drawCurve(self, ax, plotCfg, curve, groupIndex, group):
        label, axis = _parseData(curve["data"])
        values, attrs = gatherNormalizedCycles(group, self._dataGroup(plotCfg, curve), label)
        if values is None:
            LOGGER.logger.warning(f"[pyCGM2] [{label}] not found under [{self._dataGroup(plotCfg, curve)}]"
                                  f"{' (group ' + self.m_legends[groupIndex] + ')' if self.m_legends else ''}")
            return None
        if axis >= values.shape[2]:
            LOGGER.logger.warning(f"[pyCGM2] [{label}] has no component {axis}")
            return None

        values = self._transformValues(values[:, :, axis], plotCfg, curve)
        color = self._color(curve.get("eventContext"), groupIndex)
        legend = self._legend(curve, groupIndex)
        x = np.arange(values.shape[1])

        footOffs = _eventArray(attrs, "footOff")
        cFOs = _eventArray(attrs, "controlateral_footOff")
        cFSs = _eventArray(attrs, "controlateral_footStrike")

        if self.m_consistency:
            for i in range(values.shape[0]):
                ax.plot(x, values[i], color=color, linewidth=0.8,
                        label=legend if i == 0 else "_nolegend_")
            events = (footOffs, cFOs, cFSs)
        else:
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            ax.plot(x, mean, color=color, linewidth=1.2, label=legend)
            ax.fill_between(x, mean - std, mean + std, facecolor=color, alpha=0.3, linewidth=0)
            events = tuple(np.array([e.mean()]) if e.size else e for e in (footOffs, cFOs, cFSs))

        footOffs, cFOs, cFSs = events
        for fo in footOffs:
            ax.axvline(fo, color=color, linestyle="--", linewidth=0.8)
        for evt in np.concatenate([cFOs, cFSs]):
            ax.axvline(evt, ymin=0.9, ymax=1.0, color=color, linestyle=":", linewidth=0.8)

        return {"footOff": footOffs.mean() if footOffs.size else None, "color": color}

    def _drawPlot(self, ax, plotCfg):
        for curve in plotCfg.get("curves", []) or []:
            if not curve or not curve.get("data"):
                continue
            for groupIndex, group in enumerate(self.m_groups):
                self._drawCurve(ax, plotCfg, curve, groupIndex, group)

    def plot(self):
        """Build the figure.

        Returns:
            matplotlib.figure.Figure: The figure.
        """
        if self.m_layout is None:
            raise ValueError("no layout")
        if not self.m_groups:
            raise ValueError("no data: call setData first")

        self._createFigure()
        for plotCfg in self.m_layout.get("plots", []):
            ax = self._axis(plotCfg)
            self._drawPlot(ax, plotCfg)
            if not ax.get_lines():
                ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center", va="center",
                        fontsize=8, color="grey")
            self._decorateAxis(ax, plotCfg)
            ax.set_xlim(0, 100)

        for col in range(self.m_axes.shape[1]):
            visible = [ax for ax in self.m_axes[:, col] if ax.get_visible()]
            if visible:
                visible[-1].set_xlabel(self.m_xlabel, size=8)

        self._finalize()
        return self.m_fig


class mekPlotNormalizedEmgLayoutProcedure(mekPlotNormalizedLayoutProcedure):
    """Plot time-normalized EMG cycles (envelops) of one or several condition groups.

    In addition to :class:`mekPlotNormalizedLayoutProcedure`, the normal burst
    activity of the muscle (plot key ``normalActivation``) is shaded in grey,
    placed according to the mean foot off.

    Args:
        layout (dict): EMG layout (see :func:`fillEmgLayout`).
        consistency (bool, optional): Plot every cycle instead of mean +/- std.
        normalizeAmplitude (bool, optional): Divide the cycles of each group by the
            peak of their mean curve (useful to compare sessions). Defaults to False.
        figsize (tuple, optional): Figure size in inches.
    """

    def __init__(self, layout=None, consistency=False, normalizeAmplitude=False, figsize=(11.69, 8.27)):
        super(mekPlotNormalizedEmgLayoutProcedure, self).__init__(layout, consistency=consistency, figsize=figsize)
        self.m_normalizeAmplitude = normalizeAmplitude
        if self.m_layout is not None and "dataGroup" not in self.m_layout:
            self.m_layout["dataGroup"] = "Normalize/EMG/rectify/Envelop"

    def _transformValues(self, values, plotCfg, curve):
        if self.m_normalizeAmplitude:
            peak = np.abs(values.mean(axis=0)).max()
            if peak > 0:
                return values / peak
        return values

    def _drawPlot(self, ax, plotCfg):
        footOffs = []
        for curve in plotCfg.get("curves", []) or []:
            if not curve or not curve.get("data"):
                continue
            for groupIndex, group in enumerate(self.m_groups):
                out = self._drawCurve(ax, plotCfg, curve, groupIndex, group)
                if out is not None and out["footOff"] is not None:
                    footOffs.append(out["footOff"])

        muscle = plotCfg.get("normalActivation")
        if muscle and footOffs:
            onsets, durations = normalActivation.getNormalBurstActivity(muscle, float(np.mean(footOffs)))
            for onset, duration in zip(onsets, durations):
                if duration > 0:
                    ax.axvspan(onset, onset + duration, color="grey", alpha=0.2, linewidth=0)

    def _decorateAxis(self, ax, plotCfg):
        super(mekPlotNormalizedEmgLayoutProcedure, self)._decorateAxis(ax, plotCfg)
        if self.m_normalizeAmplitude and not plotCfg.get("ylabel"):
            ax.set_ylabel("Normalized amplitude", size=8)


class mekPlotTemporalEmgLayoutProcedure(AbstractMekPlotProcedure):
    """Plot temporal EMG signals of one trial according to a layout.

    Foot strikes (solid) and foot offs (dashed) are drawn for both sides, and the
    normal burst activity of the muscle (plot key ``normalActivation``) is shaded
    for every cycle of the curve's event context.

    Args:
        layout (dict): EMG layout (see :func:`fillEmgLayout`).
        figsize (tuple, optional): Figure size in inches.
    """

    def __init__(self, layout=None, figsize=(8.27, 11.69)):
        super(mekPlotTemporalEmgLayoutProcedure, self).__init__(layout, figsize=figsize)
        self.m_trialGroup = None

    def setData(self, trialGroup):
        """Set the trial group to plot.

        Args:
            trialGroup: moveck group of a trial holding the EMG sets and an ``events`` group
                (e.g. ``.../Condition1/Extraction/EMG/rectify/<trial>.c3d``).
        """
        self.m_trialGroup = trialGroup

    def _events(self, kind, context):
        path = f"events/{kind}/{context}"
        try:
            return np.asarray(self.m_trialGroup.retrieve_set(path).read(), dtype=float).reshape(-1)
        except Exception:
            return np.array([])

    def plot(self):
        """Build the figure.

        Returns:
            matplotlib.figure.Figure: The figure.
        """
        if self.m_layout is None:
            raise ValueError("no layout")
        if self.m_trialGroup is None:
            raise ValueError("no data: call setData first")

        events = {ctx: {"fs": self._events("Foot Strike", ctx), "fo": self._events("Foot Off", ctx)}
                  for ctx in ("Left", "Right")}
        setNames = self.m_trialGroup.list_set_children_name()

        self._createFigure()
        for plotCfg in self.m_layout.get("plots", []):
            ax = self._axis(plotCfg)
            contexts = []
            for curve in plotCfg.get("curves", []) or []:
                if not curve or not curve.get("data"):
                    continue
                label, axis = _parseData(curve["data"])
                if label not in setNames:
                    LOGGER.logger.warning(f"[pyCGM2] [{label}] not found in the trial group")
                    continue
                dataset = self.m_trialGroup.retrieve_set(label)
                values = np.asarray(dataset.read(), dtype=float)
                values = values[:, axis] if values.ndim == 2 else values
                startTime = float(unwrap_scalar(dataset.retrieve_attribute("StartTime").read()))
                sampleRate = float(unwrap_scalar(dataset.retrieve_attribute("SampleRate").read()))
                time = startTime + np.arange(values.shape[0]) / sampleRate

                context = curve.get("eventContext")
                contexts.append(context)
                ax.plot(time, values, color=CONTEXT_COLORS.get(context, DEFAULT_COLOR), linewidth=0.5,
                        label=curve.get("legendLabel") or label)

            for ctx, color in CONTEXT_COLORS.items():
                for t in events[ctx]["fs"]:
                    ax.axvline(t, color=color, linestyle="-", linewidth=0.7)
                for t in events[ctx]["fo"]:
                    ax.axvline(t, color=color, linestyle="--", linewidth=0.7)

            muscle = plotCfg.get("normalActivation")
            if muscle:
                for ctx in set(c for c in contexts if c in events):
                    cycles = Cycles.build_cycles_fromEvents(events[ctx]["fs"], events[ctx]["fo"])
                    for cycle in cycles:
                        if "footOff" not in cycle:
                            continue
                        onsets, durations = normalActivation.getNormalBurstActivity_fromCycles(
                            muscle, 0, cycle["start"], cycle["footOff"], cycle["end"], 1)
                        for onset, duration in zip(onsets, durations):
                            if duration > 0:
                                ax.axvspan(onset, onset + duration, color="green", alpha=0.15, linewidth=0)

            self._decorateAxis(ax, plotCfg)

        visible = [ax for ax in self.m_axes.flat if ax.get_visible()]
        if visible:
            visible[-1].set_xlabel("Time (s)", size=8)
        self._finalize()
        return self.m_fig


# kept for backward compatibility
mekPlotSingleGroupLayoutProcedure = mekPlotNormalizedLayoutProcedure


class mekPlotFilter(object):
    """Filter running a *mek* plot procedure.

    Args:
        procedure (AbstractMekPlotProcedure, optional): Plot procedure.
    """

    def __init__(self, procedure=None):
        self.m_procedure = procedure

    def setProcedure(self, procedure):
        """Set the plot procedure."""
        self.m_procedure = procedure

    def run(self, show=True, filename=None):
        """Build the figure, then optionally save and show it.

        Args:
            show (bool, optional): Call ``plt.show()``. Defaults to True.
            filename (str, optional): Save the figure to this file (format from the extension).

        Returns:
            matplotlib.figure.Figure: The figure (None without procedure).
        """
        if self.m_procedure is None:
            return None
        fig = self.m_procedure.plot()
        if filename is not None:
            fig.savefig(filename, dpi=150)
        if show:
            plt.show()
        return fig
