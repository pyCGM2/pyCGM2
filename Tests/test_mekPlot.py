# coding: utf-8
# pytest -s --disable-pytest-warnings test_mekPlot.py
"""Tests of the mek plot procedures (pyCGM2.Mek.mek.mekPlot) on the ipp-storage.h5 sample."""
import os

import matplotlib
matplotlib.use("Agg")  # comment out (and set SHOW_PLOTS = True) to display the figures
import matplotlib.pyplot as plt
import numpy as np
import pytest

import pyCGM2  # must be imported before moveck (adds the moveck API to sys.path)

try:
    import moveck
    MOVECK_AVAILABLE = True
except ImportError:
    MOVECK_AVAILABLE = False

if MOVECK_AVAILABLE:
    from pyCGM2.Mek.lib import mekLib
    from pyCGM2.Mek.mek import mekPlot


MEK_PLOT_STORAGE = (pyCGM2.TEST_DATA_PATH or "") + "mek\\storageSample\\ipp-storage.h5"
SHOW_PLOTS = False  # set True to display the figures when running the tests

pytestmark = pytest.mark.skipif(not MOVECK_AVAILABLE or not os.path.isfile(MEK_PLOT_STORAGE),
                                reason="moveck or the ipp-storage.h5 sample is not available")


def _countCurves(fig):
    return sum(len(ax.get_lines()) for ax in fig.axes if ax.get_visible())


class Test_mekPlot:

    def setup_method(self):
        self.ds = moveck.data_store(MEK_PLOT_STORAGE)
        self.s1c1 = self.ds.root().retrieve_group("Session 1/Analysis 1/Condition1")
        self.s1c2 = self.ds.root().retrieve_group("Session 1/Analysis 1/Condition2")
        self.s2c1 = self.ds.root().retrieve_group("Session 2/Analysis 1/Condition1")

    def teardown_method(self):
        plt.close("all")

    def test_gatherNormalizedCycles(self):
        values, attrs = mekPlot.gatherNormalizedCycles(self.s1c1, "Normalize/Kinematics/Angles", "LHipAngles")
        assert values.shape == (3, 101, 3)
        assert "footOff" in attrs[0]

        # rectify must not gather the cycles stored under rectify/Envelop
        rect, _ = mekPlot.gatherNormalizedCycles(self.s1c1, "Normalize/EMG/rectify", "LRECFEM")
        env, _ = mekPlot.gatherNormalizedCycles(self.s1c1, "Normalize/EMG/rectify/Envelop", "LRECFEM")
        assert rect.shape[0] == env.shape[0] == 3

        missing, _ = mekPlot.gatherNormalizedCycles(self.s1c1, "Normalize/Kinematics/Angles", "LForeFootAngles")
        assert missing is None

    def test_plotKinematicsDescriptive(self):
        layout = mekPlot.loadLayout("normalizedKinematics.layouts", "lowerLimbKinematics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout, consistency=False)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotKinematicsConsistency(self):
        layout = mekPlot.loadLayout("normalizedKinematics.layouts", "lowerLimbKinematics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout, consistency=True)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotKineticsDescriptive(self):
        layout = mekPlot.loadLayout("normalizedKinetics.layouts", "lowerLimbKinetics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout, consistency=False)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotKineticsConsistency(self):
        layout = mekPlot.loadLayout("normalizedKinetics.layouts", "lowerLimbKinetics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout, consistency=True)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotKinematicsCompareSessions(self):
        layout = mekPlot.loadLayout("normalizedKinematics.layouts", "lowerLimbKinematics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout)
        mpp.filterEventContext("Left")
        mpp.setData([self.s1c1, self.s2c1], legends=["Session 1", "Session 2"])
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotKineticsCompareConditions(self):
        layout = mekPlot.loadLayout("normalizedKinetics.layouts", "lowerLimbKinetics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout)
        mpp.setData([self.s1c1, self.s1c2], legends=["Condition1", "Condition2"])
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotEmgNormalized(self):
        settings = mekLib.readYamlAttribute(self.ds, "Session 1/Analysis 1", "flow-userSettings")
        layout = mekPlot.loadLayout("normalizedEmg.layouts", "EMG1_16")
        layout = mekPlot.fillEmgLayout(layout, settings, "Condition1")
        assert len(layout["plots"]) == 10

        mpp = mekPlot.mekPlotNormalizedEmgLayoutProcedure(layout)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotEmgNormalizedCompareSessions(self):
        settings = mekLib.readYamlAttribute(self.ds, "Session 2/Analysis 1", "flow-userSettings")
        layout = mekPlot.loadLayout("normalizedEmg.layouts", "EMG1_16")
        layout = mekPlot.fillEmgLayout(layout, settings, "Condition1")

        mpp = mekPlot.mekPlotNormalizedEmgLayoutProcedure(layout, normalizeAmplitude=True)
        mpp.setData([self.s1c1, self.s2c1], legends=["Session 1", "Session 2"])
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    def test_plotEmgTemporal(self):
        settings = mekLib.readYamlAttribute(self.ds, "Session 1/Analysis 1", "flow-userSettings")
        trial = self.s1c1.retrieve_group("Extraction/EMG/rectify/Envelop/20230614-MB-PRE-S-NNNN-dyn 01.c3d")

        layout = mekPlot.loadLayout("temporalEmg.layouts", "EMG1_10")
        layout = mekPlot.fillEmgLayout(layout, settings, "Condition1")

        mpp = mekPlot.mekPlotTemporalEmgLayoutProcedure(layout)
        mpp.setData(trial)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)
        assert _countCurves(fig) > 0

    # ------------------------------------------------------------ h5 files without gait events
    @staticmethod
    def _withoutEvents(monkeypatch, badValue=False):
        """Make gatherNormalizedCycles return cycles without event attributes (or with unusable ones)."""
        original = mekPlot.gatherNormalizedCycles

        def gather(*args, **kwargs):
            values, attrs = original(*args, **kwargs)
            keys = ("footOff", "controlateral_footOff", "controlateral_footStrike")
            if badValue:
                attrs = [{**a, **{k: np.nan for k in keys}} for a in attrs]
            else:
                attrs = [{k: v for k, v in a.items() if k not in keys} for a in attrs]
            return values, attrs

        monkeypatch.setattr(mekPlot, "gatherNormalizedCycles", gather)

    @pytest.mark.parametrize("consistency", [False, True])
    @pytest.mark.parametrize("badValue", [False, True])
    def test_plotKinematicsWithoutFootOff(self, monkeypatch, consistency, badValue):
        self._withoutEvents(monkeypatch, badValue)
        layout = mekPlot.loadLayout("normalizedKinematics.layouts", "lowerLimbKinematics")

        mpp = mekPlot.mekPlotNormalizedLayoutProcedure(layout, consistency=consistency)
        mpp.setData([self.s1c1, self.s2c1], legends=["Session 1", "Session 2"])
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)

        assert _countCurves(fig) > 0
        for ax in fig.axes:  # no event line: only curves
            assert all(line.get_linestyle() == "-" for line in ax.get_lines())

    def test_plotEmgNormalizedWithoutFootOff(self, monkeypatch):
        self._withoutEvents(monkeypatch)
        settings = mekLib.readYamlAttribute(self.ds, "Session 1/Analysis 1", "flow-userSettings")
        layout = mekPlot.loadLayout("normalizedEmg.layouts", "EMG1_16")
        layout = mekPlot.fillEmgLayout(layout, settings, "Condition1")

        mpp = mekPlot.mekPlotNormalizedEmgLayoutProcedure(layout)
        mpp.setData(self.s1c1)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)

        assert _countCurves(fig) > 0
        assert all(not ax.patches for ax in fig.axes)  # no normal activity without foot off

    def test_plotEmgTemporalWithoutEvents(self, monkeypatch):
        settings = mekLib.readYamlAttribute(self.ds, "Session 1/Analysis 1", "flow-userSettings")
        trial = self.s1c1.retrieve_group("Extraction/EMG/rectify/Envelop/20230614-MB-PRE-S-NNNN-dyn 01.c3d")
        layout = mekPlot.loadLayout("temporalEmg.layouts", "EMG1_10")
        layout = mekPlot.fillEmgLayout(layout, settings, "Condition1")

        mpp = mekPlot.mekPlotTemporalEmgLayoutProcedure(layout)
        monkeypatch.setattr(mpp, "_events", lambda kind, context: np.array([]))
        mpp.setData(trial)
        fig = mekPlot.mekPlotFilter(procedure=mpp).run(show=SHOW_PLOTS)

        assert _countCurves(fig) > 0
