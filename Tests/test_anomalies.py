# coding: utf-8
# pytest -s --disable-pytest-warnings --log-cli-level=INFO  test_anomalies.py::Test_markerAnomalies::test_anomalies
import pyCGM2; LOGGER = pyCGM2.LOGGER

import pyCGM2
from pyCGM2.Tools import btkTools
from pyCGM2.Anomaly import anomalyFilters
from pyCGM2.Anomaly import anomalyDetectionProcedures
from pyCGM2.Anomaly.experimental import anomalyCorrectionProcedures
from pyCGM2.Anomaly.experimental import anomalyCorrectionFilters

from pyCGM2.Model.CGM2 import cgm

class Test_markerAnomalies:
    def test_noAnomalies_gaitCGM1(self):

        filename = pyCGM2.TEST_DATA_PATH+"LowLevel/anomalies/noOutliers_gaitCGM1/gait Trial 01.c3d"

        markers = cgm.CGM1.LOWERLIMB_TRACKING_MARKERS

        acq = btkTools.smartReader(filename)

        madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure( markers, plot=False, window=10,threshold = 3)
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        anomaly = adf.run()
        anomalyIndexes = anomaly["Output"]

        macp = anomalyCorrectionProcedures.MarkerAnomalyCorrectionProcedure(markers,anomalyIndexes,plot=False,distance_threshold=20)
        acf = anomalyCorrectionFilters.AnomalyCorrectionFilter(acq,filename[filename.rfind("/")+1:],macp)
        acqo = acf.run()


    def test_anomalies(self):

        filename = pyCGM2.TEST_DATA_PATH+"LowLevel/anomalies/multiShortSwapping/test 06.c3d"
        markers = "Y"

        acq = btkTools.smartReader(filename)

        madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure( markers, plot=False, window=10)
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        anomaly = adf.run()
        anomalyIndexes = anomaly["Output"]

        macp = anomalyCorrectionProcedures.MarkerAnomalyCorrectionProcedure(markers,anomalyIndexes,plot=True,distance_threshold=20)
        acf = anomalyCorrectionFilters.AnomalyCorrectionFilter(acq,filename[filename.rfind("/")+1:],macp)
        acqo = acf.run()


class Test_eventsAnomalies:
    def test_gaitEventsAnomalies(self):

        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-noAnomalies.c3d"
        acq = btkTools.smartReader(filename)
        madp = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename,madp)
        adf.run()

        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-noEvents.c3d"
        acq = btkTools.smartReader(filename)
        madp = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        adf.run()

        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-LeftDoubleFS_anomalies.c3d"
        acq = btkTools.smartReader(filename)
        madp = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        adf.run()

        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-LeftDoubleFO_anomalies.c3d"
        acq = btkTools.smartReader(filename)
        madp = anomalyDetectionProcedures.GaitEventAnomalyProcedure()
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        adf.run()

class Test_ForcePlateAnomalies:
    def test_forceAnomalies(self):

        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-noAnomalies.c3d"
        acq = btkTools.smartReader(filename)
        madp = anomalyDetectionProcedures.ForcePlateAnomalyProcedure()
        adf = anomalyFilters.AnomalyDetectionFilter(acq,filename[filename.rfind("/")+1:],madp)
        adf.run()


# ---------------------------------------------------------------------------
# targeted tests on synthetic acquisitions
# ---------------------------------------------------------------------------
import numpy as np
import btk


def _syntheticAcq(nFrames=200, firstFrame=100, labels=("M1",)):
    acq = btk.btkAcquisition()
    acq.Init(len(labels), nFrames)
    acq.SetPointFrequency(100)
    acq.SetFirstFrame(firstFrame)
    t = np.linspace(0, 2*np.pi, nFrames)
    for i, label in enumerate(labels):
        values = np.zeros((nFrames, 3))
        values[:, 0] = 1000 + 100*np.sin(t)
        values[:, 1] = 500 + 50*np.cos(t)
        values[:, 2] = 800 + 10*np.sin(2*t)
        point = acq.GetPoint(i)
        point.SetLabel(label)
        point.SetValues(values)
        point.SetResiduals(np.zeros((nFrames, 1)))
    return acq


def _addEvent(acq, label, frame, context):
    ev = btk.btkEvent()
    ev.SetLabel(label)
    ev.SetFrame(frame)
    ev.SetTime(frame/acq.GetPointFrequency())
    ev.SetContext(context)
    acq.AppendEvent(ev)


class Test_anomalyFixes:

    def test_markerRolling_singleAxisSpike_frameRange(self):
        # spike of 30 mm on Z only, at acquisition frame 180 (firstFrame=100)
        acq = _syntheticAcq()
        values = acq.GetPoint("M1").GetValues()
        values[80, 2] += 30
        acq.GetPoint("M1").SetValues(values)

        madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure("M1", window=5)
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "synthetic", madp, frameRange=[150, 250]).run()

        assert anomaly["ErrorState"]
        assert anomaly["Output"]["M1"] == [180]

    def test_markerRolling_threshold(self):
        acq = _syntheticAcq()
        values = acq.GetPoint("M1").GetValues()
        values[80, 2] += 30
        acq.GetPoint("M1").SetValues(values)

        madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure("M1", window=5, threshold=100)
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "synthetic", madp).run()
        assert not anomaly["ErrorState"]

        # legacy spelling still accepted
        madp = anomalyDetectionProcedures.MarkerAnomalyDetectionRollingProcedure("M1", window=5, treshold=100)
        assert madp._threshold == 100

    def test_isPhantom_and_markerPresence(self):
        acq = _syntheticAcq(labels=("M1", "M2"))
        acq.GetPoint("M2").SetResiduals(-1*np.ones((acq.GetPointFrameNumber(), 1)))

        assert not btkTools.isPhantom(acq, "M1")
        assert btkTools.isPhantom(acq, "M2")

        mpdp = anomalyDetectionProcedures.MarkerPresenceDetectionProcedure(["M1", "M2", "M3"])
        presence = anomalyFilters.AnomalyDetectionFilter(acq, "synthetic", mpdp).run()["Output"]
        assert presence == {"In": ["M1"], "Out": ["M2", "M3"]}

    def test_gaitEvents_noFootEvents_noCrash(self):
        acq = _syntheticAcq()
        _addEvent(acq, "Event", 120, "Left")
        _addEvent(acq, "Event", 130, "Right")
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "synthetic", anomalyDetectionProcedures.GaitEventAnomalyProcedure()).run()
        assert not anomaly["ErrorState"]

    def test_gaitEvents_doubleFootStrike(self):
        acq = _syntheticAcq()
        _addEvent(acq, "Foot Strike", 110, "Left")
        _addEvent(acq, "Foot Strike", 150, "Left")
        _addEvent(acq, "Foot Off", 170, "Left")
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "synthetic", anomalyDetectionProcedures.GaitEventAnomalyProcedure()).run()
        assert anomaly["ErrorState"]

    def test_forcePlate_outputPerPlate(self):
        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-noAnomalies.c3d"
        acq = btkTools.smartReader(filename)
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "noAnomalies", anomalyDetectionProcedures.ForcePlateAnomalyProcedure()).run()
        assert isinstance(anomaly["Output"], dict)
        assert anomaly["ErrorState"] == (anomaly["Output"] != {})

    def test_forcePlate_saturationPlateau(self):
        filename = pyCGM2.TEST_DATA_PATH+"/LowLevel/anomalies/gaitEvents/gait Trial 01-noAnomalies.c3d"

        def fz1Channel(acq):
            pfe = btk.btkForcePlatformsExtractor()
            pfe.SetInput(acq)
            pfc = pfe.GetOutput()
            pfc.Update()
            return pfc.GetItem(0).GetChannel(2)

        # clipped Fz channel of plate 1 -> long plateau at the max -> saturation
        acq = btkTools.smartReader(filename)
        channel = fz1Channel(acq)
        values = channel.GetValues()
        peak = values[np.argmax(np.abs(values))][0]
        clipped = np.clip(values, -abs(0.8*peak), abs(0.8*peak))
        acq.GetAnalog(channel.GetLabel()).SetValues(clipped)
        anomaly = anomalyFilters.AnomalyDetectionFilter(acq, "clipped", anomalyDetectionProcedures.ForcePlateAnomalyProcedure()).run()
        assert anomaly["ErrorState"]
        assert 1 in anomaly["Output"]

        # two equal samples at the peak -> not a saturation
        assert anomalyDetectionProcedures.ForcePlateAnomalyProcedure._longestRun(np.array([10, 11, 40, 41, 42])).tolist() == [40, 41, 42]
