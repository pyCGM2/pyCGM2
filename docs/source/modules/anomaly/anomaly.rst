pyCGM2.Anomaly
===========================================================

.. toctree::
   :maxdepth: 1



Checks (used by the CGM pipelines)
----------------------------------

.. currentmodule:: pyCGM2.Anomaly.anomalyChecks

.. autosummary::
   :toctree: generated
   :template: function.rst

   checkStaticAnomalies
   checkDynamicAnomalies


Filters
-------

.. currentmodule:: pyCGM2.Anomaly.anomalyFilters

.. autosummary::
   :toctree: generated
   :template: class.rst
   
   AnomalyDetectionFilter


Procedures
----------

DetectionProcedures
^^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Anomaly.anomalyDetectionProcedures

.. autosummary::
   :toctree: generated
   :template: class.rst

   AnomalyDetectionProcedure
   AnthropoDataAnomalyProcedure
   ForcePlateAnomalyProcedure
   GaitEventAnomalyProcedure
   MarkerAnomalyDetectionRollingProcedure
   MarkerPresenceDetectionProcedure

Experimental - marker correction
--------------------------------

Not used by the CGM pipelines.

.. currentmodule:: pyCGM2.Anomaly.experimental.anomalyCorrectionFilters

.. autosummary::
   :toctree: generated
   :template: class.rst

   AnomalyCorrectionFilter

.. currentmodule:: pyCGM2.Anomaly.experimental.anomalyCorrectionProcedures

.. autosummary::
   :toctree: generated
   :template: class.rst

   AnomalyCorrectionProcedure
   MarkerAnomalyCorrectionProcedure

.. autosummary::
   :toctree: generated
   :template: function.rst

   plot_dendrogram
