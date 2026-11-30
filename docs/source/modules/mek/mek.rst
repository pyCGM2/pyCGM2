pyCGM2.Mek
===========================================================

Extraction and normalisation
----------------------------

extraction
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.mek.mekExtract

.. autosummary::
   :toctree: generated
   :template: class.rst

   mekExtractFilter

normalisation
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.mek.mekNormalize

.. autosummary::
   :toctree: generated
   :template: class.rst

   mekNormalizeFilter

.. currentmodule:: pyCGM2.Mek.mek.mekNormalize

.. autosummary::
   :toctree: generated
   :template: function.rst

   normalize

operations
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.mek.mekOperations

.. autosummary::
   :toctree: generated
   :template: function.rst

   compute_spatio_temporal_parametersOperation

Scores
--------------------

.. currentmodule:: pyCGM2.Mek.mek.mekScore

.. autosummary::
   :toctree: generated
   :template: class.rst

   ScoreFilter
   ScoreProcedure
   CGM1_GPS

Plot
--------------------

.. currentmodule:: pyCGM2.Mek.mek.mekPlot

.. autosummary::
   :toctree: generated
   :template: class.rst

   mekPlotFilter
   AbstractMekPlotProcedure
   mekPlotNormalizedLayoutProcedure
   mekPlotNormalizedEmgLayoutProcedure
   mekPlotTemporalEmgLayoutProcedure

.. autosummary::
   :toctree: generated
   :template: function.rst

   loadLayout
   fillEmgLayout
   gatherNormalizedCycles

Flow
--------------------

.. currentmodule:: pyCGM2.Mek.mek.mekFlow

.. autosummary::
   :toctree: generated
   :template: function.rst

   build_session_conditions_dataframe

Tools
--------------------

.. currentmodule:: pyCGM2.Mek.mek.mekTools

.. autosummary::
   :toctree: generated
   :template: function.rst

   mekAttributesToDict
   writeDataset
   iter_sets
   iter_grp

Query
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.mek.mekQuery

.. autosummary::
   :toctree: generated
   :template: class.rst

   MekQuery
   MekNode

Store navigation
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.mek.mekStore

.. autosummary::
   :toctree: generated
   :template: class.rst

   MekStore
   MekTrial
   MekProcessing
   MekRun
   MekJob

library
^^^^^^^^^^^^^^^^^^^^

.. currentmodule:: pyCGM2.Mek.lib.mekLib

.. autosummary::
   :toctree: generated
   :template: function.rst

   setDictToYamlAttribute
   readYamlAttribute
   gatherCycles

Pipe
--------------------

.. currentmodule:: pyCGM2.Mek.pipe.pipe

.. autosummary::
   :toctree: generated
   :template: class.rst

   PipeSessionBuilderFilter
   PipeSessionSingleFileProcedure
   PipeSessionFlowUserSettingsProcedure

.. currentmodule:: pyCGM2.Mek.pipe.pipe

.. autosummary::
   :toctree: generated
   :template: function.rst

   build_trial
   run_pipe

