pyCGM2.flow
===========================================================

Filters
--------------------

.. currentmodule:: pyCGM2.flow.flowFilters

.. autosummary::
   :toctree: generated
   :template: class.rst

   FlowEdittingFilter

Template
--------------------

The template of the flow user settings file (``cgm#i-settings.tpl``) is not distributed with pyCGM2.
It is searched in this order:

1. the ``--template`` argument of ``pyCGM2 FLOW Edit`` (or :meth:`FlowEdittingFilter.setTemplate`);
2. the ``PYCGM2_FLOW_TEMPLATE`` environment variable;
3. the user folder ``%APPDATA%/pyCGM2/templates/``;
4. the ``Settings/templates/`` folder of pyCGM2 (development copy).

.. currentmodule:: pyCGM2.flow.flowFilters

.. autosummary::
   :toctree: generated
   :template: function.rst

   findFlowTemplate
   getUserTemplateFolder

Procedures
--------------------

.. currentmodule:: pyCGM2.flow.procedures.flowProcedures

.. autosummary::
   :toctree: generated
   :template: class.rst

   AbstractFlowProcedure

.. currentmodule:: pyCGM2.flow.procedures.eclipseFlowProcedure

.. autosummary::
   :toctree: generated
   :template: class.rst

   EclipseFlowProcedure

Settings handler
--------------------

.. currentmodule:: pyCGM2.flow.settingsHandler

.. autosummary::
   :toctree: generated
   :template: function.rst

   list_conditions
   get_condition
   get_condition_details
   get_trials_by_condition
   get_emg_trials_by_condition
   get_emg_configuration
   get_emg_processing
   get_EmgRepresentative
   get_FittingTrials
   get_CalibrationTrials
   build_session_conditions_dataframe
   emg_ordered_dict_to_list
   homogeneizeTranslators
   homogeneizeEmgSettings

