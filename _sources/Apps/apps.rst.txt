.. _apps_ref:

===================
Apps
===================


The command pyCGM2
===========================================================


A single command, ``pyCGM2``, gives access to all the applications of the package.
It is installed with the conda package (see :ref:`installation_ref`) and is run from
the activated pyCGM2 environment.

The ``pyCGM2`` command proposes 4 sub-commands:


.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Command
     - Description
   * - SETTINGS
     - :ref:`subcommand to edit/modify pycgm2 settings <settings_section>`
   * - NEXUS
     - :ref:`subcommand to call Vicon Nexus commands <nexus_section>`
   * - QTM
     - :ref:`subcommand to call Qualisys Track Manager (QTM) commands <qtm_section>`
   * - FLOW
     - :ref:`subcommand to run the flow pipeline (edit, import, prepare, populate, report) <flow_section>`


Two other commands set up the Vicon Nexus integration:
``pyCGM2-setup_NexusPackages`` and ``pyCGM2-generate_pyCGM2_Nexus``
(see :ref:`installation_nexus`).


.. toctree::
   :maxdepth: 1
   :caption: sub-commands:

   settings
   nexus
   qtm
   flow
