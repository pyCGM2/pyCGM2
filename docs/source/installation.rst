.. _installation_ref:

============
Installation
============

Requirements
============

- Windows 64-bit
- `Miniconda <https://docs.conda.io/en/latest/miniconda.html>`_ or Anaconda

pyCGM2 runs with Python 3.10 or 3.11. It is distributed as a conda package on the
`pyCGM2 channel <https://anaconda.org/pyCGM2/pycgm2>`_ of anaconda.org; its dependencies
(OpenSim, btk, numpy...) come from the ``opensim-org`` and ``conda-forge`` channels.


Install pyCGM2
==============

Open an **Anaconda Prompt** and create a dedicated environment:

.. code-block:: bash

   conda create -n pycgm2 -c pyCGM2/label/rc -c opensim-org -c conda-forge python=3.10 pycgm2
   conda activate pycgm2

.. note::

   Version 5.0 is currently a release candidate, published under the ``rc`` label
   (``-c pyCGM2/label/rc``). Final releases are installed with ``-c pyCGM2``.

Check the installation:

.. code-block:: bash

   python -c "import pyCGM2; print(pyCGM2.__version__)"

Update pyCGM2 later with the same channels:

.. code-block:: bash

   conda update -n pycgm2 -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2


.. _installation_nexus:

Integration with Vicon Nexus
============================

On a computer with **Vicon Nexus**, run the following two commands **from the activated
pyCGM2 environment** (``conda activate pycgm2``):

.. code-block:: bash

   pyCGM2-setup_NexusPackages
   pyCGM2-generate_pyCGM2_Nexus

- ``pyCGM2-setup_NexusPackages`` finds the most recent Nexus installation and installs its
  Python packages (``viconnexusapi``, ``viconnexusutils``) into the active environment.
  If the installation fails, run the Anaconda Prompt as administrator.
- ``pyCGM2-generate_pyCGM2_Nexus`` creates two Nexus pipelines, ``pyCGM2-<env>-CGM23`` and
  ``pyCGM2-FLOW-<env>-CGM23``, directly in
  ``C:\Users\Public\Documents\Vicon\Nexus2.x\Configurations\Pipelines``.
  The pipelines run pyCGM2 through an activation script written to ``%APPDATA%\pyCGM2``.

Restart Nexus to see the pipelines. Run ``pyCGM2-generate_pyCGM2_Nexus`` again after each
update of pyCGM2 or if you use another environment.

The Nexus commands are described in :ref:`nexus_section`.


Integration with Qualisys Track Manager (QTM)
=============================================

- **pyCGM2 menu in QTM:** add the script
  ``pyCGM2/Apps/QtmApps/qtm-scripting/pycgm2-scripting.py`` of your installation in QTM
  (*Project Options > Miscellaneous > Scripting*). It provides gap filling, gait event
  detection and a session overview.
- **CGM2 workflow (modelling and Word report):** the QTM project files (AIM models, marker set,
  project settings and processing templates) are in
  `ressources/qualisys_CGM2_workflow <https://github.com/pyCGM2/pyCGM2/tree/Master/ressources/qualisys_CGM2_workflow>`_
  (see its README).

To find where pyCGM2 is installed:

.. code-block:: bash

   python -c "import pyCGM2, os; print(os.path.dirname(pyCGM2.__file__))"

The QTM commands are described in :ref:`qtm_section`.


Development installation
========================

Clone the `repository <https://github.com/pyCGM2/pyCGM2>`_, then, from its folder:

.. code-block:: bash

   conda env create -f environment.yml
   conda activate pycgm310
   pip install -e . --no-deps

Dependencies are managed by conda only (``environment.yml``), hence ``--no-deps``.
The procedure to build and publish the conda package is described in ``RELEASING.md``
at the root of the repository.
