
This repository provides Qualisys CGM2 workflow using Project Automation Framework (PAF). For details about CGM2 please refer to [https://pycgm2.netlify.app/](https://pycgm2.netlify.app/).

# Requirements

- QTM version 2.17 or 2018.1 and all later versions.
- No other licence is required.
- pyCGM2 installed in a Python environment (conda).

# Installation

For installation instructions see [https://pycgm2.netlify.app/nexusqualisys/](https://pycgm2.netlify.app/nexusqualisys/).

The Python interpreter of pyCGM2 is chosen once in QTM, with the pyCGM2 menu
(*pyCGM2 > Python interpreter...*, script `pyCGM2/Apps/QtmApps/qtm-scripting/pycgm2-scripting.py`
of pyCGM2). It is stored in `%APPDATA%\pyCGM2\qtm-menu.json` and read by the
`Templates/*.bat` files: no path to edit in the templates.

# Workflow

1. Gait events: pyCGM2 menu of QTM (*Gait events > Zeni / O'Connor / IntellEvent*), then save the measurement.
2. *CGM2 Full workflow* analysis (or its three steps):
   - **Generate Session**: exports `session.xml` and the c3d files in the session folder,
   - **CGM2 Modelling** (`pyCGM2 QTM CGM Modelling`): calibration on the static trial
     (+ functional knee calibration for CGM2.6), fitting of the gait trials,
   - **CGM2 Processing** (`pyCGM2 QTM CGM Processing`): gait cycle analysis and Word report
     (`gaitReport.docx` in the session folder).

Logs are written in the session folder (`pyCGM2-QTM-CGM2-Modelling.log`, `pyCGM2-QTM-CGM2-Processing.log`).
If a step fails, its command window stays open.

# Development

This repository is also a git subtree of pyCGM2 (`ressources/qualisys_CGM2_workflow`).
