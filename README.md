# Qualisys CGM2 workflow

This repository provides a QTM project running the Conventional Gait Models (CGM) of pyCGM2
with the Project Automation Framework (PAF) of QTM. For details about the CGM and pyCGM2, see
the [pyCGM2 website](https://pycgm2.netlify.app/).

# Requirements

- Windows.
- QTM 2026.3 (version the workflow is tested with). The pyCGM2 menu uses the scripting
  interface of QTM, available from QTM 2026.2.
- pyCGM2 5.0 or later, installed with conda in a Python 3.10 or 3.11 environment (btk and
  OpenSim come from conda).
- No other licence is required.
- Microsoft Word, or another .docx reader, to open the report.

# Installation

1. **pyCGM2**: install pyCGM2 5.0 or later in a conda environment (see the
   [installation instructions](https://pycgm2.netlify.app/installation/)).
2. **QTM project**: download this repository and open it as a project in QTM
   (*File > Open project*, then this folder).
3. **pyCGM2 menu**: in *Project Options > Miscellaneous > Scripting*, add the script
   `pyCGM2/Apps/QtmApps/qtm-scripting/pycgm2-scripting.py` of pyCGM2. A *pyCGM2* menu appears
   in QTM.
4. **Python interpreter**: choose it once with *pyCGM2 > Python interpreter...*: the
   `python.exe` of the conda environment of pyCGM2. It is stored in
   `%APPDATA%\pyCGM2\qtm-menu.json` and read by the menu and by the `Templates/*.bat` files of
   the project: no path to edit in the templates.

# Workflow

1. Gait events: pyCGM2 menu of QTM (*Gait events > Zeni / O'Connor / IntellEvent*), then save the measurement.
2. *CGM2 Full workflow* analysis (or its three steps):
   - **Generate Session**: exports `session.xml` and the c3d files in the session folder,
   - **CGM2 Modelling** (`pyCGM2 QTM CGM Modelling`): calibration on the static trial
     (+ functional knee calibration for CGM2.6), fitting of the gait trials,
   - **CGM2 Processing** (`pyCGM2 QTM CGM Processing`): gait cycle analysis and Word report
     (`gaitReport.docx` in the session folder).

## Word report

The *Create Word report* field of the session (default: yes) decides whether CGM2 Processing makes
the Word report. With *No*, it only converts the gait events (e.g. when the report is made with the
report generator of QTM).

The template is the *Report template* field of the session (default in `Settings.paf`:
`gaitreport_EN.docxtpl`). It is a full path, or a file name looked for in the `Templates` folder of
the QTM project, then in `pyCGM2/Settings/templates`, which holds `gaitreport_EN.docxtpl` (English,
no header) and `gaitreport_Nantes.docxtpl` (French, header of the Nantes lab).

To use your own template, copy one of them in the `Templates` folder of the project under a new
name, edit it in Word (header, logo, styles, fixed text) and set its name in the field (or as its
default in `Settings.paf`). Keep the `{{ ... }}` and `{% ... %}` tags: pyCGM2 fills them with the
patient, the conditions and the figures. The log of the processing gives the template used; a
template not found is an error, and the report is then made with `gaitreport_EN.docxtpl`.

Logs are written in the session folder (`pyCGM2-QTM-CGM2-Modelling.log`, `pyCGM2-QTM-CGM2-Processing.log`).
If a step fails, its command window stays open.

# Development

This repository is also a git subtree of pyCGM2 (`ressources/qualisys_CGM2_workflow`).
