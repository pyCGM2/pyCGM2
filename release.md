# pyCGM2 — Release Note  
**Version:** 5.0 (Release Candidate 2)  
**Date:** December 2026  

---

## Overview

This release candidate brings the Qualisys Track Manager (QTM) workflow up to date:
a pyCGM2 menu inside QTM, a rewritten CGM modelling and a Word report for the QTM Processing.
Everything listed for 5.0rc1 below still applies.

Installation: `conda install -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2`

---

## 🔧 NEW FEATURES

- **pyCGM2 menu in QTM**  
  `Apps/QtmApps/qtm-scripting/pycgm2-scripting.py` (added in QTM: Project Options >
  Miscellaneous > Scripting): gap filling (Kalman, Gloersen, rigid body), gait events
  (Zeni, O'Connor, IntellEvent) and session overview, without `session.xml`.
- **QTM Processing: Word report**  
  Built from a docx template (`Settings/templates/gaitreport_EN.docxtpl`, English report),
  with figures per measurement type.
- **Qualisys CGM2 workflow**  
  `ressources/qualisys_CGM2_workflow` (git subtree of github.com/pyCGM2/qualisys_CGM2_workflow):
  AIM models, marker set, QTM project settings and `.bat` templates. Not part of the conda package.
- **Mek PFKE classification**  
  `Mek/mek/mekClassification.py`, `Lib/mek/classification.pfke` and the flow script
  `Apps/flow/flowMekClassification.py`: plantarflexor-knee extension couple index (Sangeux 2015)
  of every condition of a `storage.h5`, exported as a table and one figure per condition.
- **Anomaly**: new `MarkerGapDetectionProcedure`.
- **OpenSim log**: OpenSim messages written to a log reset at each run; a summary and the
  distinct warnings and errors are reported in the pyCGM2 log (and in the QTM Messages window).

---

## ✅ IMPROVEMENTS

- QTM CGM modelling rewritten on `CGMi/cgmRunner` (one registry of the CGM versions,
  IK weights used, anomalies checked on all trials), with a session check.
- `pyCGM2 QTM CGM Modelling/Processing`: `--session-path` (default: current folder),
  exit code 1 on anomaly or failure (read by the QTM `.bat` files).
- pyCGM2 log lines shown in the QTM Messages window; Windows long paths handled.
- Unlabelled IK target markers reported as debug messages instead of warnings.

---

## 🐞 FIXES

- CGM2.4+: segment motion optimization called removed methods (CGM2.6 functional knee
  calibration crashed).
- QTM blocked on the CGM2.3+ modelling.
- QTM events converted without duplicates nor one-frame shift.
- QTM force plate assignment: Invalid/None mapped to X, fewer than 5 plates supported.
- Flow: the mek h5 file is released before being copied to the server.
- `pyCGM2.Report.report` no longer imports the companion package (the QTM Processing
  and the flow report failed on an installation without companion).

---

# pyCGM2 — Release Note  
**Version:** 5.0 (Release Candidate 1)  
**Date:** November 2026  

---

## Overview

pyCGM2 5.0 is distributed as a **conda package** (`pycgm2`, Windows 64-bit) built from the
`opensim-org` and `conda-forge` channels. This release reorganizes the packaging (data and
Nexus templates shipped inside the package, `pyproject.toml`), simplifies the anomaly
checks of the CGM pipelines, and continues the development of the `mek`, `flow` and `pipe`
modules.

---

## ⚠️ BREAKING CHANGES

- **Python 3.10 and 3.11 only**  
  Python 3.9 is no longer supported (the code uses the `X | None` annotation syntax).
- **`pyCGM2.Inspect` removed, `Inspector` merged into `Anomaly`**  
  The CGM pipelines now rely on single anomaly checks (`pyCGM2.Anomaly.anomalyChecks`).
  The experimental anomaly correction module (`Anomaly/experimental`) was removed, and
  scikit-learn is no longer a dependency.
- **Embedded data moved into the package**  
  Normative datasets and intellEvent models now live in `pyCGM2/Data`
  (`pyCGM2.PYCGM2_APPDATA_PATH`, `pyCGM2.NORMATIVE_DATABASE_PATH`). Code using these
  constants is unaffected; hard-coded paths to the former root `Data` folder must be updated.
- **Graphical user interfaces moved out of pyCGM2**  
  The UI (PySide) and the database/eclipse connectors moved to the Companion application.

---

## 📦 INSTALLATION & PACKAGING

- **Conda package**  
  `conda install -c pyCGM2/label/rc -c opensim-org -c conda-forge pycgm2`, then, on a computer with Vicon Nexus:
  `pyCGM2-setup_NexusPackages` and `pyCGM2-generate_pyCGM2_Nexus`.
- **`pyproject.toml` replaces `setup.py`**  
  Dependencies are managed by conda only (`recipe/meta.yaml`, `environment.yml`).
  For development: `pip install -e . --no-deps`.
- **Pinned scientific stack**  
  numpy 1.25 and opensim 4.5.2 (btk requires numpy < 2); CPU build of onnxruntime.
- **Nexus pipeline templates shipped with the package**  
  `pyCGM2-generate_pyCGM2_Nexus` now works from a conda installation.
- **`.env` configuration file**  
  Optional paths (moveck, flow gait-lab folder, test data) are read from `pyCGM2/.env`.
  A missing moveck path is reported as a warning.

---

## 🔧 NEW FEATURES

- **Word report**  
  Report generation into Word documents (`docxtpl`), integrated with the flow pipeline.
- **New `mek` modules**  
  `mekStore` and `mekQuery` to explore h5 storages; updated and tested `mekPlot`.
- **Moveck `pipe` interaction**  
  `PipeSessionMultipleFileProcedure`, multiple pipeline folders, `PIPE_EXE` constant.
- **IMU readers**  
  Dedicated readers for Kinvent and Vicon Blue Trident sensors (replace the csv procedure).
- **Cycles and EMG helpers**  
  `build_cycles_fromEvents` and `getNormalGaitEmgActivities`.
- **New Nexus commands**  
  `NEXUS Settings Remote` (import pyCGM2 settings into the data folder) and remote EMG settings.

---

## ✅ IMPROVEMENTS

- Nexus acquisition builder imports only the analog channels each app needs.
- Improved push of parameters to Nexus.
- Event context is now included in the analysis parameter name.
- `smartGetEvents` can return times instead of frames (`format` argument).
- Comparison plots can use eclipse marked nodes from different folders.
- Spatio-temporal normative data cleaned up; new normative data helper.
- `cumulative_simpson` replaces `cumulative_trapezoid`.

---

## Work In progress

- **`flow` module**: Init and Push commands, Nexus/eclipse interface.
- **`mek` module**: data structuring, normalization, scores and plots.

---

## 🐞 FIXES

- Anomaly detection: marker frames, axes union, force plates and events.
- CGM2.2 musculoskeletal processing works with a one-frame static file.
- Wrong step length; new double-stance parameters.
- Eclipse marked node retriever.
- Exception raised for intermediate events.

---

## 💬 Feedback and Issues

Please report bugs or suggest improvements via the [GitHub issue tracker](https://github.com/pyCGM2/pyCGM2/issues).  
You can also contact: **fabien.leboeuf@gmail.com**

---

# pyCGM2 — Release Note  
**Version:** 4.4 (Release Candidate 1)  
**Date:** July 2025  

---

## Overview

This release introduces major improvements to the pipeline structure, setup process, and analysis modules, while preserving all features from version 4.3-rc3. The release enhances performance, documentation, and adds new features related to IMU processing, event detection, and musculoskeletal modeling.

---

## 🔧 NEW FEATURES

- **Setup Script Overhaul**  
  `setup.py` was fully rewritten for better environment handling and package deployment.

- **Extended Python Compatibility**  
  pyCGM2 now supports Python versions from **3.9 to 3.11**.


- **Kalman Filter Kinematic Fitting for CGM2.2**  
  Kalman-based fitting is now integrated for CGM2.2 pipelines.

- **Musculoskeletal Modeling Support for CGM2.2**  
  Enables static scaling and inverse kinematics using OpenSim models.

- **intellevent Integration**  
  integration of intelevent ( deep learning based algorithm) to identify gait events.

- **Opensense Integration**  
  New support for Opensense IMU Placer and IMU Kinematics Fitter.

- **IMU Module Rewritten**  
  Refactored for clarity, flexibility, and robustness.


- **Gloersen et al. Gap Filling Method**  
  Now available as a CLI command from `pycgm2.exe`.


- **New Tutorial Files and Test Suites**  
  Added several educational examples and robustness checks to guide usage.

---

## ✅ IMPROVEMENTS

- **Ground Reaction Force Plotting Tools**  
  New CLI tools for generating temporal, time-normalized, and comparison plots of GRFs.

- **Joint Moment Comparison Tool**  
  Added functionality to compare joint moments between trials (CLI callable).

- **Frame-specific Calibration**  
  All CGMi calibration functions now accept a `frames` keyword, enabling model calibration over a selected frame range.

- **Nexus Parser Updated**  
  Now supports both `Start` and `End` general events and integrates rigid gap filling strategies.

- **Optimized CGM Pipeline**  
  Internal refactoring of `cgm.py` and `cgm2.py` for improved maintainability.

- **Visualization Tools**  
  New functions to visualize coordinate systems and body segments.

- **Y-axis Auto-scaling**  
  Graphs now adjust limits dynamically if values exceed defaults.

- **Simplified Scheme and Filtering Options**  
  Enhanced flexibility for defining and processing custom analysis flows.

---

## Work In progress

- **New "mek" module**  
  Introduces a simplified interface for data structuring and flow control using customizable templates.

- **New "flow" module** 
   Introduces  flow control using customizable templates. 

## 🐞 FIXES

- Fixed crash when launching `pycgm2.exe` without Vicon Nexus installed.
- CGM2.4 now tolerates missing markers without interrupting processing.
- Fixed misdetection of progression axis when starting from seated postures (removed reliance on heel markers).
- `smartGetEvents` no longer returns duplicate events.
- Corrected handling of lateral shank + KAD configuration.
- Fixed OpenSim segment referential definitions in CGM2.2 and CGM2.3.
- Fixed bug in `comAcceleration` for short gait cycles (< 15 frames).
- Added missing `parser.parse_args()` to Kalman and Gloersen scripts for CLI use.
- Improved force plate filtering for duplicated analog channels (Type 3 plates).

---

## 🛠 DEV & PACKAGE STRUCTURE

- Meta.yaml updated with required Conda channels (`conda-forge`, `opensim-org`).
- Pipeline file structure reorganized and renamed.
- Onnxruntime support added.
- New utilities for upsampling, marker management, and local/global transformations.
- Documentation rebuilt using **PyData Sphinx Theme** — full API coverage.

---

## 💬 Feedback and Issues

Please report bugs or suggest improvements via the [GitHub issue tracker](https://github.com/pyCGM2/pyCGM2/issues).  
You can also contact: **fabien.leboeuf@gmail.com**
