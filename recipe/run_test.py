"""conda-build test: check that the data and settings files are embedded in the package."""
import os

import pyCGM2

expected = [
    os.path.join(pyCGM2.NORMATIVE_DATABASE_PATH, "Schwartz2008.json"),
    os.path.join(pyCGM2.NORMATIVE_DATABASE_PATH, "emg", "normalActivation.json"),
    os.path.join(pyCGM2.NORMATIVE_DATABASE_PATH, "stp", "pyCGM2_GaitRite_normaldata.xlsx"),
    os.path.join(pyCGM2.PYCGM2_APPDATA_PATH, "intellEventModels", "version0", "ic_intellevent.onnx"),
    os.path.join(pyCGM2.PYCGM2_APPDATA_PATH, "intellEventModels", "version0", "fo_intellevent.onnx"),
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "emg.settings"),
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "CGM2_3-pyCGM2.settings"),
    # Nexus pipeline templates used by pyCGM2-generate_pyCGM2_Nexus
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "vicon", "pyCGM2-CGM23-Pipeline.tpl"),
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "vicon", "pyCGM2-FLOW -CGM23-Pipeline.tpl"),
    # Word templates of the QTM CGM2 Processing
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "templates", "gaitreport_EN.docxtpl"),
    os.path.join(pyCGM2.PYCGM2_SETTINGS_FOLDER, "templates", "gaitreport_Nantes.docxtpl"),
    # QTM menu, added in QTM by the user (Project Options > Miscellaneous > Scripting)
    os.path.join(os.path.dirname(pyCGM2.__file__), "Apps", "QtmApps", "qtm-scripting", "pycgm2-scripting.py"),
]

missing = [f for f in expected if not os.path.isfile(f)]
if missing:
    raise FileNotFoundError("missing packaged files:\n" + "\n".join(missing))
print("pyCGM2", pyCGM2.__version__, "- packaged data OK")
