"""QTM scripting module adding a pyCGM2 menu to QTM (QTM 2026.2 or later).

Install: QTM > Project Options > Miscellaneous > Scripting > add this file.

QTM runs this script with its embedded Python, which cannot import pyCGM2 (compiled
dependencies such as btk). Each command therefore:

1. exports the opened measurement to ``<measurement>.c3d`` next to the .qtm file,
2. runs ``python -m pyCGM2.Apps.QtmApps.QtmMenu.qtmMenuWorker`` with the pyCGM2
   interpreter (chosen once, stored in ``%APPDATA%/pyCGM2/qtm-menu.json``),
3. applies the json result to the opened measurement (trajectories, events).

The menu only edits trajectories and events, without session.xml: CGM calibration and
fitting run through the QTM Processing (project automation, CGMi scripts).
"""
import json
import os
import re
import subprocess
import tempfile
import time

import qtm

WORKER_MODULE = "pyCGM2.Apps.QtmApps.QtmMenu.qtmMenuWorker"
CONFIG_PATH = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "pyCGM2", "qtm-menu.json")
MENU_TEXT = "pyCGM2"
TITLE = "pyCGM2"
CREATE_NO_WINDOW = 0x08000000
LOG_LINE = re.compile(r"^\S+ \S+ - \[(\w+)\] - \S+ - \(.*?\)\.\S+\(\d+\) - (.*)$")

EVENT_COLORS = {
    "Left Foot Strike": (1, 0, 0),
    "Left Foot Off": (1, 0.6, 0.6),
    "Right Foot Strike": (0, 0, 1),
    "Right Foot Off": (0.6, 0.6, 1),
}


# --------------------------------------------------------------------------- dialogs
def _info(message):
    qtm.gui.dialog.show_message_box(TITLE, message, ["OK"], "information")


def _error(message):
    qtm.gui.dialog.show_message_box(TITLE, message, ["OK"], "error")


def _ask(message, buttons=("Yes", "No"), icon="question"):
    return qtm.gui.dialog.show_message_box(TITLE, message, list(buttons), icon)


# --------------------------------------------------------------------------- config
def _load_config():
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_config(config):
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def _choose_python():
    paths = qtm.gui.dialog.show_open_file_dialog(
        "Select the python.exe of the environment where pyCGM2 is installed",
        ["Executables (*.exe)"], False)  # QTM only accepts '*.*' or '*.<ext>' patterns
    if not paths:
        return None
    if os.path.basename(paths[0]).lower() not in ("python.exe", "pythonw.exe"):
        _error(f"{paths[0]} is not a python.exe")
        return None
    config = _load_config()
    config["python"] = paths[0]
    _save_config(config)
    print(f"[pyCGM2] python interpreter: {paths[0]}")
    return paths[0]


def _python():
    python = _load_config().get("python")
    if python and os.path.isfile(python):
        return python
    return _choose_python()


# --------------------------------------------------------------------------- worker
def _measurement_c3d():
    """Export the opened measurement to c3d next to the .qtm file and return its path."""
    if not qtm.file.is_open():
        _error("No measurement is opened.")
        return None
    path = qtm.file.get_path()
    if path is None:
        _error("Save the measurement first (the c3d is written next to the .qtm file).")
        return None
    c3d = os.path.splitext(path)[0] + ".c3d"
    qtm.file.export_c3d(c3d)
    return c3d


def _short_log_line(line):
    """'2026-.. - [INFO] - pyCGM2 - (file.py).func(12) - message' -> '[INFO] message'."""
    match = LOG_LINE.match(line)
    return f"[{match.group(1)}] {match.group(2)}" if match else line


def _stream_worker(cmd):
    """Run the worker, print its output in the QTM terminal line by line.

    Returns:
        list: the last output lines, used to report a crash.
    """
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    tail = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace", env=env,
                          creationflags=CREATE_NO_WINDOW) as proc:
        for line in proc.stdout:
            line = line.rstrip()
            if not line:
                continue
            print(f"  {_short_log_line(line)}")
            tail = (tail + [line])[-30:]
    if proc.returncode not in (0, 1):  # 1 = error reported in the json
        tail.append(f"exit code {proc.returncode}")
    return tail


def _run_worker(action, c3d, extra_args=(), target_option="--c3d"):
    """Run the pyCGM2 worker and return its json result, or None if it did not answer.

    Args:
        action: worker action.
        c3d: c3d file, or folder when target_option is "--folder".
        extra_args: other worker arguments.
        target_option: "--c3d" or "--folder".
    """
    python = _python()
    if python is None:
        return None

    fd, out = tempfile.mkstemp(prefix="pycgm2-qtm-", suffix=".json")
    os.close(fd)
    # -u: unbuffered, so the log lines reach the QTM terminal as they are emitted
    cmd = [python, "-u", "-m", WORKER_MODULE, action, target_option, c3d, "--out", out, *extra_args]
    print(f"[pyCGM2] ===== {action} - {os.path.basename(c3d)} =====")
    print(f"[pyCGM2] python : {python}")
    print("[pyCGM2] running... (QTM is busy until it ends)")
    start = time.time()
    try:
        tail = _stream_worker(cmd)
        if os.path.getsize(out) == 0:
            _error("pyCGM2 worker failed.\n\n" + "\n".join(tail))
            return None
        with open(out, encoding="utf-8") as f:
            result = json.load(f)
    finally:
        os.remove(out)

    print(f"[pyCGM2] ===== {action} {result['status']} in {time.time() - start:.1f} s =====")
    if result["status"] != "ok":
        _error(f"{result['message']}\n\nSee the log: {result.get('log', '')}")
        return None
    print(f"[pyCGM2] {result['message']}")
    print(f"[pyCGM2] log: {result.get('log', '')}")
    return result


# --------------------------------------------------------------------------- apply results
def _first_sample(result):
    """QTM sample index (0-based) of the first frame of the exported c3d.

    The c3d first frame (1-based) carries the start of the cropped measurement range,
    which the QTM timeline ranges do not reliably give.
    """
    first = result["first_frame"] - 1
    measured = qtm.gui.timeline.get_measured_range()
    print(f"[pyCGM2] c3d first frame {result['first_frame']} -> QTM sample {first} "
          f"(timeline measured range {measured['start']}-{measured['end']})")
    return first


def _find_or_add_trajectory(label):
    tid = qtm.data.object.trajectory.find_trajectory(label)
    if tid is None and ":" in label:  # c3d exported with a subject prefix
        tid = qtm.data.object.trajectory.find_trajectory(label.split(":", 1)[1])
    if tid is None:
        tid = qtm.data.object.trajectory.add_trajectory(label.split(":")[-1])
    return tid


def _apply_trajectories(result):
    """Write the worker trajectories into QTM.

    "fill" only writes frames that have no sample in QTM; "replace" overwrites the trajectory.
    """
    start = _first_sample(result)
    series = qtm.data.series._3d
    replace = result["trajectory_mode"] == "replace"
    n_written = 0
    for label, samples in result["trajectories"].items():
        tid = _find_or_add_trajectory(label)
        if replace:
            series.delete_samples(tid)
        for i, xyz in enumerate(samples):
            if xyz is None:
                continue
            index = start + i
            if not replace and series.get_sample(tid, index) is not None:
                continue
            series.set_sample(tid, index, {"position": xyz, "residual": 0.0})
            n_written += 1
    return n_written


def _apply_events(result):
    """Add the events; their time is already counted from the capture start (absolute c3d frame)."""
    _first_sample(result)  # prints the c3d / QTM frame correspondence
    for event in result["events"]:
        rgb = EVENT_COLORS.get(event["label"], (1, 0, 0))
        qtm.data.object.event.add_event({"label": event["label"],
                                         "time": event["time"],
                                         "color": qtm.utilities.color.rgb(*rgb)})
        print(f"  {event['label']:<18} frame {event['frame']:>6}  t = {event['time']:.3f} s")


def _report(result, extra=""):
    message = result["message"] + (f"\n{extra}" if extra else "")
    if result.get("anomaly"):
        message += f"\n\nAnomalies detected - check the log:\n{result['log']}"
        qtm.gui.dialog.show_message_box(TITLE, message, ["OK"], "warning")
    else:
        _info(message)


# --------------------------------------------------------------------------- commands
def _gapfill(method):
    c3d = _measurement_c3d()
    if c3d is None:
        return
    result = _run_worker("gapfill", c3d, ["--method", method])
    if result:
        n = _apply_trajectories(result)
        _report(result, f"{n} sample(s) written in QTM.")


def _gapfill_kalman():
    _gapfill("kalman")


def _gapfill_gloersen():
    _gapfill("gloersen")


def _gapfill_rigid():
    target = qtm.gui.dialog.show_string_input_dialog(TITLE, "Marker to reconstruct:", "")
    if not target:
        return
    tracking = qtm.gui.dialog.show_string_input_dialog(
        TITLE, "3 markers of the same segment, separated by spaces:", "")
    if not tracking or len(tracking.split()) != 3:
        _error("Exactly 3 tracking markers are expected.")
        return
    c3d = _measurement_c3d()
    if c3d is None:
        return
    static = qtm.gui.dialog.show_open_file_dialog(
        "Select the static c3d (segment calibration)", ["C3D files (*.c3d)"], False, os.path.dirname(c3d))
    if not static:
        return
    args = ["--target", target.strip(), "--tracking", *tracking.split(), "--static", static[0]]
    result = _run_worker("rigidfill", c3d, args)
    if result:
        n = _apply_trajectories(result)
        _report(result, f"{n} sample(s) written in QTM.")


def _events(method):
    if qtm.data.object.event.get_event_count() > 0:
        if _ask("The measurement already has events. Replace them?") != "Yes":
            return
    c3d = _measurement_c3d()
    if c3d is None:
        return
    result = _run_worker("events", c3d, ["--method", method])
    if result:
        qtm.data.object.event.clear_events()
        _apply_events(result)
        _report(result, "Check the events, then save the measurement.")


def _events_zeni():
    _events("zeni")


def _events_oconnor():
    _events("oconnor")


def _events_intellevent():
    _events("intellevent")


def _overview():
    """Table of the processing state of the c3d files of the measurement folder."""
    path = qtm.file.get_path() if qtm.file.is_open() else None
    if path is not None:
        folder = os.path.dirname(path)
    else:  # no measurement opened: pick any c3d of the folder to scan
        picked = qtm.gui.dialog.show_open_file_dialog(
            "Select a c3d of the session folder to scan", ["C3D files (*.c3d)"], False)
        if not picked:
            return
        folder = os.path.dirname(picked[0])
    result = _run_worker("overview", folder, target_option="--folder")
    if result:
        print(result["table"])
        print(f"[pyCGM2] table: {result['html']}")
        os.startfile(result["html"])


def _open_log():
    path = qtm.file.get_path() if qtm.file.is_open() else None
    log = os.path.join(os.path.dirname(path), "pyCGM2-QTM-menu.log") if path else None
    if log and os.path.isfile(log):
        os.startfile(log)
    else:
        _error("No pyCGM2 log in the folder of the opened measurement.")


# --------------------------------------------------------------------------- menu
COMMANDS = [
    # (command, function)
    ("pycgm2_gap_kalman", _gapfill_kalman),
    ("pycgm2_gap_gloersen", _gapfill_gloersen),
    ("pycgm2_gap_rigid", _gapfill_rigid),
    ("pycgm2_events_zeni", _events_zeni),
    ("pycgm2_events_oconnor", _events_oconnor),
    ("pycgm2_events_intellevent", _events_intellevent),
    ("pycgm2_overview", _overview),
    ("pycgm2_python", _choose_python),
    ("pycgm2_log", _open_log),
]


def _measurement_opened():
    return qtm.file.is_open()


def _remove_existing_menu():
    """Remove a pyCGM2 menu left by a previous load of this script."""
    for index in reversed(range(qtm.gui.get_menu_item_count(None))):
        item = qtm.gui.get_menu_item(None, index)
        if item and item.get("text") == MENU_TEXT:
            qtm.gui.delete_menu_item(None, index)


def add_menu():
    """Register the pyCGM2 commands and insert the pyCGM2 menu in QTM."""
    existing = qtm.gui.get_commands("user")
    for command, function in COMMANDS:
        if command not in existing:
            qtm.gui.add_command(command)
        try:
            qtm.gui.set_command_execute_function(command, function)
            if command not in ("pycgm2_python", "pycgm2_overview"):  # usable without a measurement
                qtm.gui.set_command_update_function(command, _measurement_opened)
        except Exception as error:
            # commands registered by a previous load keep their old callbacks until QTM restarts
            print(f"[pyCGM2] {command}: {error}")

    _remove_existing_menu()
    menu = qtm.gui.insert_menu_submenu(None, MENU_TEXT)

    gaps = qtm.gui.insert_menu_submenu(menu, "Gap filling")
    qtm.gui.insert_menu_button(gaps, "Kalman (all markers)", "pycgm2_gap_kalman")
    qtm.gui.insert_menu_button(gaps, "Gloersen (all markers)", "pycgm2_gap_gloersen")
    qtm.gui.insert_menu_button(gaps, "Rigid body (one marker)...", "pycgm2_gap_rigid")

    events = qtm.gui.insert_menu_submenu(menu, "Gait events")
    qtm.gui.insert_menu_button(events, "Zeni (kinematic)", "pycgm2_events_zeni")
    qtm.gui.insert_menu_button(events, "O'Connor (kinematic)", "pycgm2_events_oconnor")
    qtm.gui.insert_menu_button(events, "IntellEvent (deep learning)", "pycgm2_events_intellevent")
    qtm.gui.insert_menu_separator(menu)
    qtm.gui.insert_menu_button(menu, "Session overview (c3d files)", "pycgm2_overview")
    qtm.gui.insert_menu_separator(menu)
    qtm.gui.insert_menu_button(menu, "Python interpreter...", "pycgm2_python")
    qtm.gui.insert_menu_button(menu, "Open log", "pycgm2_log")


add_menu()
