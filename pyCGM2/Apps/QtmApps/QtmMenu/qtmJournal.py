# -*- coding: utf-8 -*-
"""Processing journal of a QTM session folder.

The QTM menu re-exports the c3d of the opened measurement before every action, so
nothing written in the c3d survives the next action. What the menu did to each trial
is therefore recorded in ``pyCGM2-QTM-journal.json``, in the session folder::

    {
      "<trial stem>": {
        "gapfill": [{"date", "method", "markers"}, ...],   # every run is kept
        "events":  {"date", "method", "count", "anomaly"}  # last run only
      }
    }
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict

JOURNAL_FILENAME = "pyCGM2-QTM-journal.json"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def load(folder: Path) -> Dict:
    path = Path(folder) / JOURNAL_FILENAME
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save(folder: Path, journal: Dict):
    path = Path(folder) / JOURNAL_FILENAME
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(journal, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)  # never leave a half-written journal


def record(folder: Path, trial: str, action: str, info: Dict):
    """Record an action on a trial.

    Args:
        folder: session folder.
        trial: c3d filename or stem of the trial.
        action: "gapfill" or "events".
        info: action details; the date is added.
    """
    journal = load(folder)
    entry = journal.setdefault(Path(trial).stem, {})
    info = {"date": now(), **info}
    if action == "gapfill":
        entry.setdefault("gapfill", []).append(info)
    else:
        entry[action] = info
    _save(folder, journal)
