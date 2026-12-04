# -*- coding: utf-8 -*-
"""Overview of the c3d files of a QTM session folder: model outputs, gap filling, events.

The journal written by the QTM menu (:mod:`qtmJournal`) says which gap filling and event
methods the menu applied; the c3d content says what is actually there (model outputs written
by the QTM Processing, events, remaining gaps). session.xml, when present, is only read to
show the measurement type and conditions.
"""
import html
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import pyCGM2
from pyCGM2.Anomaly import anomalyDetectionProcedures, anomalyFilters
from pyCGM2.Apps.QtmApps.QtmMenu import qtmJournal
from pyCGM2.Tools import btkTools
from pyCGM2.Utils import files

LOGGER = pyCGM2.LOGGER

OVERVIEW_FILENAME = "pyCGM2-QTM-overview.html"
# trial conditions read in session.xml: (row key, session.xml field, column title)
CONDITION_FIELDS = [("task", "Task", "Task"),
                    ("shoes", "Shoes", "Shoes"),
                    ("prothesis", "Prothesis_Orthosis", "Prothesis/Orthosis"),
                    ("external_aid", "External_aid", "External aid"),
                    ("personal_aid", "Personal_aid", "Personal aid")]

COLUMNS = ([("trial", "Fichier"), ("type", "Type")]
           + [(key, title) for key, _, title in CONDITION_FIELDS]
           + [("model", "Sorties modèle (c3d)"), ("gapfill", "Gap filling"), ("events", "Events")])
NOT_APPLICABLE = "—"


def _field(section, name: str) -> Optional[str]:
    """Text of a field of the <Fields> block of a session.xml section, None if absent or empty."""
    fields = section.find("Fields", recursive=False) if section is not None else None
    node = fields.find(name, recursive=False) if fields is not None else None
    text = node.text.strip() if node is not None and node.text else ""
    return text or None


def _session_info(folder: Path) -> Dict[str, Dict[str, str]]:
    """Trial stem -> measurement type and conditions, from session.xml (empty if there is none).

    A condition missing in the Measurement section falls back to the Subsession value.
    """
    if not (folder / "session.xml").is_file():
        return {}
    xml = files.readXml(str(folder) + "\\", "session.xml")
    info = {}
    for measurement in xml.find_all("Measurement"):
        subsession = measurement.find_parent("Subsession")
        row = {"type": measurement.attrs.get("Type", "")}
        for key, field, _ in CONDITION_FIELDS:
            row[key] = _field(measurement, field) or _field(subsession, field) or ""
        info[Path(measurement.attrs["Filename"]).stem] = row
    return info


# virtual points written by the pyCGM2 models in the c3d: not measured, so not checked for gaps
MODEL_POINT = re.compile(
    r"^(\w*JC|Com_.*|CentreOfMass|fp\d+(corner\d|origin)|mid\w*|pelvisCentre|OT|C7o|HC|"
    r"[LR](VWM|MWP|CVM|HO))$")


def measured_markers(acq) -> List[str]:
    """Markers of the acquisition, without the virtual points added by the pyCGM2 models."""
    return [m for m in btkTools.GetMarkerNames(acq) if not MODEL_POINT.match(m)]


def _c3d_content(path: Path) -> Dict:
    """What the c3d contains: model outputs, events and marker gaps."""
    try:
        acq = btkTools.smartReader(str(path))
    except Exception as error:  # an unreadable file must not stop the scan
        LOGGER.logger.warning(f"{path.name}: unreadable ({error})")
        return {"readable": False, "outputs": {}, "events": 0, "gaps": None}
    labels = [acq.GetPoint(i).GetLabel() for i in range(acq.GetPointNumber())]
    procedure = anomalyDetectionProcedures.MarkerGapDetectionProcedure(measured_markers(acq))
    gaps = anomalyFilters.AnomalyDetectionFilter(acq, path.name, procedure).run()["Output"]
    return {"readable": True,
            "outputs": {kind: sum(label.endswith(suffix) for label in labels)
                        for kind, suffix in MODEL_OUTPUTS},
            "events": acq.GetEvents().GetItemNumber(),
            "gaps": gaps}


def _date(iso: Optional[str]) -> str:
    return iso.replace("T", " ")[:16] if iso else ""


def _is_static(stem: str, mtype: str) -> bool:
    return "static" in (mtype or stem).lower()


def _is_knee_calibration(stem: str, mtype: str) -> bool:
    return "knee calibration" in (mtype or stem).lower()


def _cell(text: str, state: str, short: Optional[str] = None) -> Dict:
    """A table cell; ``short`` is the compact text of the QTM terminal (default: text)."""
    return {"text": text, "state": state, "short": short if short is not None else text}


NA = _cell(NOT_APPLICABLE, "na")


# model outputs looked for in the c3d: (name, point label suffix)
MODEL_OUTPUTS = [("angles", "Angles"), ("moments", "Moment"), ("powers", "Power")]


def _model(content, static) -> Dict:
    """Model outputs present in the c3d (written by the QTM Processing)."""
    if content["gaps"] is None:
        return _cell("?", "warning")
    outputs = content["outputs"]
    if static:  # a calibrated static carries joint centres, angles are optional
        return _cell("angles" if outputs["angles"] else "—", "none")
    found = [f"{kind} ({n})" for kind, n in outputs.items() if n]
    if not found:
        return _cell("aucune (non traité)", "todo", "non traité")
    short = "+".join(kind for kind, n in outputs.items() if n)
    if not outputs["moments"]:
        return _cell(", ".join(found) + " - pas de cinétique", "warning", short + " ! pas de cinétique")
    return _cell(", ".join(found), "ok", short)


def _gapfill(entry, content) -> Dict:
    """Gap filling methods of the journal, checked against the gaps remaining in the c3d."""
    runs = entry.get("gapfill", [])
    parts = []
    for run in runs:
        markers = run.get("markers", [])
        what = ", ".join(markers) if run["method"] == "rigid" else f"{len(markers)} marqueur(s)"
        parts.append(f"{run['method']} ({what}, {_date(run['date'])})")
    methods = ", ".join(dict.fromkeys(run["method"] for run in runs))  # unique, in order

    gaps = content["gaps"]
    if gaps is None:  # unreadable c3d
        return _cell(" ; ".join(parts) or "?", "warning", methods or "?")
    remaining = gaps["GapFrames"]
    if not remaining:
        if runs:
            return _cell(" ; ".join(parts) + " - plus aucun trou", "ok", methods)
        return _cell(f"aucun trou ({len(gaps['Checked'])} marqueurs)", "ok", "aucun trou")

    total = sum(remaining.values())
    detail = ", ".join(f"{m} ({n})" for m, n in sorted(remaining.items(), key=lambda kv: -kv[1]))
    summary = f"{len(remaining)} mk, {total} frames"
    if runs:
        return _cell(" ; ".join(parts) + f" - reste des trous : {detail}", "warning",
                     f"{methods} ! reste {summary}")
    return _cell(f"trous : {detail}", "todo", f"trous ({summary})")


def _events(entry, content, applicable) -> Dict:
    if not applicable:
        return NA
    ev = entry.get("events")
    if ev:
        text = f"{ev['method']} ({ev['count']}, {_date(ev['date'])})"
        short = f"{ev['method']} ({ev['count']})"
        if ev.get("anomaly"):
            return _cell(text + " - anomalie", "warning", short + " ! anomalie")
        return _cell(text, "ok", short)
    if content["events"]:
        return _cell(f"oui ({content['events']}, hors menu : QTM ou manuel)", "ok",
                     f"oui ({content['events']}, hors menu)")
    return _cell("non", "todo")


def scan(folder: Path) -> List[Dict]:
    """One row per c3d file of the folder.

    Each cell is ``{"text", "short", "state"}``, state being
    "ok" | "todo" | "warning" | "none" | "na".
    """
    folder = Path(folder)
    journal = qtmJournal.load(folder)
    session = _session_info(folder)
    rows = []
    for path in sorted(folder.glob("*.c3d")):
        stem = path.stem
        entry = journal.get(stem, {})
        info = session.get(stem, {})  # empty: trial not referenced in session.xml
        mtype = info.get("type", "")
        content = _c3d_content(path)
        static = _is_static(stem, mtype)
        dynamic = not static and not _is_knee_calibration(stem, mtype)
        rows.append({
            "trial": _cell(path.name, "none") if content["readable"]
            else _cell(path.name + " (illisible)", "warning"),
            "type": _cell(mtype or "?", "none"),
            **{key: _cell(info.get(key) or "?", "none") for key, _, _ in CONDITION_FIELDS},
            "model": _model(content, static) if static or dynamic else NA,
            "gapfill": _gapfill(entry, content),
            "events": _events(entry, content, dynamic),
        })
    LOGGER.logger.info(f"overview: {len(rows)} c3d file(s)")
    return rows


# --------------------------------------------------------------------------- rendering
def to_text(rows: List[Dict]) -> str:
    """Compact plain-text table, for the QTM terminal (details are in the HTML page)."""
    widths = {key: max([len(title)] + [len(r[key]["short"]) for r in rows]) for key, title in COLUMNS}
    line = "-+-".join("-" * widths[key] for key, _ in COLUMNS)
    out = [" | ".join(title.ljust(widths[key]) for key, title in COLUMNS), line]
    for row in rows:
        out.append(" | ".join(row[key]["short"].ljust(widths[key]) for key, _ in COLUMNS))
    out.append("(! = à vérifier, — = sans objet ; détail et dates dans la page HTML)")
    return "\n".join(out)


STATE_STYLES = {"ok": "#e6f4ea", "todo": "#fdecea", "warning": "#fff4e5", "none": "", "na": "#f3f3f3"}


def to_html(rows: List[Dict], folder: Path) -> Path:
    """Write the HTML table in the folder and return its path."""
    folder = Path(folder)
    head = "".join(f"<th>{html.escape(title)}</th>" for _, title in COLUMNS)
    body = []
    for row in rows:
        cells = []
        for key, _ in COLUMNS:
            c = row[key]
            style = STATE_STYLES.get(c["state"], "")
            cells.append(f'<td style="background:{style}">{html.escape(c["text"])}</td>' if style
                         else f"<td>{html.escape(c['text'])}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    page = f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>pyCGM2 - {html.escape(folder.name)}</title>
<style>
 body {{ font-family: Segoe UI, sans-serif; margin: 24px; color: #222; }}
 table {{ border-collapse: collapse; font-size: 13px; }}
 th, td {{ border: 1px solid #ccc; padding: 6px 10px; text-align: left; vertical-align: top; }}
 th {{ background: #333; color: #fff; position: sticky; top: 0; }}
 .legend span {{ display: inline-block; padding: 2px 8px; margin-right: 8px; border: 1px solid #ccc; }}
</style></head><body>
<h2>pyCGM2 - état des traitements</h2>
<p>{html.escape(str(folder))}<br>scan du {datetime.now():%Y-%m-%d %H:%M}</p>
<p class="legend"><span style="background:#e6f4ea">fait</span><span style="background:#fdecea">à faire</span>
<span style="background:#fff4e5">à vérifier</span><span style="background:#f3f3f3">sans objet</span></p>
<table><thead><tr>{head}</tr></thead><tbody>
{chr(10).join(body)}
</tbody></table>
<p style="font-size:12px;color:#666">Méthodes de gap filling et d'events : journal {qtmJournal.JOURNAL_FILENAME} tenu par le menu pyCGM2 de QTM.
Sorties modèle : lues dans le c3d (calibration et fitting par le Processing QTM).
« hors menu » : constaté dans le c3d sans trace dans le journal.</p>
</body></html>"""
    path = folder / OVERVIEW_FILENAME
    path.write_text(page, encoding="utf-8")
    return path
