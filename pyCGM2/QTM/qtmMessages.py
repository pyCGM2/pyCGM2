# -*- coding: utf-8 -*-
"""Log messages of pyCGM2 shown, line after line, in the *Messages* window of QTM.

QTM (2023.1+) serves its scripting API over REST on ``http://localhost:7979``; a message is added
with ``qtm.gui.message.add_message``. While QTM runs an external program of the Processing
(project automation), it answers these requests late, or only once it is free again.

So the pyCGM2 process never posts itself: :class:`QtmMessageHandler` appends every log record to
a spool file, and a small *relay* process (this file run as a script, detached, without
pyCGM2) posts the lines to QTM one after the other, in order, waiting for QTM as long as needed.
pyCGM2 is never slowed down, and no message is lost when QTM is busy.
"""
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

DEFAULT_URL = "http://localhost:7979/api/scripting/qtm/gui/message/add_message/"
_TYPES = {logging.ERROR: "error", logging.CRITICAL: "error", logging.WARNING: "warning"}

RELAY_POLL = 0.2          # s, reading period of the spool file
RELAY_TIMEOUT = 300.0     # s, wait for QTM to answer one message
RELAY_IDLE = 600.0        # s, relay stopped if the spool does not grow (pyCGM2 killed)


class QtmMessageHandler(logging.Handler):
    """Logging handler sending every record (INFO and above) to the QTM Messages window.

    Args:
        title (str): Prefix of every message (e.g. ``"pyCGM2 Modelling"``).
        url (str, optional): REST endpoint (default: env ``PYCGM2_QTM_MESSAGE_URL`` or QTM default).
    """

    def __init__(self, title, url=None):
        super().__init__(logging.INFO)
        self.title = title
        self.url = url or os.environ.get("PYCGM2_QTM_MESSAGE_URL", DEFAULT_URL)
        fd, self.spool = tempfile.mkstemp(prefix="pyCGM2-qtm-messages-", suffix=".jsonl")
        self._file = os.fdopen(fd, "w", encoding="utf-8")
        self.relay = _start_relay(self.spool, self.url)
        if self.relay is None:  # no relay: nothing to write
            self._file.close()
            os.remove(self.spool)
            self._file = None

    def emit(self, record):
        try:
            text = record.getMessage()
            if record.exc_info:
                text += "\n" + logging.Formatter().formatException(record.exc_info)
            self.send(text, _TYPES.get(record.levelno, "info"))
        except Exception:
            self.handleError(record)

    def send(self, text, msg_type="info", title=None):
        """Send a message directly (not through the logger), e.g. the OpenSim output.

        The first line is the message, the next ones its details.
        """
        if self._file is None:
            return
        first, _, details = text.strip().partition("\n")
        first = first.strip(" -\t")
        if not first:  # separator lines (-----)
            return
        self._file.write(json.dumps([f"{title or self.title} - {first}", details, msg_type]) + "\n")
        self._file.flush()

    def close(self):
        if self._file is not None:
            self._file.write(json.dumps(None) + "\n")  # end of the messages: the relay stops
            self._file.close()
            self._file = None
        super().close()


def _start_relay(spool, url):
    """Start the relay process, detached from pyCGM2 and from the pipes of QTM."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0)  # survive the end of the QTM step
    # -I: isolated (no pyCGM2 import, no current folder in the path); the std handles are not the
    # QTM pipe, otherwise QTM would wait for the relay before going on
    command = [sys.executable, "-I", os.path.abspath(__file__), "--relay", spool, str(os.getpid()), url]
    for creationflags in (flags | breakaway, flags):
        try:
            return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, close_fds=True, creationflags=creationflags)
        except OSError:
            continue
    return None


def add_qtm_message_handler(logger, title, info_modules=None):
    """Attach a :class:`QtmMessageHandler` to ``logger`` and return it (call ``close`` at the end).

    ``info_modules`` is ignored (kept for compatibility): every line of the log is sent.
    """
    handler = QtmMessageHandler(title)
    logger.addHandler(handler)
    return handler


# --------------------------------------------------------------------------- relay process
def _process_alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return False
    code = ctypes.c_ulong()
    kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel32.CloseHandle(handle)
    return code.value == 259  # STILL_ACTIVE


def _post(url, args):
    """Post one message. False if QTM is not running (the relay stops)."""
    request = urllib.request.Request(url, data=json.dumps(args).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=RELAY_TIMEOUT) as response:
            response.read()
        return True
    except urllib.error.HTTPError:  # message refused: the next ones are posted anyway
        return True
    except (urllib.error.URLError, OSError):  # connection refused (QTM closed) or timeout
        return False


def relay(spool, pid, url):
    """Post the messages of the spool file to QTM, in order, until the end mark."""
    last_activity = time.time()
    try:
        with open(spool, encoding="utf-8") as file:
            buffer = ""
            while True:
                chunk = file.readline()
                if not chunk:
                    if time.time() - last_activity > RELAY_IDLE or (
                            not _process_alive(pid) and time.time() - last_activity > 5):
                        return
                    time.sleep(RELAY_POLL)
                    continue
                buffer += chunk
                if not buffer.endswith("\n"):  # line being written
                    continue
                line, buffer = buffer, ""
                last_activity = time.time()
                args = json.loads(line)
                if args is None:
                    return
                if not _post(url, args):
                    return
    finally:
        try:
            os.remove(spool)
        except OSError:
            pass


if __name__ == "__main__" and len(sys.argv) == 5 and sys.argv[1] == "--relay":
    relay(sys.argv[2], int(sys.argv[3]), sys.argv[4])
