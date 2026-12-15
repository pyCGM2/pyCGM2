# -*- coding: utf-8 -*-
"""High-level functions working on a *mek* data store (``{ipp}-storage.h5``)."""

# matplotlib.pyplot must be loaded before moveck: importing it after moveck crashes Python.
# Loading it here, before any submodule imports moveck, keeps the order right for every
# caller (detect_peaks, used by the Benedetti discrete points, imports it lazily).
import matplotlib.pyplot  # noqa: F401
