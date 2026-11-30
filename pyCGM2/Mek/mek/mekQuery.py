"""Chainable query facade to browse and filter a moveck data store.

A :class:`MekQuery` describes *what* to look for (groups and/or datasets, a
sub-tree, name or path patterns, attribute values, shapes...). Nothing is read
until the query is consumed (iteration, :meth:`MekQuery.paths`,
:meth:`MekQuery.read`, :meth:`MekQuery.to_dataframe`...).

Each filtering method returns a **new** query, so a base query can be reused::

    q = MekQuery(ds).under("Session 2/Analysis 1/Condition1/Normalize")

    angles = q.sets().match("*/Kinematics/Angles/*").where_attr(context="Left")
    angles.paths()

    q.groups().depth(max=1).paths()      # direct sub-groups only
    q.sets().exclude("EMG").count()      # skip every EMG branch
    q.sets().with_shape(None, 3).to_dataframe()

Paths are relative to the object given to the constructor and start with
``"/"`` (same convention as :func:`pyCGM2.Mek.mek.mekTools.iter_sets`).
"""
import copy
import fnmatch
import re

import numpy as np

from pyCGM2.Mek.mek import mekTools

_MISSING = object()       # "no default given" marker
_MISSING_ATTR = object()  # "attribute not found" marker

GROUP = "group"
SET = "set"


def _matches(value, expected):
    """Return True if an attribute value satisfies ``expected``.

    ``expected`` is either a callable predicate or a value compared for equality
    (arrays are compared element-wise).
    """
    if callable(expected):
        return bool(expected(value))
    value = unwrap_scalar(value)
    expected = unwrap_scalar(expected)
    if isinstance(value, np.ndarray) or isinstance(expected, np.ndarray):
        return np.array_equal(np.asarray(value), np.asarray(expected))
    return value == expected


def unwrap_scalar(value):
    """Unwrap single-element arrays (moveck reads numeric attributes as 0-d arrays)."""
    if isinstance(value, np.ndarray) and value.size == 1:
        return value.item()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _hashable(value):
    """Convert a value into something usable as a dictionary key."""
    value = unwrap_scalar(value)
    if isinstance(value, np.ndarray):
        return tuple(value.ravel().tolist())
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _glob(pattern, path, name):
    """Glob ``pattern`` against the full path if it contains ``/``, else against the name."""
    target = path if "/" in pattern else name
    return fnmatch.fnmatchcase(target, pattern)


class MekNode(object):
    """A group or a dataset found by a :class:`MekQuery`.

    Attributes:
        path (str): Path relative to the query root (e.g. ``"/Session 2/Analysis 1"``).
        name (str): Last segment of the path.
        obj: The moveck ``data_group`` or ``data_set``.
        kind (str): ``"group"`` or ``"set"``.
        depth (int): Depth relative to the traversal start (1 = direct child).
    """

    __slots__ = ("path", "name", "obj", "kind", "depth", "_lineage", "_attrs", "_shape")

    def __init__(self, path, obj, kind, depth, lineage):
        self.path = path
        self.name = path.rsplit("/", 1)[-1]
        self.obj = obj
        self.kind = kind
        self.depth = depth
        self._lineage = lineage  # groups from the query root to the parent
        self._attrs = None
        self._shape = None

    def __repr__(self):
        return f"MekNode({self.kind}, {self.path!r})"

    @property
    def is_group(self):
        return self.kind == GROUP

    @property
    def is_set(self):
        return self.kind == SET

    @property
    def parent_path(self):
        """str: Path of the parent group (``""`` for the query root)."""
        return self.path.rsplit("/", 1)[0]

    @property
    def attributes(self):
        """dict: Attributes of the node (read once, then cached)."""
        if self._attrs is None:
            self._attrs = mekTools.mekAttributesToDict(self.obj)
        return self._attrs

    def attribute(self, name, default=_MISSING, inherited=False):
        """Return the value of an attribute.

        Args:
            name (str): Attribute name.
            default: Value returned if the attribute is missing. If not given,
                a ``KeyError`` is raised.
            inherited (bool): If True and the node does not carry the attribute,
                look it up on the parent groups (closest first).
        """
        if name in self.attributes:
            return self.attributes[name]
        if inherited:
            for group in reversed(self._lineage):
                if group.exists_attribute(name):
                    return group.retrieve_attribute(name).read()
        if default is _MISSING:
            raise KeyError(f"attribute [{name}] not found on [{self.path}]")
        return default

    def has_attribute(self, name, inherited=False):
        """bool: True if the attribute exists on the node (or on a parent if ``inherited``)."""
        return self.attribute(name, default=_MISSING_ATTR, inherited=inherited) is not _MISSING_ATTR

    @property
    def shape(self):
        """tuple or None: Shape of a dataset, None for a group (cached).

        Falls back on the shape of the read values when ``data_set.shape()``
        fails (it raises ``SystemError`` with some moveck versions).
        """
        if not self.is_set:
            return None
        if self._shape is None:
            try:
                self._shape = tuple(self.obj.shape())
            except SystemError:
                self._shape = tuple(np.shape(self.obj.read()))
        return self._shape

    def read(self):
        """Read the values of a dataset.

        Raises:
            TypeError: If the node is a group.
        """
        if not self.is_set:
            raise TypeError(f"[{self.path}] is a group, it has no values")
        return self.obj.read()


class MekQuery(object):
    """Chainable, lazy query over a moveck data store.

    Args:
        source: moveck ``data_store`` or ``data_group`` used as query root.
    """

    def __init__(self, source):
        if not hasattr(source, "list_group_children_name") and hasattr(source, "root"):
            source = source.root()
        self._root = source
        self._kind = None          # None = groups and sets
        self._under = []           # path segments of the traversal start
        self._min_depth = None
        self._max_depth = None
        self._prune = []           # glob patterns: excluded groups are not visited
        self._path_filters = []    # cheap predicates (path, name) -> bool
        self._node_filters = []    # predicates MekNode -> bool (attributes, data...)

    # ------------------------------------------------------------------ helpers
    def _clone(self):
        new = copy.copy(self)
        new._under = list(self._under)
        new._prune = list(self._prune)
        new._path_filters = list(self._path_filters)
        new._node_filters = list(self._node_filters)
        return new

    def __repr__(self):
        start = "/" + "/".join(self._under)
        return (f"MekQuery(kind={self._kind or 'all'}, under={start!r}, "
                f"depth=({self._min_depth}, {self._max_depth}), exclude={self._prune}, "
                f"filters={len(self._path_filters) + len(self._node_filters)})")

    # ------------------------------------------------------------------ scope
    def groups(self):
        """Keep groups only."""
        new = self._clone()
        new._kind = GROUP
        return new

    def sets(self):
        """Keep datasets only."""
        new = self._clone()
        new._kind = SET
        return new

    def nodes(self):
        """Keep both groups and datasets (default)."""
        new = self._clone()
        new._kind = None
        return new

    def under(self, path):
        """Start the traversal from a sub-group (chained calls are concatenated).

        Args:
            path (str): Group path relative to the current start, e.g. ``"Session 2/Analysis 1"``.
        """
        new = self._clone()
        new._under += [seg for seg in path.split("/") if seg]
        return new

    def depth(self, min=None, max=None):
        """Restrict the depth of the results, relative to the traversal start.

        Depth 1 is a direct child. ``max`` also stops the recursion.
        """
        new = self._clone()
        new._min_depth = min
        new._max_depth = max
        return new

    def exclude(self, *patterns):
        """Skip groups (and their whole sub-tree) and datasets matching glob patterns.

        A pattern containing ``/`` is matched against the full path, otherwise
        against the node name (e.g. ``"EMG"``, ``"*Temp*"``, ``"*/Extraction"``).
        """
        new = self._clone()
        new._prune += list(patterns)
        return new

    # ------------------------------------------------------------------ path filters
    def named(self, *patterns):
        """Keep nodes whose name matches one of the glob patterns (e.g. ``"L*Angles"``)."""
        new = self._clone()
        new._path_filters.append(
            lambda path, name: any(fnmatch.fnmatchcase(name, p) for p in patterns))
        return new

    def match(self, pattern):
        """Keep nodes whose full path matches a glob pattern.

        ``*`` also matches ``/``, so ``"*/Angles/*"`` matches at any depth.
        """
        new = self._clone()
        new._path_filters.append(lambda path, name: fnmatch.fnmatchcase(path, pattern))
        return new

    def regex(self, pattern):
        """Keep nodes whose full path contains a match of a regular expression."""
        compiled = re.compile(pattern)
        new = self._clone()
        new._path_filters.append(lambda path, name: compiled.search(path) is not None)
        return new

    # ------------------------------------------------------------------ node filters
    def has_attr(self, *names, inherited=False):
        """Keep nodes carrying all the given attributes."""
        new = self._clone()
        new._node_filters.append(
            lambda node: all(node.has_attribute(n, inherited=inherited) for n in names))
        return new

    def where_attr(self, criteria=None, inherited=False, **kwargs):
        """Keep nodes whose attributes satisfy all the criteria.

        Each criterion is either a value (equality) or a callable predicate.
        Use the ``criteria`` dictionary for names that are not valid Python
        identifiers (e.g. ``"flow-userSettings"``).

        Examples::

            q.where_attr(context="Left")
            q.where_attr(SampleRate=lambda fs: fs > 1000)
            q.where_attr({"flow-userSettings": lambda s: "CGM2.3" in s})
            q.where_attr(context="Left", inherited=True)   # attribute set on a parent group
        """
        allCriteria = dict(criteria or {})
        allCriteria.update(kwargs)

        def predicate(node):
            for name, expected in allCriteria.items():
                value = node.attribute(name, default=_MISSING_ATTR, inherited=inherited)
                if value is _MISSING_ATTR or not _matches(value, expected):
                    return False
            return True

        new = self._clone()
        new._node_filters.append(predicate)
        return new

    def with_shape(self, *dims):
        """Keep datasets with a given shape; ``None`` is a wildcard.

        Example: ``with_shape(None, 3)`` keeps (n x 3) datasets.
        """
        def predicate(node):
            shape = node.shape
            return (shape is not None and len(shape) == len(dims)
                    and all(d is None or d == s for d, s in zip(dims, shape)))

        new = self._clone()
        new._node_filters.append(predicate)
        return new

    def where(self, predicate):
        """Keep nodes for which ``predicate(node)`` is True (``node`` is a :class:`MekNode`).

        Example: ``q.sets().where(lambda n: np.isnan(n.read()).any())``
        """
        new = self._clone()
        new._node_filters.append(predicate)
        return new

    # ------------------------------------------------------------------ traversal
    def _start(self):
        group = self._root
        lineage = []
        path = ""
        for seg in self._under:
            if not group.exists_group(seg):
                raise KeyError(f"group [{path}/{seg}] not found")
            lineage.append(group)
            group = group.retrieve_group(seg)
            path += "/" + seg
        return group, path, lineage

    def _is_pruned(self, path, name):
        return any(_glob(p, path, name) for p in self._prune)

    def _accept(self, node):
        if self._kind is not None and node.kind != self._kind:
            return False
        if self._min_depth is not None and node.depth < self._min_depth:
            return False
        if not all(f(node.path, node.name) for f in self._path_filters):
            return False
        return all(f(node) for f in self._node_filters)

    def _walk(self, group, prefix, lineage, depth):
        childDepth = depth + 1
        childLineage = lineage + [group]

        if self._kind != GROUP:
            for name in group.list_set_children_name():
                path = f"{prefix}/{name}"
                if self._is_pruned(path, name):
                    continue
                node = MekNode(path, group.retrieve_set(name), SET, childDepth, childLineage)
                if self._accept(node):
                    yield node

        for name in group.list_group_children_name():
            path = f"{prefix}/{name}"
            if self._is_pruned(path, name):
                continue
            subGroup = group.retrieve_group(name)
            node = MekNode(path, subGroup, GROUP, childDepth, childLineage)
            if self._accept(node):
                yield node
            if self._max_depth is None or childDepth < self._max_depth:
                yield from self._walk(subGroup, path, childLineage, childDepth)

    def __iter__(self):
        group, path, lineage = self._start()
        return self._walk(group, path, lineage, 0)

    # ------------------------------------------------------------------ outputs
    def paths(self):
        """list of str: Paths of the matching nodes."""
        return [node.path for node in self]

    def count(self):
        """int: Number of matching nodes."""
        return sum(1 for _ in self)

    def first(self, default=None):
        """Return the first matching :class:`MekNode`, or ``default``."""
        return next(iter(self), default)

    def one(self):
        """Return the single matching :class:`MekNode`.

        Raises:
            LookupError: If there is no match or more than one.
        """
        it = iter(self)
        node = next(it, None)
        if node is None:
            raise LookupError(f"no node matches {self!r}")
        other = next(it, None)
        if other is not None:
            raise LookupError(f"several nodes match {self!r}: {node.path}, {other.path}, ...")
        return node

    def read(self):
        """dict: Values of the matching datasets, by path (groups are ignored)."""
        return {node.path: node.read() for node in self if node.is_set}

    def attributes(self, inherited=False, names=None):
        """dict: Attributes of the matching nodes, by path.

        Args:
            inherited (bool): Complete with attributes of the parent groups
                (only for the names given in ``names``).
            names (list, optional): Attribute names to keep. All by default.
        """
        out = dict()
        for node in self:
            if names is None:
                out[node.path] = dict(node.attributes)
            else:
                out[node.path] = {n: node.attribute(n, default=None, inherited=inherited)
                                  for n in names}
        return out

    def group_by(self, key, inherited=False):
        """Group the matching nodes.

        Args:
            key (str or callable): Attribute name, or function ``node -> key``.
            inherited (bool): Look the attribute up on parent groups.

        Returns:
            dict: Lists of :class:`MekNode` by key (``None`` if the attribute is missing).
        """
        out = dict()
        for node in self:
            if callable(key):
                k = key(node)
            else:
                k = node.attribute(key, default=None, inherited=inherited)
            out.setdefault(_hashable(k), []).append(node)
        return out

    def to_dataframe(self, attributes=True, inherited=False, shapes=True):
        """Build an inventory of the matching nodes.

        Args:
            attributes (bool or list): True for all attributes, a list of names
                to select some, False for none.
            inherited (bool): Look the selected attributes up on parent groups
                (only when ``attributes`` is a list).
            shapes (bool): Fill the ``shape`` column. With some moveck versions
                this reads every dataset; set False for a fast inventory.

        Returns:
            pandas.DataFrame: One row per node with ``path``, ``name``, ``kind``,
            ``depth``, ``shape`` and attribute columns (prefixed by ``attr_`` if
            they clash with these names).
        """
        import pandas as pd

        base = ("path", "name", "kind", "depth", "shape")
        rows = []
        for node in self:
            row = {"path": node.path, "name": node.name, "kind": node.kind,
                   "depth": node.depth, "shape": node.shape if shapes else None}
            if attributes is True:
                attrs = node.attributes
            elif attributes:
                attrs = {n: node.attribute(n, default=None, inherited=inherited)
                         for n in attributes}
            else:
                attrs = {}
            for k, v in attrs.items():
                row["attr_" + k if k in base else k] = v
            rows.append(row)
        return pd.DataFrame(rows, columns=None if rows else list(base))

    def tree(self, show_shape=True):
        """str: Indented view of the matching nodes (best with no or few filters).

        ``show_shape`` may read every dataset with some moveck versions.
        """
        lines = []
        for node in self:
            indent = "    " * (node.depth - 1)
            if node.is_group:
                lines.append(f"{indent}{node.name}/")
            else:
                suffix = f"  {node.shape}" if show_shape else ""
                lines.append(f"{indent}{node.name}{suffix}")
        return "\n".join(lines)
