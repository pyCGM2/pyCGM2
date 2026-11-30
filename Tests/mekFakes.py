# coding: utf-8
"""In-memory fakes mimicking the moveck API (data_group / data_set / data_store), for tests."""
import numpy as np


class _Attr:
    def __init__(self, value):
        self._value = value

    def read(self):
        return self._value


class FakeSet:
    def __init__(self, name, values, attrs=None):
        self._name = name
        self._values = np.asarray(values)
        self._attrs = dict(attrs or {})

    def name(self):
        return self._name

    def list_attributes_name(self):
        return list(self._attrs)

    def exists_attribute(self, name):
        return name in self._attrs

    def retrieve_attribute(self, name):
        return _Attr(self._attrs[name])

    def shape(self):
        return list(self._values.shape)

    def read(self):
        return self._values


class FakeGroup:
    def __init__(self, name, attrs=None):
        self._name = name
        self._attrs = dict(attrs or {})
        self._groups = {}
        self._sets = {}

    # builders
    def g(self, name, attrs=None):
        """Get or create a sub-group (attributes are merged)."""
        if name not in self._groups:
            self._groups[name] = FakeGroup(name)
        self._groups[name]._attrs.update(attrs or {})
        return self._groups[name]

    def s(self, name, values, attrs=None):
        self._sets[name] = FakeSet(name, values, attrs)
        return self

    # moveck API
    def name(self):
        return self._name

    def list_group_children_name(self):
        return list(self._groups)

    def list_set_children_name(self):
        return list(self._sets)

    def list_attributes_name(self):
        return list(self._attrs)

    def exists_group(self, name):
        return name in self._groups

    def exists_set(self, name):
        return name in self._sets

    def exists_attribute(self, name):
        return name in self._attrs

    def retrieve_attribute(self, name):
        return _Attr(self._attrs[name])

    def retrieve_group(self, name):
        return self._groups[name]

    def retrieve_set(self, name):
        return self._sets[name]


class FakeStore:
    def __init__(self, root):
        self._root = root

    def root(self):
        return self._root


