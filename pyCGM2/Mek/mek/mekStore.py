"""Trial-centric navigation in a moveck pipe data store.

A moveck pipe store links its groups through hashes::

    Trials/<c3d name>-<trial hash>                    raw trial (attributes Name, Hash)
    Processings/<trial hash>/<env hash>/<pipeline>/   outputs of a processing
    Environments/<env hash>/<pipeline>                parameters of the processing
    Logs/<run id>/<c3d name>-<job id>                 executions (date, status)

The *environment hash* identifies a processing configuration: running the
same pipeline with other parameters creates a new one.

This module hides the hashes and lets you navigate from the c3d name::

    store = MekStore.open(path)            # or MekStore(ds)
    trial = store.trial("jump 02.c3d")     # the ".c3d" can be omitted

    proc = trial.processing("maneck.forcePlateTests*", latest=True)
    proc.parameters                        # {'filterCutoff': 20, ...}
    proc.date                              # datetime of the last run
    proc.read("ForcePlate/FP1/F_HO^LCS")
    proc.query().sets().named("Force.Fz*").read()

    store.summary()                        # one row per (trial, processing)
"""
import datetime
import fnmatch
import re

from pyCGM2.Mek.mek import mekTools
from pyCGM2.Mek.mek.mekQuery import MekQuery, unwrap_scalar

TRIALS = "Trials"
PROCESSINGS = "Processings"
ENVIRONMENTS = "Environments"
LOGS = "Logs"
DOCUMENT_REFERENCES = "DocumentReferences"

_LINK_RE = re.compile(r"Processings/([0-9a-fA-F]+)/([0-9a-fA-F]+)")


def _child(group, name):
    """Return a sub-group, or None if it does not exist."""
    return group.retrieve_group(name) if group.exists_group(name) else None


def _walk_group(group, path):
    """Return the group at a relative path (``"a/b"``), or None."""
    for seg in [s for s in path.split("/") if s]:
        group = _child(group, seg)
        if group is None:
            return None
    return group


def _attrs(obj):
    """Attributes of a moveck object, single-element arrays unwrapped."""
    return {k: unwrap_scalar(v) for k, v in mekTools.mekAttributesToDict(obj).items()}


def _pipeline_matches(pattern, pipeline_id):
    """Glob on the pipeline id; a pattern without ``@`` also matches the id without version."""
    if pattern is None:
        return True
    if fnmatch.fnmatchcase(pipeline_id, pattern):
        return True
    return "@" not in pattern and fnmatch.fnmatchcase(pipeline_id.split("@")[0], pattern)


def _hash_matches(prefix, value):
    """Hashes can be abbreviated (prefix match, as with git)."""
    return prefix is None or value.startswith(prefix)


def _list(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return list(value)


# ---------------------------------------------------------------------- runs
class MekRun(object):
    """One execution of the pipe (a ``Logs/<run id>`` group).

    Attributes:
        id (str): Run identifier.
        attributes (dict): Raw attributes (``UsedConfigPath``, ``UsedPipelines``...).
    """

    def __init__(self, run_id, group):
        self.id = run_id
        self.group = group
        self.attributes = _attrs(group)
        self._jobs = None

    def __repr__(self):
        return f"MekRun({self.id!r}, {self.pipeline_id!r}, {self.date})"

    @property
    def path(self):
        return f"/{LOGS}/{self.id}"

    @property
    def pipeline_id(self):
        return self.attributes.get("UsedPipelineId", self.attributes.get("PiplineId"))

    @property
    def config_path(self):
        return self.attributes.get("UsedConfigPath")

    @property
    def timestamp(self):
        """int or None: Unix time of the execution."""
        ts = self.attributes.get("ExecutionTimeStamp")
        return None if ts is None else int(ts)

    @property
    def date(self):
        """datetime or None: Local date of the execution."""
        ts = self.timestamp
        return None if ts is None else datetime.datetime.fromtimestamp(ts)

    def jobs(self):
        """list of :class:`MekJob`: One job per processed trial."""
        if self._jobs is None:
            self._jobs = []
            for name in self.group.list_group_children_name():
                sub = self.group.retrieve_group(name)
                if sub.exists_attribute("TrialHash"):
                    self._jobs.append(MekJob(self, name, sub))
        return self._jobs


class MekJob(object):
    """Processing of one trial within a run (``Logs/<run id>/<c3d>-<job id>``)."""

    def __init__(self, run, name, group):
        self.run = run
        self.name = name
        self.group = group
        self.attributes = _attrs(group)
        self._links = None

    def __repr__(self):
        return f"MekJob({self.trial_name!r}, status={self.status_code}, run={self.run.date})"

    @property
    def id(self):
        return self.attributes.get("Id")

    @property
    def trial_name(self):
        return self.attributes.get("TrialName")

    @property
    def trial_hash(self):
        return self.attributes.get("TrialHash")

    @property
    def status_code(self):
        code = self.attributes.get("StatusCode")
        return None if code is None else int(code)

    @property
    def status_messages(self):
        return _list(self.attributes.get("StatusMessages"))

    @property
    def ok(self):
        """bool: True if the job ended without error (status code 0)."""
        return self.status_code == 0

    @property
    def environment_hashes(self):
        """set of str: Environment hashes written by this job.

        Read from the ``InjectedJson`` of the job tasks (``Processings/<trial>/<env>/...``).
        """
        if self._links is None:
            self._links = set()
            for node in MekQuery(self.group).groups():
                js = node.attribute("InjectedJson", default="")
                for trial_hash, env_hash in _LINK_RE.findall(str(js)):
                    if trial_hash == self.trial_hash:
                        self._links.add(env_hash)
        return self._links


# ---------------------------------------------------------------------- processings
class MekProcessing(object):
    """Outputs of one pipeline run with one environment on one trial.

    Located at ``Processings/<trial hash>/<environment hash>/<pipeline id>``.
    """

    def __init__(self, trial, environment_hash, pipeline_id, group):
        self.trial = trial
        self.environment_hash = environment_hash
        self.pipeline_id = pipeline_id
        self.group = group
        self._parameters = None

    def __repr__(self):
        date = self.date
        return (f"MekProcessing({self.trial.name!r}, {self.pipeline_id!r}, "
                f"env={self.environment_hash[:8]}, date={date})")

    @property
    def store(self):
        return self.trial.store

    @property
    def path(self):
        return f"/{PROCESSINGS}/{self.trial.hash}/{self.environment_hash}/{self.pipeline_id}"

    @property
    def pipeline_name(self):
        return self.pipeline_id.split("@")[0]

    @property
    def pipeline_version(self):
        parts = self.pipeline_id.split("@", 1)
        return parts[1] if len(parts) == 2 else None

    @property
    def parameters(self):
        """dict: Parameters of the processing (``Environments/<env hash>/<pipeline id>``)."""
        if self._parameters is None:
            env = _walk_group(self.store.root, f"{ENVIRONMENTS}/{self.environment_hash}/{self.pipeline_id}")
            self._parameters = {} if env is None else _attrs(env)
        return self._parameters

    def jobs(self):
        """list of :class:`MekJob`: Executions that wrote this processing, oldest first."""
        return [job for job in self.trial.jobs() if self.environment_hash in job.environment_hashes]

    @property
    def last_job(self):
        jobs = self.jobs()
        return jobs[-1] if jobs else None

    @property
    def date(self):
        """datetime or None: Date of the last execution."""
        job = self.last_job
        return None if job is None else job.run.date

    @property
    def ok(self):
        """bool or None: Status of the last execution (None if no log)."""
        job = self.last_job
        return None if job is None else job.ok

    def query(self):
        """:class:`MekQuery` rooted on the processing outputs (paths like ``/ForcePlate/FP1/...``)."""
        return MekQuery(self.group)

    def has(self, path):
        """bool: True if a dataset exists at the relative path."""
        parent, _, name = path.strip("/").rpartition("/")
        group = _walk_group(self.group, parent)
        return group is not None and group.exists_set(name)

    def read(self, path):
        """Read the dataset at a path relative to the processing (e.g. ``"ForcePlate/FP1/F_HO^LCS"``)."""
        parent, _, name = path.strip("/").rpartition("/")
        group = _walk_group(self.group, parent)
        if group is None or not group.exists_set(name):
            raise KeyError(f"no dataset [{path}] in {self!r}")
        return group.retrieve_set(name).read()

    def diff_parameters(self, other):
        """Compare the parameters with another processing.

        Returns:
            dict: ``{name: (self value, other value)}`` for the parameters that differ.
        """
        out = dict()
        a, b = self.parameters, other.parameters
        for name in sorted(set(a) | set(b)):
            va, vb = a.get(name), b.get(name)
            if repr(va) != repr(vb):
                out[name] = (va, vb)
        return out


# ---------------------------------------------------------------------- trials
class MekTrial(object):
    """A trial (c3d file) stored in ``Trials/<name>-<hash>``."""

    def __init__(self, store, group_name, group):
        self.store = store
        self.group_name = group_name
        self.group = group
        self.attributes = _attrs(group)
        stem, _, suffix = group_name.rpartition("-")
        self.name = self.attributes.get("Name", stem or group_name)
        self.hash = self.attributes.get("Hash", suffix)

    def __repr__(self):
        return f"MekTrial({self.name!r}, hash={self.hash[:8]})"

    @property
    def path(self):
        return f"/{TRIALS}/{self.group_name}"

    @property
    def measurement_type(self):
        return self.attributes.get("MeasurementType")

    def query(self):
        """:class:`MekQuery` rooted on the raw trial content (``Format/...``)."""
        return MekQuery(self.group)

    def processings(self, pipeline=None, environment=None):
        """List the processings of the trial, oldest first (those without log first).

        Args:
            pipeline (str, optional): Glob on the pipeline id, with or without
                version (e.g. ``"maneck.forcePlateTests*"``).
            environment (str, optional): Environment hash or prefix.
        """
        base = _walk_group(self.store.root, f"{PROCESSINGS}/{self.hash}")
        if base is None:
            return []
        out = []
        for env_hash in base.list_group_children_name():
            if not _hash_matches(environment, env_hash):
                continue
            env = base.retrieve_group(env_hash)
            for pipeline_id in env.list_group_children_name():
                if _pipeline_matches(pipeline, pipeline_id):
                    out.append(MekProcessing(self, env_hash, pipeline_id, env.retrieve_group(pipeline_id)))
        out.sort(key=lambda p: (p.date is not None, p.date or datetime.datetime.min, p.pipeline_id))
        return out

    def processing(self, pipeline=None, environment=None, latest=False):
        """Return a single processing.

        Args:
            pipeline (str, optional): Glob on the pipeline id.
            environment (str, optional): Environment hash or prefix.
            latest (bool): If several match, return the most recently run one
                instead of raising.

        Raises:
            LookupError: No match, or several matches and ``latest`` is False.
        """
        found = self.processings(pipeline, environment)
        if not found:
            raise LookupError(f"no processing for {self!r} (pipeline={pipeline}, environment={environment})")
        if len(found) > 1 and not latest:
            choices = "\n".join(f"  - {p.pipeline_id}  env={p.environment_hash}  date={p.date}" for p in found)
            raise LookupError(f"several processings for {self!r}, refine pipeline/environment "
                              f"or use latest=True:\n{choices}")
        return found[-1]

    def environment_hashes(self):
        """list of str: Environment hashes of the processings of the trial."""
        base = _walk_group(self.store.root, f"{PROCESSINGS}/{self.hash}")
        return [] if base is None else list(base.list_group_children_name())

    def jobs(self):
        """list of :class:`MekJob`: Executions of the pipe on this trial, oldest first."""
        return [job for run in self.store.runs() for job in run.jobs() if job.trial_hash == self.hash]

    def documents(self):
        """List the document references related to the trial.

        Returns:
            list of dict: ``path``, ``Id``, ``Type``, ``Signature`` and ``relates``
            (``RelatesToKey`` / ``RelatesToValues`` as a dict).
        """
        base = _child(self.store.root, DOCUMENT_REFERENCES)
        if base is None:
            return []
        out = []
        for name in base.list_group_children_name():
            attrs = _attrs(base.retrieve_group(name))
            relates = dict(zip(_list(attrs.get("RelatesToKey")), _list(attrs.get("RelatesToValues"))))
            if relates.get("TrialHash") == self.hash:
                doc = {k: v for k, v in attrs.items() if k not in ("RelatesToKey", "RelatesToValues")}
                doc["path"] = f"/{DOCUMENT_REFERENCES}/{name}"
                doc["relates"] = relates
                out.append(doc)
        return out


# ---------------------------------------------------------------------- store
class MekStore(object):
    """Entry point to navigate a moveck pipe store from trial (c3d) names.

    The store reads the file structure once (runs are cached): create a new
    ``MekStore`` after writing to the data store.

    Args:
        source: moveck ``data_store``, root ``data_group``, or
            :class:`pyCGM2.Mek.mek.mekInit.Storage`.
    """

    def __init__(self, source):
        if hasattr(source, "getStorage"):
            source = source.getStorage()
        if not hasattr(source, "list_group_children_name") and hasattr(source, "root"):
            self.ds = source
            source = source.root()
        else:
            self.ds = None
        self.root = source
        self._runs = None

    @classmethod
    def open(cls, path, update=False):
        """Open a h5 file (``import pyCGM2`` makes moveck importable)."""
        import moveck
        ds = moveck.data_store(path, moveck.data_store.update) if update else moveck.data_store(path)
        return cls(ds)

    def __repr__(self):
        return f"MekStore({len(self.trials())} trials)"

    def query(self):
        """:class:`MekQuery` on the whole store."""
        return MekQuery(self.root)

    # -- trials
    def trials(self, pattern=None):
        """List the trials, optionally filtered by a glob on the c3d name (e.g. ``"jump*"``)."""
        base = _child(self.root, TRIALS)
        if base is None:
            return []
        out = [MekTrial(self, name, base.retrieve_group(name)) for name in base.list_group_children_name()]
        if pattern is not None:
            out = [t for t in out if fnmatch.fnmatchcase(t.name, pattern)]
        return out

    def trial_names(self):
        """list of str: c3d names of the stored trials."""
        return [t.name for t in self.trials()]

    def trial(self, name, hash=None):
        """Return a trial from its c3d name (the ``.c3d`` extension can be omitted).

        Args:
            name (str): c3d file name.
            hash (str, optional): Trial hash or prefix, needed if the same c3d
                name was imported several times (modified file).

        Raises:
            LookupError: Unknown name, or ambiguous name without ``hash``.
        """
        candidates = {name, name + ".c3d"} if not name.lower().endswith(".c3d") else {name}
        found = [t for t in self.trials() if t.name in candidates and _hash_matches(hash, t.hash)]
        if not found:
            raise LookupError(f"no trial [{name}] (hash={hash}). Available: {self.trial_names()}")
        if len(found) > 1:
            raise LookupError(f"several trials [{name}], give the hash: {[t.hash for t in found]}")
        return found[0]

    def trial_by_hash(self, hash):
        """Return the trial with a given hash (or prefix)."""
        found = [t for t in self.trials() if _hash_matches(hash, t.hash)]
        if len(found) != 1:
            raise LookupError(f"{len(found)} trials match hash [{hash}]")
        return found[0]

    # -- processings / environments
    def processings(self, pipeline=None, environment=None):
        """List the processings of all trials (same filters as :meth:`MekTrial.processings`)."""
        return [p for t in self.trials() for p in t.processings(pipeline, environment)]

    def environments(self):
        """dict: ``{environment hash: {pipeline id: parameters}}``."""
        base = _child(self.root, ENVIRONMENTS)
        out = dict()
        if base is None:
            return out
        for env_hash in base.list_group_children_name():
            env = base.retrieve_group(env_hash)
            out[env_hash] = {pid: _attrs(env.retrieve_group(pid)) for pid in env.list_group_children_name()}
        return out

    # -- logs
    def runs(self):
        """list of :class:`MekRun`: Pipe executions, oldest first."""
        if self._runs is None:
            base = _child(self.root, LOGS)
            runs = []
            if base is not None:
                for name in base.list_group_children_name():
                    group = base.retrieve_group(name)
                    if group.exists_attribute("ExecutionTimeStamp"):
                        runs.append(MekRun(name, group))
            runs.sort(key=lambda r: (r.timestamp is None, r.timestamp or 0))
            self._runs = runs
        return self._runs

    # -- overview
    def summary(self):
        """pandas.DataFrame: One row per (trial, processing), trials without processing included."""
        import pandas as pd

        rows = []
        for trial in self.trials():
            procs = trial.processings()
            if not procs:
                rows.append({"trial": trial.name, "trial_hash": trial.hash,
                             "measurement": trial.measurement_type})
            for p in procs:
                jobs = p.jobs()
                rows.append({"trial": trial.name, "trial_hash": trial.hash,
                             "measurement": trial.measurement_type,
                             "pipeline": p.pipeline_id, "environment_hash": p.environment_hash,
                             "last_run": p.date, "runs": len(jobs), "ok": p.ok})
        columns = ["trial", "trial_hash", "measurement", "pipeline", "environment_hash",
                   "last_run", "runs", "ok"]
        return pd.DataFrame(rows, columns=columns)
