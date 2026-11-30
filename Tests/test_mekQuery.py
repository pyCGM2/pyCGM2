# coding: utf-8
# pytest -s --disable-pytest-warnings test_mekQuery.py
"""Tests of the MekQuery facade on an in-memory fake mimicking the moveck API."""
import numpy as np
import pytest

from pyCGM2.Mek.mek.mekQuery import MekQuery
from mekFakes import FakeGroup, FakeSet, FakeStore


@pytest.fixture
def store():
    root = FakeGroup("/")
    cond = root.g("Session 2").g("Analysis 1", {"flow-userSettings": "model: CGM2.3"}).g("Condition1")
    normalize = cond.g("Normalize")
    angles = normalize.g("Kinematics").g("Angles")
    left = angles.g("Left", {"context": "Left"})
    left.s("LHipAngles", np.zeros((101, 3)), {"unit": "deg"})
    left.s("LKneeAngles", np.zeros((101, 3)), {"unit": "deg"})
    right = angles.g("Right", {"context": "Right"})
    right.s("RHipAngles", np.zeros((101, 3)), {"unit": "deg"})
    right.s("RKneeAngles", np.full((101, 3), np.nan), {"unit": "deg"})
    emg = normalize.g("EMG")
    # moveck reads numeric attributes as 0-d arrays
    emg.s("LGASTRO", np.zeros(101), {"SampleRate": np.array(2000.0), "context": "Left"})
    cond.g("Preparation").s("Lspeed", np.array([1.1, 1.2]), {"context": "Left"})
    return FakeStore(root)


COND = "Session 2/Analysis 1/Condition1"


class Test_MekQuery:
    def test_store_and_under(self, store):
        q = MekQuery(store)
        assert q.groups().depth(max=1).paths() == ["/Session 2"]
        sub = q.under("Session 2").under("Analysis 1")
        assert sub.groups().depth(max=1).paths() == ["/Session 2/Analysis 1/Condition1"]
        with pytest.raises(KeyError):
            q.under("Session 9").paths()

    def test_kind_and_depth(self, store):
        q = MekQuery(store).under(COND)
        assert q.sets().count() == 6
        assert q.groups().depth(min=2, max=2).paths() == [
            f"/{COND}/Normalize/Kinematics", f"/{COND}/Normalize/EMG"]

    def test_name_path_regex(self, store):
        q = MekQuery(store).under(COND).sets()
        assert [n.name for n in q.named("*Knee*")] == ["LKneeAngles", "RKneeAngles"]
        assert q.match("*/Angles/Left/*").count() == 2
        assert q.regex(r"/L\w+Angles$").count() == 2

    def test_exclude_prunes(self, store):
        q = MekQuery(store).under(COND).sets()
        assert q.exclude("EMG", "Preparation").count() == 4
        assert q.exclude("*/Kinematics/Angles/Right").count() == 4
        assert q.exclude("LGASTRO").count() == 5

    def test_attributes(self, store):
        q = MekQuery(store).under(COND).sets()
        assert q.has_attr("SampleRate").paths() == [f"/{COND}/Normalize/EMG/LGASTRO"]
        assert q.where_attr(context="Left").count() == 2                  # own attribute only
        assert q.where_attr(context="Left", inherited=True).count() == 4  # + from Left group
        assert q.where_attr(SampleRate=lambda fs: fs > 1000).count() == 1
        assert q.where_attr(SampleRate=2000.0).count() == 1               # 0-d array == scalar
        assert 2000.0 in q.group_by("SampleRate")
        flow = MekQuery(store).sets().where_attr(
            {"flow-userSettings": lambda s: "CGM2.3" in s}, inherited=True)
        assert flow.count() == 6

    def test_shape_and_where(self, store):
        q = MekQuery(store).under(COND).sets()
        assert q.with_shape(None, 3).count() == 4
        assert q.with_shape(101).paths() == [f"/{COND}/Normalize/EMG/LGASTRO"]
        nan = q.where(lambda n: np.isnan(n.read()).any())
        assert nan.one().name == "RKneeAngles"

    def test_outputs(self, store):
        q = MekQuery(store).under(COND).sets().named("*Angles")
        values = q.read()
        assert len(values) == 4 and values[f"/{COND}/Normalize/Kinematics/Angles/Left/LHipAngles"].shape == (101, 3)

        by_side = q.group_by("context", inherited=True)
        assert sorted(by_side) == ["Left", "Right"]
        assert [n.name for n in by_side["Left"]] == ["LHipAngles", "LKneeAngles"]

        df = q.to_dataframe(attributes=["unit", "context"], inherited=True)
        assert list(df["context"]) == ["Left", "Left", "Right", "Right"]
        assert set(df.columns) >= {"path", "name", "kind", "depth", "shape", "unit"}

        assert MekQuery(store).sets().named("nothing").to_dataframe().empty
        assert q.first().name == "LHipAngles"
        with pytest.raises(LookupError):
            q.one()

    def test_shape_fallback(self, store, monkeypatch):
        def broken(self):
            raise SystemError("returned NULL without setting an exception")
        monkeypatch.setattr(FakeSet, "shape", broken)
        q = MekQuery(store).under(COND).sets()
        assert q.with_shape(None, 3).count() == 4
        assert q.named("LGASTRO").one().shape == (101,)

    def test_tree(self, store):
        txt = MekQuery(store).under(COND).depth(max=2).tree()
        assert txt.splitlines()[:3] == ["Normalize/", "    Kinematics/", "    EMG/"]

    def test_query_is_immutable(self, store):
        base = MekQuery(store).under(COND)
        base.sets().named("L*")
        assert base.count() == base.nodes().count()
        assert base.sets().count() == 6
