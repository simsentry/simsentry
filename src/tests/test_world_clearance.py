# SPDX-License-Identifier: MIT
"""Tests for ``simsentry.eval.world_clearance``: clearance measured from the world, not a sensor."""

from __future__ import annotations

import json
import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

import simsentry
from simsentry.eval.world_clearance import (
    ACTOR_RECORD_NAME,
    ActorBody,
    ActorTrack,
    GapBound,
    PlanBody,
    _separation,
    measure_world_clearance,
    read_actor_tracks,
    static_bodies,
)
from simsentry.scenarios.loader import load_seed
from simsentry.worlds.generator import generate_sdf, params_from_seed

_SEEDS = sorted((Path(simsentry.__file__).parent / "scenarios").rglob("wh_nav_*.yaml"))

# A 0.4 m square robot centered on its base frame.
_SQUARE = [(0.2, 0.2), (-0.2, 0.2), (-0.2, -0.2), (0.2, -0.2)]


def _track(*poses: tuple[float, float, float, float]) -> list[tuple[float, ...]]:
    return [(t, x, y, yaw, 0.0) for t, x, y, yaw in poses]


def _box(name: str, x: float, y: float, sx: float, sy: float, yaw: float = 0.0) -> PlanBody:
    return PlanBody(name=name, shape="box", x=x, y=y, yaw=yaw, size_x=sx, size_y=sy)


def _measure(track, statics=(), actors=(), window=(None, None)):
    return measure_world_clearance(track, "ground-truth", _SQUARE, window, statics, actors)


class TestStaticBodies:
    @pytest.mark.parametrize("seed_path", _SEEDS, ids=lambda p: p.stem)
    def test_every_shipped_seed_gives_its_bodies(self, seed_path: Path) -> None:
        bodies = static_bodies(load_seed(seed_path))
        assert len(bodies) >= 4
        assert all(b.name and b.name != "ground_plane" for b in bodies)

    @pytest.mark.parametrize("seed_path", _SEEDS, ids=lambda p: p.stem)
    def test_every_shipped_static_body_rises_from_the_floor(self, seed_path: Path) -> None:
        """A body hanging above the floor would read as an obstacle the robot drives under."""
        world = ET.fromstring(generate_sdf(params_from_seed(load_seed(seed_path)))).find("world")
        for model in world.findall("model"):
            if model.findtext("static", "").strip() != "true":
                continue
            z = float(model.findtext("pose", "0 0 0 0 0 0").split()[2])
            for shape in model.iter("box"):
                height = float(shape.findtext("size").split()[2])
                if z + height / 2.0 > 1e-6:
                    assert z - height / 2.0 == pytest.approx(0.0, abs=1e-6), model.get("name")
            for shape in model.iter("cylinder"):
                height = float(shape.findtext("length"))
                assert z - height / 2.0 == pytest.approx(0.0, abs=1e-6), model.get("name")

    def test_matches_the_world_the_engine_loads(self) -> None:
        """Every static box above the floor in the SDF is one body, at its pose and size."""
        seed = load_seed(_SEEDS[0])
        world = ET.fromstring(generate_sdf(params_from_seed(seed))).find("world")
        expected = set()
        for model in world.findall("model"):
            box = model.find("link/collision/geometry/box")
            if model.findtext("static", "").strip() != "true" or box is None:
                continue
            x, y, z, *_, yaw = (float(v) for v in model.findtext("pose").split())
            sx, sy, sz = (float(v) for v in box.findtext("size").split())
            if z + sz / 2.0 > 1e-6:
                expected.add(
                    (model.get("name"), round(x, 6), round(y, 6), round(sx, 6), round(sy, 6))
                )
        got = {
            (b.name, round(b.x, 6), round(b.y, 6), round(b.size_x, 6), round(b.size_y, 6))
            for b in static_bodies(seed)
            if b.shape == "box"
        }
        assert got == expected


def _held(*poses: tuple[float, float, float, float]) -> list[tuple[float, ...]]:
    """Return record entries that hold each ``(t_s, x, y, yaw)`` still from its stamp."""
    return [(t_s, x, y, yaw, 0.0, 0.0, 0.0, t_s, t_s) for t_s, x, y, yaw in poses]


class TestReadActorTracks:
    """The gate reads an actor record only when it holds every applied pose."""

    @staticmethod
    def _write(tmp_path: Path, **overrides) -> Path:
        log = {
            "dynamic_actor_0": [
                [10.0, 1.0, 2.0, 0.0, 0.05, 0.0, 0.0, 10.003, 10.003],
                [20.0, 1.5, 2.0, 0.0, 0.0, 0.0, 0.0, 20.0, 20.0],
            ],
            "bodies": {
                "dynamic_actor_0": {
                    "type": "human",
                    "shape": "cylinder",
                    "radius_m": 0.3,
                    "height_m": 1.8,
                }
            },
            "unrecorded_updates": {"dynamic_actor_0": []},
            "closed": True,
        }
        log.update(overrides)
        (tmp_path / ACTOR_RECORD_NAME).write_text(json.dumps(log), encoding="utf-8")
        return tmp_path

    def test_a_seed_without_actors_needs_no_record(self, tmp_path: Path) -> None:
        assert read_actor_tracks(tmp_path, 0) == ([], None)

    def test_a_closed_record_gives_each_actor(self, tmp_path: Path) -> None:
        tracks, reason = read_actor_tracks(self._write(tmp_path), 1)
        assert reason is None
        assert tracks[0].name == "dynamic_actor_0"
        assert tracks[0].body.radius_m == 0.3
        assert tracks[0].poses == [
            (10.0, 1.0, 2.0, 0.0, 0.05, 0.0, 0.0, 10.003, 10.003),
            (20.0, 1.5, 2.0, 0.0, 0.0, 0.0, 0.0, 20.0, 20.0),
        ]
        assert tracks[0].unplaced_s == []

    def test_an_entry_without_its_velocity_gives_a_reason(self, tmp_path: Path) -> None:
        path = self._write(tmp_path, dynamic_actor_0=[[10.0, 1.0, 2.0, 0.0]])
        assert read_actor_tracks(path, 1) == (
            [],
            "the actors' record contains an entry for dynamic_actor_0 without its velocity and the times it took effect",
        )

    def test_a_missing_record_gives_a_reason(self, tmp_path: Path) -> None:
        assert read_actor_tracks(tmp_path, 1) == ([], "the actors' record was not written")

    def test_an_unclosed_record_gives_a_reason(self, tmp_path: Path) -> None:
        _, reason = read_actor_tracks(self._write(tmp_path, closed=False), 1)
        assert reason == "the actors' record was not closed, so it may miss the last poses"

    def test_an_unplaced_update_reaches_the_track_with_its_stamp(self, tmp_path: Path) -> None:
        directory = self._write(tmp_path, unrecorded_updates={"dynamic_actor_0": [15.0, 25.0]})
        tracks, reason = read_actor_tracks(directory, 1)
        assert reason is None
        assert tracks[0].unplaced_s == [15.0, 25.0]

    def test_a_read_that_is_not_a_finite_number_reaches_the_track_with_its_stamp(
        self, tmp_path: Path
    ) -> None:
        reads = {"dynamic_actor_0": [[12.0, 1.0, 2.0], [13.0, math.nan, 2.0]]}
        tracks, reason = read_actor_tracks(self._write(tmp_path, reads=reads), 1)
        assert reason is None
        assert tracks[0].broken_reads_s == [13.0]

    def test_a_missing_actor_gives_a_reason(self, tmp_path: Path) -> None:
        _, reason = read_actor_tracks(self._write(tmp_path), 2)
        assert reason == "the actors' record contains no poses for dynamic_actor_1"


class TestMeasure:
    def test_reads_the_gap_to_a_box(self) -> None:
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), [_box("rack", 1.2, 0.0, 1.0, 4.0)])
        # Robot face at x 0.2, rack face at x 0.7.
        assert reading.min_clearance_m == pytest.approx(0.5)
        assert reading.body == "rack"
        assert reading.stamp_s == 1.0
        assert reading.skip_reason is None

    def test_reads_the_corner_of_a_yawed_box(self) -> None:
        corner_x = 2.0 - math.sqrt(2.0) / 2.0
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0)), [_box("crate", 2.0, 0.0, 1.0, 1.0, math.pi / 4)]
        )
        assert reading.min_clearance_m == pytest.approx(corner_x - 0.2, abs=1e-4)

    def test_reads_the_gap_to_a_circle(self) -> None:
        post = PlanBody(name="post", shape="circle", x=0.0, y=1.0, radius=0.3)
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), [post])
        assert reading.min_clearance_m == pytest.approx(0.5)

    def test_an_overlap_reads_below_zero(self) -> None:
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), [_box("rack", 0.5, 0.0, 1.0, 1.0)])
        assert reading.min_clearance_m == pytest.approx(-0.2)

    def test_crossing_edges_with_no_vertex_inside_read_at_most_zero(self) -> None:
        """A long thin divider through the middle of a long thin robot has no vertex inside it."""
        reading = measure_world_clearance(
            _track((1.0, 0.0, 0.0, 0.0)),
            "ground-truth",
            [(1.0, 0.05), (-1.0, 0.05), (-1.0, -0.05), (1.0, -0.05)],
            (None, None),
            [_box("divider", 0.0, 0.0, 0.1, 2.0)],
            [],
        )
        assert reading.min_clearance_m <= 0.0

    @staticmethod
    def _beside(rack_x: float) -> float | None:
        """Return the reading to a rack whose face lies exactly on the line of the robot's side."""
        square = [(0.25, 0.25), (-0.25, 0.25), (-0.25, -0.25), (0.25, -0.25)]
        rack = [_box("rack", rack_x, 0.75, 1.0, 1.0)]
        track = _track((1.0, 0.0, 0.0, 0.0))
        return measure_world_clearance(track, "s", square, (None, None), rack, []).min_clearance_m

    def test_collinear_edges_apart_read_their_gap(self) -> None:
        # Robot corner (0.25, 0.25), rack corner (0.5, 0.25), both faces on the line y 0.25.
        assert self._beside(1.0) == pytest.approx(0.25)

    def test_collinear_edges_that_overlap_read_zero(self) -> None:
        assert self._beside(0.5) == pytest.approx(0.0)

    def test_the_robot_turns_with_its_yaw(self) -> None:
        long_robot = [(0.5, 0.1), (-0.5, 0.1), (-0.5, -0.1), (0.5, -0.1)]
        rack = [_box("rack", 0.0, 1.0, 4.0, 0.2)]
        across = measure_world_clearance(
            _track((1.0, 0.0, 0.0, math.pi / 2)), "s", long_robot, (None, None), rack, []
        )
        along = measure_world_clearance(
            _track((1.0, 0.0, 0.0, 0.0)), "s", long_robot, (None, None), rack, []
        )
        assert across.min_clearance_m == pytest.approx(0.4)
        assert along.min_clearance_m == pytest.approx(0.8)

    def test_reads_only_the_window(self) -> None:
        track = _track((1.0, 0.0, 0.0, 0.0), (2.0, 0.6, 0.0, 0.0), (3.0, 0.0, 0.0, 0.0))
        rack = [_box("rack", 1.2, 0.0, 1.0, 4.0)]
        reading = _measure(track, rack, window=(1.0, 1.5))
        assert reading.min_clearance_m == pytest.approx(0.5)
        assert [t for t, _ in reading.samples] == [1.0]

    def test_no_sample_in_the_window_gives_a_reason(self) -> None:
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0)), [_box("rack", 1.2, 0.0, 1.0, 4.0)], window=(2.0, 3.0)
        )
        assert reading.min_clearance_m is None
        assert reading.skip_reason == "no world-frame track sample in the window"

    def test_a_moving_entry_carries_the_actor_from_its_apply_time(self) -> None:
        """Set at x=5 and moved at -2 m/s from t=0.25, the pedestrian is at x=1.5 at t=2."""
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[(0.2, 5.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.25, 0.25)],
        )
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)), actors=[human])
        # At t=1 the pedestrian is at x=3.5 and at t=2 at x=1.5, 1.0 m off the robot's face.
        assert [round(v, 6) for _, v in reading.samples] == [3.0, 1.0]

    def test_until_its_apply_time_an_entry_leaves_the_actor_on_the_last_carry(self) -> None:
        """Set at t=1.0 and applied at t=1.004, the new pose takes over only from the time the engine applied it."""
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[
                (0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.004, 1.004),
            ],
        )
        reading = _measure(_track((1.002, 0.0, 0.0, 0.0), (1.006, 0.0, 0.0, 0.0)), actors=[human])
        assert [round(v, 6) for _, v in reading.samples] == [3.498, 1.5]

    def test_before_its_first_entry_an_actor_holds_that_entrys_pose(self) -> None:
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[(5.0, 3.0, 0.0, 0.0, -1.0, 0.0, 0.0, 5.0, 5.0)],
        )
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), actors=[human])
        assert reading.min_clearance_m == pytest.approx(2.5)

    def test_an_entry_with_a_velocity_that_is_not_finite_gives_no_reading(self) -> None:
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[
                (0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (1.5, 5.0, 0.0, 0.0, math.nan, 0.0, 0.0, 1.5, 1.5),
            ],
        )
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)), actors=[human])
        assert reading.min_clearance_m is None
        assert reading.skip_reason == (
            "the actors' record contains a pose for dynamic_actor_0 at t=1.5 s that is not a finite number"
        )

    @staticmethod
    def _misread(read_s: float) -> ActorTrack:
        return ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=_held((0.0, 5.0, 0.0, 0.0)),
            broken_reads_s=[read_s],
        )

    def test_a_read_that_is_not_a_finite_number_inside_the_window_gives_no_reading(self) -> None:
        """The engine held the actor at no known pose then, so the gate cannot measure the run."""
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)), actors=[self._misread(1.5)]
        )
        assert reading.min_clearance_m is None
        assert reading.skip_reason == (
            "the actors' record contains a reading of dynamic_actor_0 at t=1.5 s that is not a finite number"
        )

    def test_a_read_that_is_not_a_finite_number_inside_the_window_before_a_sample_gives_no_reading(
        self,
    ) -> None:
        for read_s in (0.95, 1.0, 2.05):
            reading = _measure(
                _track((1.0, 0.0, 0.0, 0.0), (1.5, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)),
                actors=[self._misread(read_s)],
                window=(0.9, 2.1),
            )
            assert reading.min_clearance_m is None, read_s

    def test_a_read_that_is_not_a_finite_number_after_the_window_changes_nothing(self) -> None:
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)), actors=[self._misread(2.5)]
        )
        assert reading.min_clearance_m == pytest.approx(4.5)

    def test_an_actor_holds_each_applied_pose_until_the_next(self) -> None:
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=_held((0.0, 5.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.0)),
        )
        track = _track(
            (1.0, 0.0, 0.0, 0.0), (1.4, 0.0, 0.0, 0.0), (1.9, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0)
        )
        reading = _measure(track, actors=[human])
        assert [round(v, 4) for _, v in reading.samples] == [4.5, 4.5, 4.5, 0.5]
        assert reading.body == "dynamic_actor_0 (human)"
        assert reading.stamp_s == 2.0

    def test_an_actor_stands_at_its_first_pose_before_its_record(self) -> None:
        robot_actor = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="robot", shape="cylinder", radius_m=0.2, height_m=0.5),
            poses=_held((5.0, 1.0, 0.0, 0.0)),
        )
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), actors=[robot_actor])
        assert reading.min_clearance_m == pytest.approx(0.6)

    @staticmethod
    def _human(unplaced_s: list[float]) -> ActorTrack:
        return ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=_held((0.0, 5.0, 0.0, 0.0), (0.5, 5.0, 0.0, 0.0), (2.0, 1.0, 0.0, 0.0)),
            unplaced_s=unplaced_s,
        )

    @staticmethod
    def _still(*times: float) -> list[tuple[float, ...]]:
        return _track(*[(t, 0.0, 0.0, 0.0) for t in times])

    def test_an_unplaced_update_outside_the_samples_still_reads(self) -> None:
        track = self._still(1.0, 1.4, 1.8, 2.2)
        reading = _measure(track, actors=[self._human([0.2, 30.0])])
        assert reading.skip_reason is None
        assert reading.min_clearance_m == pytest.approx(0.5)

    def test_an_unplaced_update_before_a_sample_gives_a_reason(self) -> None:
        reading = _measure(self._still(1.0, 1.4, 1.8, 2.2), actors=[self._human([1.2])])
        assert reading.min_clearance_m is None
        assert reading.skip_reason == (
            "the actors' record contains no pose for dynamic_actor_0 from t=1.2 s to t=2.0 s"
        )

    def test_an_unplaced_update_after_the_last_entry_lasts_to_the_end(self) -> None:
        reading = _measure(self._still(1.0, 1.4, 1.8, 2.2, 2.6, 3.0), actors=[self._human([2.5])])
        assert reading.skip_reason == (
            "the actors' record contains no pose for dynamic_actor_0 from t=2.5 s"
        )

    def test_an_unplaced_update_at_an_entry_stamp_is_covered_by_it(self) -> None:
        reading = _measure(self._still(1.0, 1.4, 1.8, 2.2), actors=[self._human([0.5])])
        assert reading.skip_reason is None

    def test_a_box_actor_turned_by_a_number_that_is_not_finite_gives_a_reason(self) -> None:
        cart = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="cart", shape="box", size_m=[1.0, 1.0, 1.0]),
            poses=_held((0.0, 0.0, 0.0, math.nan)),
        )
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0)), [_box("rack", 1.2, 0.0, 1.0, 4.0)], actors=[cart]
        )
        assert reading.min_clearance_m is None
        assert reading.skip_reason == "a pose at t=1.0 s is not a finite number"

    def test_a_pose_that_is_not_a_number_gives_a_reason(self) -> None:
        track = _track((1.0, 0.0, 0.0, 0.0), (1.1, math.nan, 0.0, 0.0))
        reading = _measure(track, [_box("rack", 1.2, 0.0, 1.0, 4.0)])
        assert reading.min_clearance_m is None
        assert reading.skip_reason == "a pose at t=1.1 s is not a finite number"

    def test_an_actor_pose_that_is_not_a_number_between_two_samples_gives_a_reason(self) -> None:
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=_held((0.0, 5.0, 0.0, 0.0), (1.3, math.nan, 0.0, 0.0), (1.7, 5.0, 0.0, 0.0)),
        )
        reading = _measure(self._still(1.0, 2.0), actors=[human])
        assert reading.min_clearance_m is None
        assert reading.skip_reason == (
            "the actors' record contains a pose for dynamic_actor_0 at t=1.3 s that is not a finite "
            "number"
        )

    def test_a_box_actor_turns_with_its_record(self) -> None:
        forklift = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="forklift", shape="box", size_m=[2.5, 1.2, 2.0]),
            poses=_held((0.0, 0.0, 2.0, math.pi / 2)),
        )
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0)), actors=[forklift])
        # Turned a quarter, its 2.5 m length runs along y: near face at y 2.0 - 1.25.
        assert reading.min_clearance_m == pytest.approx(2.0 - 1.25 - 0.2)

    def test_the_nearest_body_is_found_as_by_measuring_every_body(self) -> None:
        """The pre-filter only skips bodies that cannot be nearest at a sample."""
        rng = random.Random(7)
        statics = [
            _box(
                f"b{i}",
                rng.uniform(-6, 6),
                rng.uniform(-6, 6),
                rng.uniform(0.2, 3),
                rng.uniform(0.2, 3),
                rng.uniform(-3, 3),
            )
            for i in range(25)
        ] + [
            PlanBody(
                name=f"c{i}",
                shape="circle",
                x=rng.uniform(-6, 6),
                y=rng.uniform(-6, 6),
                radius=rng.uniform(0.1, 0.6),
            )
            for i in range(10)
        ]
        track = _track(
            *[
                (i * 0.1, rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-3, 3))
                for i in range(200)
            ]
        )
        reading = _measure(track, statics)
        poses = np.asarray([s[:4] for s in track])
        n = len(poses)
        brute = np.full(n, np.inf)
        footprint = np.asarray(_SQUARE)
        for body in statics:
            values = _separation(
                footprint,
                (poses[:, 1], poses[:, 2], poses[:, 3]),
                body,
                (np.full(n, body.x), np.full(n, body.y), np.full(n, body.yaw)),
            )
            brute = np.minimum(brute, values)
        assert [v for _, v in reading.samples] == pytest.approx(
            [round(float(v), 4) for v in brute], abs=1e-4
        )


class TestGapBound:
    """Between two samples the reading bounds the clearance the robot could have had."""

    _POLE = [PlanBody(name="pole", shape="circle", x=0.0, y=0.0, radius=0.1)]
    _POLE_AHEAD = [PlanBody(name="pole", shape="circle", x=1.0, y=0.0, radius=0.1)]

    def test_a_closest_approach_between_two_samples_is_bounded(self) -> None:
        """Two samples 1 s apart at 1 m/s past a pole read 0.26 m, and the robot came within 0.10 m."""
        sparse = _measure(_track((0.0, -0.5, 0.4, 0.0), (1.0, 0.5, 0.4, 0.0)), self._POLE)
        dense = _measure(
            _track(*[(i / 30.0, -0.5 + i / 30.0, 0.4, 0.0) for i in range(31)]), self._POLE
        )
        assert dense.min_clearance_m == pytest.approx(0.1, abs=1e-3)
        assert sparse.min_clearance_m == pytest.approx(0.2606, abs=1e-3)
        assert sparse.gap == GapBound(bound_m=0.0, start_s=0.0, end_s=1.0, body="pole")
        assert dense.gap.bound_m == pytest.approx(math.sqrt(0.1**2 - (1 / 60) ** 2), abs=1e-4)
        assert dense.gap.bound_m <= dense.min_clearance_m

    def test_a_gap_far_from_every_body_bounds_near_the_reading(self) -> None:
        track = _track((1.0, 0.0, 0.0, 0.0), (1.1, 0.01, 0.0, 0.0))
        reading = _measure(track, [_box("rack", 1.2, 0.0, 1.0, 4.0)])
        assert reading.min_clearance_m == pytest.approx(0.49)
        assert reading.gap.bound_m == pytest.approx(math.sqrt(0.49**2 - 0.005**2), abs=1e-4)
        assert reading.gap.body == "rack"
        assert (reading.gap.start_s, reading.gap.end_s) == (1.0, 1.1)

    def test_a_gap_with_an_overlapping_end_reads_that_overlap(self) -> None:
        rack = [_box("rack", 0.5, 0.0, 1.0, 4.0)]
        reading = _measure(
            _track((1.0, 0.0, 0.0, 0.0), (2.0, -0.5, 0.0, 0.0), (3.0, -0.6, 0.0, 0.0)), rack
        )
        assert reading.min_clearance_m == pytest.approx(-0.2)
        assert reading.gap == GapBound(bound_m=-0.2, start_s=1.0, end_s=2.0, body="rack")

    def test_an_actor_pose_that_overlaps_the_outline_at_the_other_end_allows_a_touch(self) -> None:
        """The pedestrian steps onto the robot's start pose inside the gap, after the robot left it."""
        human = self._human((0.0, 5.0, 0.0, 0.0), (1.5, 0.3, 0.0, 0.0))
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0), (2.0, 3.0, 0.0, 0.0)), actors=[human])
        # Both samples clear: 4.5 m at the start, 3.0 - 0.3 - 0.2 - 0.3 = 2.2 m at the end.
        assert reading.min_clearance_m == pytest.approx(2.2)
        assert reading.gap.bound_m <= 0.0
        assert reading.gap.body == "dynamic_actor_0 (human)"

    def test_a_turn_between_two_equal_separations_costs_it_once(self) -> None:
        """Turning in place from -0.1 to 0.1 rad facing a pole, both ends read the same."""
        reading = _measure(_track((1.0, 0.0, 0.0, -0.1), (2.0, 0.0, 0.0, 0.1)), self._POLE_AHEAD)
        ends = [v for _, v in reading.samples]
        assert ends[0] == pytest.approx(ends[1], abs=1e-4)
        assert reading.gap.bound_m == pytest.approx(ends[0] - math.hypot(0.2, 0.2) * 0.2, abs=2e-4)

    def test_one_sample_gives_no_gap(self) -> None:
        assert (
            _measure(_track((1.0, 0.0, 0.0, 0.0)), [_box("rack", 1.2, 0.0, 1.0, 4.0)]).gap is None
        )

    @staticmethod
    def _still(*times: float) -> list[tuple[float, ...]]:
        return _track(*[(t, 0.0, 0.0, 0.0) for t in times])

    @staticmethod
    def _human(*poses: tuple[float, float, float, float]) -> ActorTrack:
        return ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=_held(*poses),
        )

    def test_an_actor_that_stood_beside_the_robot_between_two_samples_bounds_the_gap(self) -> None:
        """From t=1.3 to 1.7 s the pedestrian stood 0.05 m from the robot's face, unseen by any sample."""
        human = self._human((0.0, 5.0, 0.0, 0.0), (1.3, 0.55, 0.0, 0.0), (1.7, 5.0, 0.0, 0.0))
        reading = _measure(self._still(1.0, 2.0), actors=[human])
        assert reading.min_clearance_m == pytest.approx(4.5)
        assert reading.gap == GapBound(
            bound_m=0.05, start_s=1.0, end_s=2.0, body="dynamic_actor_0 (human)"
        )

    def test_the_nearest_of_several_poses_inside_a_gap_bounds_it(self) -> None:
        human = self._human(
            (0.0, 5.0, 0.0, 0.0),
            (1.2, 1.5, 0.0, 0.0),
            (1.5, 0.55, 0.0, 0.0),
            (1.8, 3.0, 0.0, 0.0),
            (1.9, 5.0, 0.0, 0.0),
        )
        reading = _measure(self._still(1.0, 2.0), actors=[human])
        assert reading.gap.bound_m == pytest.approx(0.05)

    def test_the_pose_an_actor_held_at_each_end_is_judged_across_the_gap(self) -> None:
        """The pedestrian steps from far to near inside the gap, and the robot drives toward it."""
        human = self._human((0.0, 5.0, 0.0, 0.0), (1.5, 1.6, 0.0, 0.0))
        reading = _measure(_track((1.0, 0.0, 0.0, 0.0), (2.0, 0.8, 0.0, 0.0)), actors=[human])
        # The sample at t=2.0 s reads 1.6 - 0.8 - 0.2 - 0.3 = 0.3 m. The new pose is judged
        # across the whole gap, whose half-chord of 0.4 m exceeds that, so the gap allows a touch.
        # Against the pose held at the start alone the gap would allow 3.7 m.
        assert reading.min_clearance_m == pytest.approx(0.3)
        assert reading.gap.bound_m == 0.0
        assert reading.gap.body == "dynamic_actor_0 (human)"

    @staticmethod
    def _walking(start: tuple[float, float], velocity: tuple[float, float]) -> ActorTrack:
        """Return a pedestrian set every 0.1 s from t=0 to 3 s, each entry with *velocity*."""
        poses = [
            (t, start[0] + velocity[0] * t, start[1] + velocity[1] * t, 0.0, *velocity, 0.0, t, t)
            for t in (k / 10.0 for k in range(31))
        ]
        return ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=poses,
        )

    def test_an_actor_that_walks_through_the_robot_between_two_clear_samples_allows_a_touch(
        self,
    ) -> None:
        """One update moves the pedestrian through the robot's place at t=1.5 s, and both samples read 0.2 m."""
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[(0.0, 0.0, -2.1, 0.0, 0.0, 1.4, 0.0, 0.0, 0.0)],
        )
        reading = _measure(self._still(1.0, 2.0), actors=[human])
        assert [round(v, 6) for _, v in reading.samples] == [0.2, 0.2]
        assert reading.gap.bound_m <= 0.0
        assert reading.gap.body == "dynamic_actor_0 (human)"

    def test_an_actor_that_walks_past_bounds_the_gap_by_its_closest_approach(self) -> None:
        """Walking along y=1 m at 1.4 m/s, the pedestrian passes 0.5 m from the robot at t=1.5 s."""
        reading = _measure(self._still(1.0, 2.0), actors=[self._walking((-2.1, 1.0), (1.4, 0.0))])
        assert reading.min_clearance_m == pytest.approx(math.hypot(0.5, 0.8) - 0.3, abs=1e-4)
        # The pedestrian moves 0.14 m per 0.1 s entry, so the bound is sqrt(0.5^2 - 0.07^2).
        assert reading.gap.bound_m == pytest.approx(math.sqrt(0.5**2 - 0.07**2), abs=1e-4)

    @staticmethod
    def _stopped(applied_by_s: float, still_x: float = 3.0) -> ActorTrack:
        """Return a pedestrian moving at -1 m/s from x=5, then stopped at *still_x* at t=1, applied by *applied_by_s*."""
        return ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[
                (0.0, 5.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, still_x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, applied_by_s),
            ],
        )

    def test_inside_a_still_sets_span_a_sample_reads_the_larger_separation(self) -> None:
        """At t=1.002 the pedestrian is still moving at x=3.998 or already set at x=3, and a FAIL needs both."""
        reading = _measure(self._still(1.002, 1.004), actors=[self._stopped(1.01)])
        assert [round(v, 6) for _, v in reading.samples] == [3.498, 3.496]

    def test_inside_a_still_sets_span_the_bound_holds_the_nearer_pose(self) -> None:
        """Stopped at x=6, the samples read 5.5 m and the bound at most the 3.498 m from before the update, so a clearance floor between them makes the run inconclusive."""
        reading = _measure(self._still(1.002, 1.004), actors=[self._stopped(1.01, still_x=6.0)])
        assert [round(v, 6) for _, v in reading.samples] == [5.5, 5.5]
        assert reading.gap.bound_m <= 3.498
        assert reading.gap.body == "dynamic_actor_0 (human)"

    def test_after_a_still_sets_span_the_sample_reads_the_set_pose(self) -> None:
        reading = _measure(self._still(0.5, 1.02), actors=[self._stopped(1.01)])
        assert [round(v, 6) for _, v in reading.samples] == [4.0, 2.5]

    def test_a_still_set_the_record_could_time_reads_one_pose(self) -> None:
        reading = _measure(self._still(1.002, 1.004), actors=[self._stopped(1.0)])
        assert [round(v, 6) for _, v in reading.samples] == [2.5, 2.5]

    def test_two_actors_inside_their_spans_each_read_their_own_larger_separation(self) -> None:
        """One actor can still be far at its last pose while the other is already far at its new one."""
        body = ActorBody(type="human", shape="cylinder", radius_m=0.2, height_m=1.8)
        coming = ActorTrack(
            name="dynamic_actor_0",
            body=body,
            poses=[
                (0.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, 0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.1),
            ],
        )
        going = ActorTrack(
            name="dynamic_actor_1",
            body=body,
            poses=[
                (0.0, -0.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (1.0, -5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.1),
            ],
        )
        reading = _measure(self._still(1.02, 1.05, 1.08), actors=[coming, going])
        assert [round(v, 6) for _, v in reading.samples] == [4.6, 4.6, 4.6]
        assert reading.gap.bound_m <= 0.05

    def test_a_body_nearest_in_one_reading_keeps_its_bound_in_that_reading(self) -> None:
        """Far from the robot in the late reading, the pedestrian at 0.8 m still bounds the early one exactly."""
        human = ActorTrack(
            name="dynamic_actor_0",
            body=ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8),
            poses=[
                (0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                (0.5, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.5, 1.5),
            ],
        )
        reading = _measure(
            self._still(*[round(0.1 * i, 3) for i in range(21)]),
            statics=[_box("rack", 1.0, 0.0, 0.2, 0.2)],
            actors=[human],
        )
        assert reading.min_clearance_m == pytest.approx(0.3)
        assert reading.gap.bound_m == pytest.approx(0.3)

    def test_the_bound_never_exceeds_the_clearance_to_a_moving_actor(self) -> None:
        """Random outlines, gaps and records whose entries each give the actor a velocity.

        The robot can be anywhere along its chord at any time inside the gap, at any heading
        between its two sampled headings, and each entry takes over at the time the engine applied it.
        The result would differ if the bound were wrong.
        """
        rng = random.Random(23)
        cases = 0
        for case in range(300):
            outline = np.asarray(self._random_outline(rng))
            box = case % 2 == 0
            body = (
                ActorBody(type="cart", shape="box", size_m=[0.9, 0.6, 1.0])
                if box
                else ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8)
            )
            gap_s = rng.uniform(0.02, 0.5)
            start = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-3, 3)])
            chord, heading = rng.uniform(0.0, 2.0) * gap_s, rng.uniform(-math.pi, math.pi)
            turn = rng.choice([0.0, rng.uniform(-1.2, 1.2)])
            end = start + np.array([chord * math.cos(heading), chord * math.sin(heading), turn])
            stamps = sorted(
                [rng.uniform(-0.1, 0.0)]
                + [rng.uniform(0.0, gap_s) for _ in range(rng.randint(0, 3))]
            )
            bearing, reach = rng.uniform(-math.pi, math.pi), rng.uniform(0.5, 1.5)
            at = (start[:2] + end[:2]) / 2.0 + reach * np.array(
                [math.cos(bearing), math.sin(bearing)]
            )
            yaw, wz = rng.uniform(-3, 3), rng.uniform(-1.0, 1.0) if box else 0.0
            poses = []
            for i, stamp in enumerate(stamps):
                speed, course = rng.uniform(0.0, 1.5), rng.uniform(-math.pi, math.pi)
                vx, vy = speed * math.cos(course), speed * math.sin(course)
                following = stamps[i + 1] if i + 1 < len(stamps) else math.inf
                applied = min(stamp + rng.uniform(0.0, 0.004), following)
                if poses:
                    last = poses[-1]
                    at = np.array(
                        [
                            last[1] + last[4] * (stamp - last[7]),
                            last[2] + last[5] * (stamp - last[7]),
                        ]
                    )
                    yaw = last[3] + last[6] * (stamp - last[7])
                poses.append((stamp, float(at[0]), float(at[1]), yaw, vx, vy, wz, applied, applied))
            actor = ActorTrack(name="dynamic_actor_0", body=body, poses=poses)
            reading = measure_world_clearance(
                [(0.0, *start, 0.0), (gap_s, *end, 0.0)],
                "s",
                [tuple(v) for v in outline],
                (None, None),
                [],
                [actor],
            )
            if min(v for _, v in reading.samples) <= 0.0:
                assert reading.gap.bound_m <= 0.0
                continue
            lowest = self._lowest(outline, box, start, end, turn, np.asarray(poses), gap_s)
            # A gap that allows a touch does not bound its depth.
            assert reading.gap.bound_m <= max(lowest, 0.0) + 1e-4, (start, end, poses)
            cases += 1
        assert cases > 150

    def test_the_bound_and_samples_hold_whenever_a_still_set_took_effect_inside_its_span(
        self,
    ) -> None:
        """Random records that mix nonzero-velocity updates with zero-velocity updates, each zero-velocity update taking effect at a random time in its span.

        A sample never reads below the clearance the actor really left, and the bound never
        exceeds the lowest clearance inside the gap. The result would differ if either were wrong.
        """
        rng = random.Random(29)
        cases = spans = 0
        for case in range(300):
            outline = np.asarray(self._random_outline(rng))
            box = case % 2 == 0
            body = (
                ActorBody(type="cart", shape="box", size_m=[0.9, 0.6, 1.0])
                if box
                else ActorBody(type="human", shape="cylinder", radius_m=0.3, height_m=1.8)
            )
            gap_s = rng.uniform(0.02, 0.5)
            start = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-3, 3)])
            chord, heading = rng.uniform(0.0, 2.0) * gap_s, rng.uniform(-math.pi, math.pi)
            turn = rng.choice([0.0, rng.uniform(-1.2, 1.2)])
            end = start + np.array([chord * math.cos(heading), chord * math.sin(heading), turn])
            stamps = sorted(
                [rng.uniform(-0.1, 0.0)]
                + [rng.uniform(0.0, gap_s) for _ in range(rng.randint(1, 4))]
            )
            bearing, reach = rng.uniform(-math.pi, math.pi), rng.uniform(0.5, 1.5)
            at = (start[:2] + end[:2]) / 2.0 + reach * np.array(
                [math.cos(bearing), math.sin(bearing)]
            )
            yaw = rng.uniform(-3, 3)
            recorded, truth = [], []
            for i, stamp in enumerate(stamps):
                following = stamps[i + 1] if i + 1 < len(stamps) else gap_s + 0.2
                if truth:
                    last = truth[-1]
                    at = np.array(
                        [
                            last[1] + last[4] * (stamp - last[7]),
                            last[2] + last[5] * (stamp - last[7]),
                        ]
                    )
                    yaw = last[3] + last[6] * (stamp - last[7])
                if i > 0 and rng.random() < 0.5:
                    at = at + rng.uniform(0.0, 0.05) * np.array(
                        [math.cos(bearing + 2.0), math.sin(bearing + 2.0)]
                    )
                    applied_by = min(stamp + rng.uniform(0.0, 0.2), following)
                    took = rng.uniform(stamp, applied_by)
                    entry = (stamp, float(at[0]), float(at[1]), yaw, 0.0, 0.0, 0.0)
                    recorded.append((*entry, stamp, applied_by))
                    truth.append((*entry, took, took))
                    spans += 1
                    continue
                speed, course = rng.uniform(0.0, 1.5), rng.uniform(-math.pi, math.pi)
                wz = rng.uniform(-1.0, 1.0) if box else 0.0
                applied = min(stamp + rng.uniform(0.0, 0.004), following)
                entry = (
                    stamp, float(at[0]), float(at[1]), yaw,
                    speed * math.cos(course), speed * math.sin(course), wz,
                )  # fmt: skip
                recorded.append((*entry, applied, applied))
                truth.append((*entry, applied, applied))
            actor = ActorTrack(name="dynamic_actor_0", body=body, poses=recorded)
            really = ActorTrack(name="dynamic_actor_0", body=body, poses=truth)
            track = [(0.0, *start, 0.0), (gap_s, *end, 0.0)]
            args = ("s", [tuple(v) for v in outline], (None, None), [])
            reading = measure_world_clearance(track, *args, [actor])
            left = measure_world_clearance(track, *args, [really])
            for (_, read), (_, true) in zip(reading.samples, left.samples):
                assert read >= true - 1e-9, (start, end, recorded, truth)
            if min(v for _, v in reading.samples) <= 0.0:
                assert reading.gap.bound_m <= 0.0
                continue
            lowest = self._lowest(outline, box, start, end, turn, np.asarray(truth), gap_s)
            # A gap that allows a touch does not bound its depth.
            assert reading.gap.bound_m <= max(lowest, 0.0) + 1e-4, (start, end, recorded, truth)
            cases += 1
        assert cases > 150
        assert spans > 300

    @staticmethod
    def _lowest(
        outline: np.ndarray,
        box: bool,
        start: np.ndarray,
        end: np.ndarray,
        turn: float,
        entries: np.ndarray,
        gap_s: float,
    ) -> float:
        """Return the lowest separation over a grid of robot places, headings and times inside the gap."""
        times = np.linspace(0.0, gap_s, 41)
        held = entries[np.clip(np.searchsorted(entries[:, 7], times, side="right") - 1, 0, None)]
        since = np.where(times >= held[:, 7], times - held[:, 7], 0.0)
        actor_poses = (
            held[:, 1] + held[:, 4] * since,
            held[:, 2] + held[:, 5] * since,
            held[:, 3] + held[:, 6] * since,
        )
        lam, when, share = np.meshgrid(
            np.linspace(0.0, 1.0, 41), np.arange(len(times)), np.linspace(0.0, 1.0, 5)
        )
        lam, when, share = lam.ravel(), when.ravel(), share.ravel()
        plan = (
            PlanBody(name="a", shape="box", x=0.0, y=0.0, size_x=0.9, size_y=0.6)
            if box
            else PlanBody(name="a", shape="circle", x=0.0, y=0.0, radius=0.3)
        )
        return float(
            _separation(
                outline,
                (
                    start[0] + lam * (end[0] - start[0]),
                    start[1] + lam * (end[1] - start[1]),
                    start[2] + share * turn,
                ),
                plan,
                tuple(p[when] for p in actor_poses),
            ).min()
        )

    @staticmethod
    def _random_outline(rng: random.Random) -> list[tuple[float, float]]:
        sx, sy = rng.uniform(0.1, 0.6), rng.uniform(0.1, 0.4)
        if rng.random() < 0.5:
            return [(sx, sy), (-sx, sy), (-sx, -sy), (sx, -sy)]
        nose = rng.uniform(0.05, 0.3)
        return [(sx + nose, 0.0), (sx, sy), (-sx, sy), (-sx, -sy), (sx, -sy)]

    @staticmethod
    def _random_body(rng: random.Random, index: int) -> PlanBody:
        x, y = rng.uniform(-1.5, 1.5), rng.uniform(-1.5, 1.5)
        if rng.random() < 0.5:
            return PlanBody(
                name=f"c{index}", shape="circle", x=x, y=y, radius=rng.uniform(0.05, 0.5)
            )
        return _box(
            f"b{index}", x, y, rng.uniform(0.1, 1.5), rng.uniform(0.1, 1.5), rng.uniform(-3, 3)
        )

    def test_the_bound_never_exceeds_the_clearance_along_the_line(self) -> None:
        """Random outlines, bodies and gaps, the robot driven along the line between its samples.

        The heading turns in step with the progress, all at the start, all at the end, or
        lands anywhere between the two sampled headings at each pose.
        The result would differ if the bound were wrong.
        """
        rng = random.Random(11)
        anywhere = np.random.default_rng(11)
        cases = 0
        for _ in range(500):
            outline = np.asarray(self._random_outline(rng))
            bodies = [self._random_body(rng, i) for i in range(rng.randint(1, 4))]
            start = np.array([rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-3, 3)])
            chord = rng.choice([0.0, rng.uniform(0.0, 0.8)])
            heading = rng.uniform(-math.pi, math.pi)
            turn = rng.choice([0.0, rng.uniform(-1.2, 1.2)])
            end = start + np.array([chord * math.cos(heading), chord * math.sin(heading), turn])
            reading = measure_world_clearance(
                [(0.0, *start, 0.0), (1.0, *end, 0.0)],
                "s",
                [tuple(v) for v in outline],
                (None, None),
                bodies,
                [],
            )
            ends = [float(v) for _, v in reading.samples]
            if min(ends) <= 0.0:
                assert reading.gap.bound_m <= 0.0
                continue
            lam = np.linspace(0.0, 1.0, 1001)
            moves = start[None, :2] + lam[:, None] * (end[:2] - start[:2])[None, :]
            sweep = start[2] + lam * turn
            dense = [
                np.column_stack([moves, sweep]),
                np.column_stack([moves, np.full_like(lam, start[2])]),
                np.column_stack([np.repeat(end[None, :2], len(lam), axis=0), sweep]),
                np.column_stack([np.repeat(start[None, :2], len(lam), axis=0), sweep]),
                np.column_stack([moves, start[2] + anywhere.uniform(0.0, 1.0, len(lam)) * turn]),
                np.column_stack([moves, np.full_like(lam, end[2])]),
            ]
            lowest = math.inf
            for poses in dense:
                n = len(poses)
                for body in bodies:
                    values = _separation(
                        outline,
                        (poses[:, 0], poses[:, 1], poses[:, 2]),
                        body,
                        (np.full(n, body.x), np.full(n, body.y), np.full(n, body.yaw)),
                    )
                    lowest = min(lowest, float(values.min()))
            assert reading.gap is not None
            assert reading.gap.bound_m <= lowest + 1e-4, (start, end, bodies)
            cases += 1
        assert cases > 250
