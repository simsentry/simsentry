# SPDX-License-Identifier: MIT
"""The robot's clearance to every body SimSentry put in the world, measured from where it was."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from simsentry.adapters.identifiers import actor_pose_key
from simsentry.eval.series import STAMP_DECIMALS, VALUE_DECIMALS, round_timed_sample
from simsentry.worlds.generator import generate_sdf, params_from_seed

if TYPE_CHECKING:
    from collections.abc import Sequence

    from simsentry.scenarios.loader import ScenarioSeed

ACTOR_RECORD_NAME: str = "actor_positions.json"

TRACK_GAP_LIMIT_S: float = 0.5
"""Longest gap between two track samples in the window that a pass may rest on."""

_FLOOR_TOP_M: float = 1e-6

# A stretch whose coarse bound clears this is not measured further, because no clearance floor comes near it.
_MOVING_GAP_REACH_M: float = 2.0


class PlanBody(BaseModel):
    """One body in plan view: a box at a yaw, or a circle.

    Attributes:
        name: The body's name in the world, or the actor's name and type.
        shape: ``"box"`` or ``"circle"``.
        x: Center x in the seed frame (m).
        y: Center y in the seed frame (m).
        yaw: The box's heading (rad).
        size_x: The box's extent along its heading (m).
        size_y: The box's extent across its heading (m).
        radius: The circle's radius (m).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    shape: Literal["box", "circle"]
    x: float
    y: float
    yaw: float = 0.0
    size_x: float = 0.0
    size_y: float = 0.0
    radius: float = 0.0


class ActorBody(BaseModel):
    """An actor's shape and size, as the actor record holds it."""

    model_config = ConfigDict(extra="forbid")

    type: str
    shape: Literal["cylinder", "box"]
    radius_m: float | None = None
    height_m: float | None = None
    size_m: list[float] | None = None


class ActorTrack(BaseModel):
    """One actor's applied poses, each in force until the next, the actor moved at its velocity.

    Attributes:
        name: The actor's name in the record.
        body: Its shape and size.
        poses: ``(t_s, x, y, yaw, vx, vy, wz, apply_s, applied_by_s)`` in
            absolute sim seconds, in order. The engine applied the entry at
            some time from ``apply_s`` to ``applied_by_s``, the two equal
            when the record could tell when it took effect. The entry before
            it is in force until then. From then on the engine moves the
            actor at ``(vx, vy)`` and turns it at ``wz``.
        unplaced_s: Per update the record could not place in sim time, the
            earliest sim time it can have taken effect. The actor's pose is
            unknown from there to its next entry.
        broken_reads_s: The sim time of each engine reading of the actor whose
            position is not a finite number.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    body: ActorBody
    poses: list[tuple[float, float, float, float, float, float, float, float, float]]
    unplaced_s: list[float] = Field(default_factory=list)
    broken_reads_s: list[float] = Field(default_factory=list)


class GapBound(BaseModel):
    """The lowest clearance the robot can have had between two track samples.

    Between two samples the robot is taken to move along the straight line
    between its two sampled positions, turning once between its two
    sampled headings. An actor moves as its record says.

    Attributes:
        bound_m: The lowest separation the robot can have had inside the gap
            (m). At or below zero the gap allows a touch, and the depth is
            not bounded.
        start_s: The first sample's sim time.
        end_s: The second sample's sim time.
        body: The body the bound is to.
    """

    model_config = ConfigDict(extra="forbid")

    bound_m: float
    start_s: float
    end_s: float
    body: str


class WorldClearance(BaseModel):
    """The run's clearance from the robot's outline to the world, or why there is none.

    Attributes:
        min_clearance_m: The smallest signed separation over the window. An
            overlap reads below zero. ``None`` when the run gives no reading.
        stamp_s: The track sample's sim time at the minimum.
        body: The body nearest at the minimum.
        source: The world-frame track's source tag.
        skip_reason: Why the run gives no reading, or ``None``.
        samples: ``(t_s, m)`` per track sample in the window, the nearest
            body's separation at that sample.
        gap: The gap between two samples that allows the lowest clearance,
            or ``None`` with fewer than two samples.
    """

    model_config = ConfigDict(extra="forbid")

    min_clearance_m: float | None = None
    stamp_s: float | None = None
    body: str | None = None
    source: str = ""
    skip_reason: str | None = None
    samples: list[tuple[float, float]] = Field(default_factory=list)
    gap: GapBound | None = None


def _planar_pose(text: str | None) -> tuple[float, float, float, float]:
    """Return ``(x, y, z, yaw)`` of an SDF pose, which must be level."""
    if not text:
        return 0.0, 0.0, 0.0, 0.0
    x, y, z, roll, pitch, yaw = (float(v) for v in text.split())
    if abs(roll) > 1e-9 or abs(pitch) > 1e-9:
        raise ValueError(f"a static body is not level (pose {text!r})")
    return x, y, z, yaw


def _compose(
    outer: tuple[float, float, float, float], inner: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    """Return *inner* placed in the frame *outer* places."""
    ox, oy, oz, oyaw = outer
    ix, iy, iz, iyaw = inner
    c, s = math.cos(oyaw), math.sin(oyaw)
    return ox + c * ix - s * iy, oy + s * ix + c * iy, oz + iz, oyaw + iyaw


def static_bodies(seed: "ScenarioSeed") -> list[PlanBody]:
    """Return every static body the world generator writes for *seed*, in plan view.

    Args:
        seed: The validated scenario seed.

    Returns:
        One body per static collision shape that rises above the floor, in
        the seed frame.

    Raises:
        ValueError: If a static collision shape is not a box, a cylinder or
            a plane, or is not level.
    """
    world = ET.fromstring(generate_sdf(params_from_seed(seed))).find("world")
    bodies: list[PlanBody] = []
    for model in world.findall("model") if world is not None else []:
        if model.findtext("static", "").strip() != "true":
            continue
        model_pose = _planar_pose(model.findtext("pose"))
        for link in model.findall("link"):
            link_pose = _compose(model_pose, _planar_pose(link.findtext("pose")))
            for collision in link.findall("collision"):
                x, y, z, yaw = _compose(link_pose, _planar_pose(collision.findtext("pose")))
                geometry = collision.find("geometry")
                shape = geometry[0] if geometry is not None and len(geometry) else None
                if shape is None or shape.tag == "plane":
                    continue
                name = str(model.get("name"))
                if shape.tag == "box":
                    sx, sy, sz = (float(v) for v in shape.findtext("size", "").split())
                    if z + sz / 2.0 <= _FLOOR_TOP_M:
                        continue
                    bodies.append(
                        PlanBody(name=name, shape="box", x=x, y=y, yaw=yaw, size_x=sx, size_y=sy)
                    )
                elif shape.tag == "cylinder":
                    if z + float(shape.findtext("length", "0")) / 2.0 <= _FLOOR_TOP_M:
                        continue
                    radius = float(shape.findtext("radius", "0"))
                    bodies.append(PlanBody(name=name, shape="circle", x=x, y=y, radius=radius))
                else:
                    raise ValueError(f"static body {name} has a {shape.tag} collision shape")
    return bodies


def read_actor_tracks(
    work_dir: "Path | None", actor_count: int
) -> tuple[list[ActorTrack], str | None]:
    """Return every actor's applied poses, or why the record cannot give them.

    Args:
        work_dir: The scenario work directory the actor driver records into.
        actor_count: How many dynamic actors the seed injects.

    Returns:
        ``(tracks, None)``, one track per actor in the seed's order, or
        ``([], reason)`` when the record is missing, not closed, or misses
        an actor.
    """
    if actor_count == 0:
        return [], None
    path = None if work_dir is None else Path(work_dir) / ACTOR_RECORD_NAME
    if path is None or not path.is_file():
        return [], "the actors' record was not written"
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [], f"the actors' record could not be read ({exc})"
    if not isinstance(log, dict) or log.get("closed") is not True:
        return [], "the actors' record was not closed, so it may miss the last poses"
    bodies = log.get("bodies") or {}
    unrecorded = log.get("unrecorded_updates") or {}
    reads = log.get("reads") or {}
    tracks: list[ActorTrack] = []
    for index in range(actor_count):
        name = actor_pose_key(index)
        poses = log.get(name)
        if not isinstance(poses, list) or not poses or name not in bodies:
            return [], f"the actors' record contains no poses for {name}"
        if not all(isinstance(entry, list) and len(entry) == 9 for entry in poses):
            return (
                [],
                f"the actors' record contains an entry for {name} without its velocity and the times it took effect",
            )
        tracks.append(
            ActorTrack(
                name=name,
                body=ActorBody.model_validate(bodies[name]),
                poses=[tuple(float(v) for v in entry) for entry in poses],
                unplaced_s=unrecorded.get(name, []),
                broken_reads_s=[
                    float(r[0])
                    for r in reads.get(name) or []
                    if not all(math.isfinite(float(v)) for v in r[1:3])
                ],
            )
        )
    return tracks, None


def _placed(points: np.ndarray, x: np.ndarray, y: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Return *points* (M, 2) placed at each pose, shape (N, M, 2)."""
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    px = x[:, None] + c * points[None, :, 0] - s * points[None, :, 1]
    py = y[:, None] + s * points[None, :, 0] + c * points[None, :, 1]
    return np.stack([px, py], axis=-1)


def _signed_distance(points: np.ndarray, polygons: np.ndarray) -> np.ndarray:
    """Return each point's distance to its polygon's boundary, negative inside.

    Args:
        points: (N, P, 2), P points per sample.
        polygons: (N, K, 2), one polygon per sample.

    Returns:
        (N, P) signed distances. Inside is the even-odd rule.
    """
    a = polygons[:, None, :, :]
    b = np.roll(polygons, -1, axis=1)[:, None, :, :]
    p = points[:, :, None, :]
    edge = b - a
    length2 = np.maximum(np.sum(edge * edge, axis=-1), 1e-18)
    t = np.clip(np.sum((p - a) * edge, axis=-1) / length2, 0.0, 1.0)
    nearest = a + t[..., None] * edge
    distance = np.sqrt(np.sum((p - nearest) ** 2, axis=-1)).min(axis=-1)
    ay, by = a[..., 1], b[..., 1]
    py = p[..., 1]
    crosses = (ay > py) != (by > py)
    denominator = np.where(by - ay == 0.0, 1e-18, by - ay)
    x_cross = a[..., 0] + (py - ay) * edge[..., 0] / denominator
    inside = (np.sum(crosses & (p[..., 0] < x_cross), axis=-1) % 2) == 1
    return np.where(inside, -distance, distance)


def _edges_cross(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Return, per sample, whether an edge of *first* (N, M, 2) meets one of *second* (N, K, 2)."""
    a1 = first[:, :, None, :]
    a2 = np.roll(first, -1, axis=1)[:, :, None, :]
    b1 = second[:, None, :, :]
    b2 = np.roll(second, -1, axis=1)[:, None, :, :]

    def _orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    d1, d2 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    d3, d4 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    collinear = (d1 == 0.0) & (d2 == 0.0)
    overlap = np.all(
        np.maximum(np.minimum(a1, a2), np.minimum(b1, b2))
        <= np.minimum(np.maximum(a1, a2), np.maximum(b1, b2)),
        axis=-1,
    )
    meet = (d1 * d2 <= 0.0) & (d3 * d4 <= 0.0) & (~collinear | overlap)
    return np.any(meet, axis=(1, 2))


def _box_corners(x: np.ndarray, y: np.ndarray, yaw: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """Return a box's corners at each pose, shape (N, 4, 2)."""
    half = np.array([(sx, sy), (-sx, sy), (-sx, -sy), (sx, -sy)]) / 2.0
    return _placed(half, x, y, yaw)


def _separation(
    footprint: np.ndarray,
    pose: tuple[np.ndarray, np.ndarray, np.ndarray],
    body: PlanBody,
    body_pose: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> np.ndarray:
    """Return the signed separation of the outline from *body* at each paired pose.

    Args:
        footprint: The outline (M, 2) in the robot's base frame.
        pose: The robot's ``(x, y, yaw)`` arrays, one entry per sample.
        body: The body's shape and size.
        body_pose: The body's ``(x, y, yaw)`` arrays at the same samples.

    Returns:
        One separation per sample. An overlap reads at or below zero.
    """
    x, y, yaw = pose
    bx, by, byaw = body_pose
    outline = _placed(footprint, x, y, yaw)
    if body.shape == "circle":
        center = np.stack([bx, by], axis=-1)[:, None, :]
        return _signed_distance(center, outline)[:, 0] - body.radius
    corners = _box_corners(bx, by, byaw, body.size_x, body.size_y)
    separation = np.minimum(
        _signed_distance(outline, corners).min(axis=1),
        _signed_distance(corners, outline).min(axis=1),
    )
    return np.where(_edges_cross(outline, corners), np.minimum(separation, 0.0), separation)


def _actor_plan_body(track: ActorTrack) -> PlanBody:
    """Return an actor's plan-view shape, named with its type."""
    name = f"{track.name} ({track.body.type})"
    if track.body.shape == "cylinder":
        return PlanBody(name=name, shape="circle", x=0.0, y=0.0, radius=track.body.radius_m or 0.0)
    size = track.body.size_m or [0.0, 0.0]
    return PlanBody(name=name, shape="box", x=0.0, y=0.0, size_x=size[0], size_y=size[1])


def _held_index(track: ActorTrack, times: np.ndarray) -> np.ndarray:
    """Return the index of the actor's entry in force at each time, the first one before the record starts.

    An entry takes effect at the time the engine applied its update.
    """
    entries = np.asarray(track.poses, dtype=float)
    return np.clip(np.searchsorted(entries[:, 7], times, side="right") - 1, 0, len(entries) - 1)


def _carried_poses(
    track: ActorTrack, times: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the actor's pose at each time, moved at its entry's velocity from when the entry took effect, the first entry used for every time before it."""
    entries = np.asarray(track.poses, dtype=float)
    index = _held_index(track, times)
    held = entries[index]
    since = np.where(times >= held[:, 7], times - held[:, 7], 0.0)
    return (
        held[:, 1] + held[:, 4] * since,
        held[:, 2] + held[:, 5] * since,
        held[:, 3] + held[:, 6] * since,
    )


def _wrap_angle(angle: np.ndarray) -> np.ndarray:
    """Return *angle* wrapped into [-pi, pi)."""
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _passing(reach: np.ndarray, half_chord: np.ndarray) -> np.ndarray:
    """Return the lowest distance along a straight chord whose two ends lie *reach* from a body."""
    reach = np.maximum(0.0, reach)
    return np.sqrt(np.maximum(0.0, reach * reach - half_chord * half_chord))


def _gap_bound(
    near: np.ndarray, far: np.ndarray, half_chord: np.ndarray, turn: np.ndarray
) -> np.ndarray:
    """Return the lowest separation each gap allows, from the separations at its two ends.

    Args:
        near: The separation at one end of each gap (m).
        far: The separation at the other end (m).
        half_chord: Half the distance the robot moved across each gap (m).
        turn: The outline's radius times the heading change across each gap (m).

    Returns:
        One bound per gap. A gap with an end at or below zero reads that
        end: it allows a touch, and the depth is not bounded.
    """
    at_an_end = (
        np.maximum(
            _passing(np.minimum(near, far - turn), half_chord),
            _passing(np.minimum(far, near - turn), half_chord),
        )
        - turn
    )
    midway = _passing(np.minimum(near, far) - turn / 2.0, half_chord) - turn / 2.0
    # Each frozen heading gives a valid bound, so the larger one holds.
    bound = np.maximum(at_an_end, midway)
    nearest_end = np.minimum(near, far)
    return np.where(nearest_end > 0.0, bound, nearest_end)


def _moving_gap_bound(
    samples: np.ndarray,
    outline: np.ndarray,
    outline_radius: float,
    body: PlanBody,
    actor: ActorTrack,
    ends: np.ndarray,
) -> np.ndarray:
    """Return per gap the lowest separation the robot can have had from an actor that moves inside it.

    Args:
        samples: The window's ``(t_s, x, y, yaw)`` samples.
        outline: The outline's vertices in the robot's base frame.
        outline_radius: The farthest vertex's distance from the base frame.
        body: The actor's plan-view shape.
        actor: The actor's record.
        ends: The actor's separation at each sample.

    Returns:
        One bound per gap. A gap with an end at or below zero reads that
        end: it allows a touch, and the depth is not bounded.
    """
    times, x, y, yaw = samples[:, 0], samples[:, 1], samples[:, 2], samples[:, 3]
    entries = np.asarray(actor.poses, dtype=float)
    applied = entries[:, 7]
    # An entry takes over at the time the engine applied it, so each gap splits into stretches there.
    first = np.searchsorted(applied, times[:-1], side="right")
    count = np.maximum(0, np.searchsorted(applied, times[1:], side="left") - first)
    gap = np.repeat(np.arange(len(times) - 1), count + 1)
    step = np.arange(len(gap)) - np.repeat(np.cumsum(count + 1) - (count + 1), count + 1)
    last_entry = len(entries) - 1
    entry = np.where(step == 0, np.clip(first[gap] - 1, 0, last_entry), first[gap] + step - 1)
    start = np.where(
        step == 0, times[:-1][gap], applied[np.clip(first[gap] + step - 1, 0, last_entry)]
    )
    end = np.where(
        step == count[gap], times[1:][gap], applied[np.clip(first[gap] + step, 0, last_entry)]
    )
    held = entries[entry]

    def actor_at(when: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        since = np.where(when >= held[:, 7], when - held[:, 7], 0.0)
        return (
            held[:, 1] + held[:, 4] * since,
            held[:, 2] + held[:, 5] * since,
            held[:, 3] + held[:, 6] * since,
        )

    ax0, ay0, ayaw0 = actor_at(start)
    ax1, ay1, ayaw1 = actor_at(end)
    rx0, ry0, rx1, ry1 = x[:-1][gap], y[:-1][gap], x[1:][gap], y[1:][gap]
    yaw0 = yaw[:-1][gap]
    turn = _wrap_angle(yaw[1:][gap] - yaw0)
    robot_half = np.hypot(rx1 - rx0, ry1 - ry0) / 2.0
    actor_half = np.hypot(ax1 - ax0, ay1 - ay0) / 2.0
    corner_radius = 0.0 if body.shape == "circle" else _bounding_radius(body)
    actor_turn = corner_radius * np.abs(ayaw1 - ayaw0)
    across = body.radius if body.shape == "circle" else min(body.size_x, body.size_y) / 2.0
    # The overlap cannot lie inside the parallelogram clear of its edges when a side is narrower.
    edges_hold = np.minimum(robot_half, actor_half) < across
    corner_reach = np.minimum.reduce(
        [
            np.hypot(rx - bx, ry - by)
            for rx, ry in ((rx0, ry0), (rx1, ry1))
            for bx, by in ((ax0, ay0), (ax1, ay1))
        ]
    )
    # Every point of the parallelogram lies within the length of its two sides of a corner.
    coarse = (
        corner_reach - 2.0 * (robot_half + actor_half) - outline_radius - _bounding_radius(body)
    )
    near = coarse < _MOVING_GAP_REACH_M
    best = np.where(near, -np.inf, coarse)
    frozen = (
        (yaw0, np.abs(turn)),
        (yaw0 + turn, np.abs(turn)),
        (yaw0 + turn / 2.0, np.abs(turn) / 2.0),
    )

    def at(
        rx: np.ndarray, ry: np.ndarray, bx: np.ndarray, by: np.ndarray, heading: np.ndarray
    ) -> np.ndarray:
        return _separation(
            outline, (rx[near], ry[near], heading[near]), body, (bx[near], by[near], ayaw0[near])
        )

    for heading, deviation in frozen:
        a, b = at(rx0, ry0, ax0, ay0, heading), at(rx1, ry1, ax0, ay0, heading)
        d, c = at(rx0, ry0, ax1, ay1, heading), at(rx1, ry1, ax1, ay1, heading)
        corners = np.minimum.reduce([a, b, c, d])
        edges = np.minimum.reduce(
            [
                _passing(np.minimum(a, b), robot_half[near]),
                _passing(np.minimum(d, c), robot_half[near]),
                _passing(np.minimum(a, d), actor_half[near]),
                _passing(np.minimum(b, c), actor_half[near]),
            ]
        )
        edges = np.where(corners > 0.0, edges, corners)
        crude = corners - 2.0 * (robot_half[near] + actor_half[near])
        value = np.where(edges_hold[near], edges, np.minimum(edges, crude))
        # Each frozen heading gives a valid bound, so the larger one holds.
        best[near] = np.maximum(
            best[near], value - (outline_radius * deviation[near] + actor_turn[near])
        )
    per_gap = np.full(len(times) - 1, np.inf)
    np.minimum.at(per_gap, gap, best)
    nearest_end = np.minimum(ends[:-1], ends[1:])
    return np.where(nearest_end > 0.0, per_gap, nearest_end)


def _lowest_gap(
    samples: np.ndarray,
    outline: np.ndarray,
    outline_radius: float,
    bodies: "Sequence[PlanBody]",
    body_poses: "Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]",
    separations: np.ndarray,
    actors: "Sequence[ActorTrack]",
) -> GapBound | None:
    """Return the gap between two samples that allows the lowest clearance.

    Args:
        samples: The window's ``(t_s, x, y, yaw)`` samples.
        outline: The outline's vertices in the robot's base frame.
        outline_radius: The farthest vertex's distance from the base frame.
        bodies: Every body, the static ones first and then one per actor.
        body_poses: Each body's ``(x, y, yaw)`` arrays at the samples.
        separations: Each body's separation at each sample, shape (N, bodies).
        actors: Every actor's record, in the order of their bodies.

    Returns:
        The lowest bound with its gap, or ``None`` with fewer than two
        samples.
    """
    times, x, y, yaw = samples[:, 0], samples[:, 1], samples[:, 2], samples[:, 3]
    n = len(times)
    if n < 2:
        return None
    half_chord = np.hypot(np.diff(x), np.diff(y)) / 2.0
    turn = outline_radius * np.abs(_wrap_angle(np.diff(yaw)))
    lowest = np.full(n - 1, np.inf)
    lowest_body = np.full(n - 1, -1)

    def keep(values: np.ndarray, rows: np.ndarray, body: int) -> None:
        per_gap = np.full(n - 1, np.inf)
        np.minimum.at(per_gap, rows, values)
        better = per_gap < lowest
        lowest[better] = per_gap[better]
        lowest_body[better] = body

    static_count = len(bodies) - len(actors)
    moving = {
        static_count + offset
        for offset, actor in enumerate(actors)
        if np.any(np.asarray(actor.poses, dtype=float)[:, 4:7] != 0.0)
    }
    every_gap = np.arange(n - 1)
    for j in range(len(bodies)):
        if j in moving:
            bound = _moving_gap_bound(
                samples,
                outline,
                outline_radius,
                bodies[j],
                actors[j - static_count],
                separations[:, j],
            )
        else:
            bound = _gap_bound(separations[:-1, j], separations[1:, j], half_chord, turn)
        keep(bound, every_gap, j)

    def outline_at(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return x[rows], y[rows], yaw[rows]

    for offset, actor in enumerate(actors):
        j = static_count + offset
        if j in moving:
            continue
        held = _held_index(actor, times)
        steps = np.diff(held)
        moved = np.flatnonzero(steps != 0)
        if moved.size == 0:
            continue
        body, (bx, by, byaw), sep = bodies[j], body_poses[j], separations[:, j]
        held_at_start = (bx[moved], by[moved], byaw[moved])
        from_end = _separation(outline, outline_at(moved + 1), body, held_at_start)
        keep(_gap_bound(sep[moved], from_end, half_chord[moved], turn[moved]), moved, j)
        held_at_end = (bx[moved + 1], by[moved + 1], byaw[moved + 1])
        from_start = _separation(outline, outline_at(moved), body, held_at_end)
        keep(_gap_bound(from_start, sep[moved + 1], half_chord[moved], turn[moved]), moved, j)
        replaced = np.flatnonzero(steps >= 2)
        if replaced.size == 0:
            continue
        rows = np.repeat(replaced, steps[replaced] - 1)
        entries = np.asarray(actor.poses, dtype=float)
        inside = entries[held[rows] + np.concatenate([np.arange(1, s) for s in steps[replaced]])]
        pose = (inside[:, 1], inside[:, 2], inside[:, 3])
        from_start = _separation(outline, outline_at(rows), body, pose)
        from_end = _separation(outline, outline_at(rows + 1), body, pose)
        keep(_gap_bound(from_start, from_end, half_chord[rows], turn[rows]), rows, j)

    i = int(np.argmin(lowest))
    return GapBound(
        bound_m=round(float(lowest[i]), VALUE_DECIMALS),
        start_s=round(float(times[i]), STAMP_DECIMALS),
        end_s=round(float(times[i + 1]), STAMP_DECIMALS),
        body=bodies[int(lowest_body[i])].name,
    )


def _unknown_span(actor: ActorTrack, times: np.ndarray) -> tuple[float, float] | None:
    """Return the first span holding a sample where *actor*'s pose is unknown, or ``None``.

    Args:
        actor: The actor's applied poses and unplaced updates.
        times: The track's sample times in the window.

    Returns:
        ``(start_s, end_s)`` from an unplaced update to the actor's next
        entry, ``end_s`` infinite when no entry follows.
    """
    stamps = np.asarray([pose[0] for pose in actor.poses], dtype=float)
    for start_s in sorted(actor.unplaced_s):
        later = stamps[stamps >= start_s]
        end_s = float(later[0]) if later.size else math.inf
        if np.any((times >= start_s) & (times < end_s)):
            return start_s, end_s
    return None


def _taken_over_late(actor: ActorTrack) -> ActorTrack:
    """Return *actor*'s record with every entry taking over at the latest time the engine can have applied it."""
    return actor.model_copy(update={"poses": [(*p[:7], p[8], p[8]) for p in actor.poses]})


def _bounding_radius(body: PlanBody) -> float:
    """Return the radius of the circle around *body*'s center that holds it."""
    if body.shape == "circle":
        return body.radius
    return math.hypot(body.size_x, body.size_y) / 2.0


def measure_world_clearance(
    track: "Sequence[tuple[float, ...]]",
    source: str,
    footprint: "Sequence[tuple[float, float]]",
    window: tuple[float | None, float | None],
    statics: "Sequence[PlanBody]",
    actors: "Sequence[ActorTrack]",
) -> WorldClearance:
    """Return the run's smallest separation between the outline and every body.

    Args:
        track: The world-frame ``(t_s, x, y, yaw, ...)`` samples, in order.
        source: The track's source tag.
        footprint: The outline's vertices in the robot's base frame.
        window: The measurement's start and stop stamps, ``None`` for open.
        statics: The world's static bodies.
        actors: Every actor's applied poses.

    Returns:
        The reading, or a :class:`WorldClearance` whose ``skip_reason``
        says why the window gives none.
    """
    start_s, stop_s = window
    samples = np.asarray([s[:4] for s in track], dtype=float).reshape(-1, 4)
    keep = np.ones(len(samples), dtype=bool)
    if start_s is not None:
        keep &= samples[:, 0] >= start_s
    if stop_s is not None:
        keep &= samples[:, 0] <= stop_s
    samples = samples[keep]
    if len(samples) == 0:
        return WorldClearance(
            source=source, skip_reason="no world-frame track sample in the window"
        )
    outline = np.asarray(footprint, dtype=float)
    times, x, y, yaw = samples[:, 0], samples[:, 1], samples[:, 2], samples[:, 3]
    for actor in actors:
        span = _unknown_span(actor, times)
        if span is not None:
            until = "" if math.isinf(span[1]) else f" to t={span[1]:.1f} s"
            return WorldClearance(
                source=source,
                skip_reason=(
                    f"the actors' record contains no pose for {actor.name} from t={span[0]:.1f} s{until}"
                ),
            )
        entries = np.asarray(actor.poses, dtype=float)
        inside = (entries[:, 0] > times[0]) & (entries[:, 0] <= times[-1])
        broken = inside & ~np.isfinite(entries[:, 1:]).all(axis=1)
        if broken.any():
            return WorldClearance(
                source=source,
                skip_reason=(
                    f"the actors' record contains a pose for {actor.name} at "
                    f"t={entries[broken][0, 0]:.1f} s that is not a finite number"
                ),
            )
        read_s = np.asarray(actor.broken_reads_s, dtype=float)
        first_s = times[0] if start_s is None else start_s
        last_s = times[-1] if stop_s is None else stop_s
        broken_read = read_s[(read_s >= first_s) & (read_s <= last_s)]
        if broken_read.size:
            return WorldClearance(
                source=source,
                skip_reason=(
                    f"the actors' record contains a reading of {actor.name} at "
                    f"t={broken_read[0]:.1f} s that is not a finite number"
                ),
            )
    n = len(times)
    outline_radius = float(np.max(np.hypot(outline[:, 0], outline[:, 1])))
    bodies: list[PlanBody] = list(statics) + [_actor_plan_body(actor) for actor in actors]
    if not bodies:
        return WorldClearance(source=source, skip_reason="the world contains no body to measure")
    reach = np.asarray([_bounding_radius(b) for b in bodies])

    # From apply_s to applied_by_s the actor is at the entry or at the one before it, so both are read.
    readings = [actors]
    if any(p[8] > p[7] for actor in actors for p in actor.poses):
        readings.append([_taken_over_late(actor) for actor in actors])
    placed: list[tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], np.ndarray]] = []
    for tracks in readings:
        body_poses = [(np.full(n, b.x), np.full(n, b.y), np.full(n, b.yaw)) for b in statics]
        body_poses += [_carried_poses(track, times) for track in tracks]
        centers = np.stack([np.stack(p[:2], axis=-1) for p in body_poses], axis=1)
        distance = np.hypot(centers[..., 0] - x[:, None], centers[..., 1] - y[:, None])
        placed.append((body_poses, distance))
    lower = np.stack([distance - outline_radius - reach[None, :] for _, distance in placed])
    farthest = np.stack([distance + outline_radius for _, distance in placed])
    joint_upper = farthest.max(axis=0).min(axis=1)
    # A body that cannot be nearest keeps its lower bounds, judged jointly for samples and per reading.
    separations = lower.copy()
    unmeasured = np.zeros(n, dtype=bool)
    for j, body in enumerate(bodies):
        joint = lower[:, :, j].max(axis=0) <= joint_upper
        for r, (body_poses, _) in enumerate(placed):
            rows = np.flatnonzero(joint | (lower[r, :, j] <= farthest[r].min(axis=1)))
            if rows.size == 0:
                continue
            bx, by, byaw = body_poses[j]
            values = _separation(
                outline, (x[rows], y[rows], yaw[rows]), body, (bx[rows], by[rows], byaw[rows])
            )
            measured = np.isfinite(values)
            unmeasured[rows[~measured]] = True
            separations[r, rows, j] = np.where(measured, values, lower[r, rows, j])
    # An actor is at either pose, so a body takes the larger and a FAIL needs both under the clearance floor.
    by_body = separations.max(axis=0)
    nearest = by_body.min(axis=1)
    unmeasured |= ~np.isfinite(nearest)
    if unmeasured.any():
        return WorldClearance(
            source=source,
            skip_reason=f"a pose at t={times[np.argmax(unmeasured)]:.1f} s is not a finite number",
        )
    k = int(np.argmin(nearest))
    gaps = [
        _lowest_gap(samples, outline, outline_radius, bodies, body_poses, separations[r], tracks)
        for r, (tracks, (body_poses, _)) in enumerate(zip(readings, placed))
    ]
    # The gap's bound takes the lower of the two, so a clearance floor between them makes the run inconclusive.
    gap = min(gaps, key=lambda g: g.bound_m) if gaps[0] is not None else None
    return WorldClearance(
        min_clearance_m=round(float(nearest[k]), VALUE_DECIMALS),
        stamp_s=round(float(times[k]), STAMP_DECIMALS),
        body=bodies[int(by_body[k].argmin())].name,
        source=source,
        samples=[round_timed_sample(float(t), float(v)) for t, v in zip(times, nearest)],
        gap=gap,
    )
