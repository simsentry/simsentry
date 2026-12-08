#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Plot a replay bundle as a floor plan carrying the drive that was measured.

Draws the seed's layout with the marks the seed preview uses, then overlays the
recorded robot trajectory, the recorded actor tracks and the gate verdicts.
Writes a PNG, or an MP4 when the output path names one.

Usage::

    python3 tools/visualize_run.py \\
        --replay output/replays/wh_nav_bas_001 \\
        --output output/viz/wh_nav_bas_001.png
"""

from __future__ import annotations

import argparse
import bisect
import gzip
import json
import math
import sys
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from simsentry.adapters.identifiers import actor_pose_key
from simsentry.eval.gates import (
    SitePolicy,
    effective_speed_ceiling,
    effective_zone_limits,
    speed_excursions,
    speed_zone_excursions,
)
from simsentry.eval.metrics import CONTACTS_LOG_NAME, contact_collision_stamps
from simsentry.robot_outline import Point, RobotOutline
from simsentry.scenarios.loader import (
    DynamicActor,
    ScenarioSeed,
    SchemaValidationError,
    load_seed,
)
from simsentry.tools import floorplan
from simsentry.tools.floorplan import (
    FORKLIFT_SIZE,
    THEMES,
    LabelRequest,
    LayoutGeometry,
    Theme,
    actor_color,
    actor_footprint_radius,
    actor_patch,
    base_legend_handles,
    axes_fraction_below,
    draw_actor_trigger,
    draw_aisle_dimension,
    draw_envelope,
    draw_key_value_block,
    draw_legend,
    draw_notes_banner,
    draw_obstacles,
    draw_spec_block,
    draw_start_goal,
    draw_zones,
    finalize_layout,
    new_floorplan_figure,
    place_labels,
    require_matplotlib,
    rotated_rect_corners,
    save_floorplan,
)
from simsentry.tools.visualize_seed import build_layout_geometry
from simsentry.worlds.generator import ROBOT_RADIUS_DEFAULT, params_from_seed

_VIDEO_FPS: int = 10
_VIDEO_BITRATE: int = 2000
# Seconds the last frame is held so the verdicts can be read.
_VIDEO_HOLD_S: float = 4.0
_HEADING_ARROW_RADII: float = 2.0
# Severity order and banner token for each gate status, worst first.
_GATE_STATUS_TOKENS: dict[str, str] = {"failed": "FAIL", "skipped": "SKIP", "passed": "PASS"}
_TIMEOUT_REASON_TEXT: dict[str, str] = {
    "sim_budget_spent": "sim budget spent",
    "sim_clock_stalled": "sim clock stalled",
    "wall_budget_spent": "wall budget spent, no /clock",
    "wall_backstop": "wall backstop",
}
# Actor tracks shorter than this get no direction arrow.
_ARROW_MIN_TRACK_M: float = 0.5
_EVENT_MARKERS: dict[str, str] = {
    "speed": "X",
    "collision": "*",
    "forbidden": "^",
    "clearance": "o",
}
_EVENT_LEGEND: dict[str, str] = {
    "speed": "Speed violation",
    "collision": "Collision",
    "forbidden": "Forbidden-zone entry",
    "clearance": "Closest approach",
}
_HOLLOW_EVENT_KINDS: frozenset[str] = frozenset({"clearance"})


@dataclass(frozen=True)
class Track:
    """A world-frame path whose samples are ``(t_s, x, y, yaw)`` on the sim clock.

    Attributes:
        samples: Ordered samples, ``yaw`` the recorded heading.
        source: What recorded the path, named for the plot's spec block.
        speeds: The speed at each sample, where the recording has one.
        carries: Per entry of an actor's record, ``(vx, vy, wz, apply_s)``:
            the engine moves the actor at that velocity from ``apply_s``.
    """

    samples: list[tuple[float, float, float, float]]
    source: str
    speeds: tuple[float, ...] | None = None
    carries: tuple[tuple[float, float, float, float], ...] | None = None

    @cached_property
    def times(self) -> tuple[float, ...]:
        return tuple(s[0] for s in self.samples)

    @property
    def start_s(self) -> float:
        return self.samples[0][0]

    @property
    def end_s(self) -> float:
        return self.samples[-1][0]

    @property
    def length_m(self) -> float:
        return sum(math.dist(a[1:3], b[1:3]) for a, b in zip(self.samples, self.samples[1:]))


def _load_bundle(replay_dir: Path) -> tuple[ScenarioSeed, dict]:
    """Load the bundle's seed and result.

    Raises:
        SystemExit: When either file is missing, or the seed does not
            validate against the schema the loader enforces.
    """
    seed_path = replay_dir / "seed.yaml"
    result_path = replay_dir / "result.json"
    for path in (seed_path, result_path):
        if not path.is_file():
            raise SystemExit(f"{path} is missing; the replay bundle is incomplete")
    try:
        seed = load_seed(seed_path)
    except SchemaValidationError as exc:
        raise SystemExit(f"{seed_path} does not match the seed schema: {exc}") from exc
    return seed, json.loads(result_path.read_text(encoding="utf-8"))


def _robot_track(metrics: dict) -> Track | None:
    """Return the robot's path on the absolute sim clock, densest source first.

    The engine's own track is preferred over the rosbag's,
    and the rosbag's over the odom stream. The rosbag's samples count from
    its earliest stamp, so they are only usable when the run recorded
    that stamp.

    Returns:
        The best available track, or ``None`` when the run recorded no
        timestamped robot positions.
    """
    ground_truth_speed = metrics.get("ground_truth_speed_track") or []
    if ground_truth_speed:
        return _speed_source_track(ground_truth_speed, "engine ground truth")

    rosbag = metrics.get("rosbag_metrics") or {}
    bag_track = rosbag.get("speed_track") or []
    first_stamp_s = rosbag.get("first_stamp_s")
    if bag_track and first_stamp_s is not None:
        return _speed_source_track(bag_track, "rosbag", offset_s=first_stamp_s)

    speed_track = metrics.get("speed_track") or []
    if speed_track:
        return _speed_source_track(speed_track, "odom stream")
    return None


def _speed_source_track(samples: list, source: str, offset_s: float = 0.0) -> Track:
    """Build a track from ``(t, x, y, yaw, speed)`` samples, shifting ``t`` by *offset_s*."""
    posed = [(offset_s + s[0], s[1], s[2], s[3]) for s in samples]
    return Track(posed, source, tuple(float(s[4]) for s in samples))


def _actor_tracks(
    replay_dir: Path,
    actor_count: int,
) -> tuple[list[Track | None], dict[str, dict | None]]:
    """Return the driver's recorded actor tracks and its trigger records.

    Returns:
        One track per dynamic actor, ``None`` where the driver logged
        none, and the ``{actor_name: record | None}`` trigger map.

    Raises:
        SystemExit: When the log exists but does not parse, so a missing
            actor overlay is never mistaken for a scenario without actors.
    """
    log_path = replay_dir / "actor_positions.json"
    if not log_path.is_file():
        return [None] * actor_count, {}
    try:
        raw = json.loads(log_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"{log_path} is not valid JSON ({exc}); actor tracks cannot be drawn"
        ) from exc

    triggers = raw.get("triggers") or {}
    tracks: list[Track | None] = []
    for i in range(actor_count):
        entries = raw.get(actor_pose_key(i)) or []
        if not entries:
            tracks.append(None)
            continue
        samples = [(e[0], e[1], e[2], e[3]) for e in entries]
        carries = tuple((e[4], e[5], e[6], e[7]) for e in entries)
        tracks.append(Track(samples, "actor driver", carries=carries))
    return tracks, triggers


def _dispatch_origin(result: dict, robot: Track) -> tuple[float, bool]:
    """Return the sim-clock instant to count the timeline from.

    The playback counts from goal dispatch, and the robot and actor tracks
    are both shifted onto it. A run that observed no ``/clock`` at
    dispatch recorded no such instant; the first robot sample stands in.

    Returns:
        The origin in absolute sim seconds and whether it is goal dispatch.
    """
    dispatch = result.get("nav_dispatch_sim_s")
    if dispatch is None:
        return robot.start_s, False
    return float(dispatch), True


def _rebased(track: Track, origin_s: float) -> Track:
    """Return *track* with its samples counted from *origin_s*."""
    shifted = [(t - origin_s, x, y, yaw) for t, x, y, yaw in track.samples]
    carries = (
        None
        if track.carries is None
        else tuple((vx, vy, wz, a - origin_s) for vx, vy, wz, a in track.carries)
    )
    return Track(shifted, track.source, track.speeds, carries)


def _actor_pose_at(track: Track, t_s: float) -> tuple[float, float, float]:
    """Return an actor's ``(x, y, yaw)`` at *t_s*, the first pose before its record starts.

    From when each entry takes effect, the engine moves the actor at the entry's velocity until the
    next entry takes effect.
    """
    if track.carries is None:
        i = bisect.bisect_right(track.times, t_s) - 1
        _, x, y, yaw = track.samples[max(0, i)]
        return x, y, yaw
    # An entry takes effect when the engine applied it.
    i = bisect.bisect_right([c[3] for c in track.carries], t_s) - 1
    _, x, y, yaw = track.samples[max(0, i)]
    if i < 0:
        return x, y, yaw
    vx, vy, wz, apply_s = track.carries[i]
    since = t_s - apply_s
    return x + vx * since, y + vy * since, yaw + wz * since


def _position_at(track: Track, t_s: float) -> tuple[float, float, float]:
    """Return the interpolated ``(x, y, yaw)`` at *t_s*, holding at both ends."""
    samples = track.samples
    if t_s <= samples[0][0]:
        return samples[0][1], samples[0][2], samples[0][3]
    if t_s >= samples[-1][0]:
        return samples[-1][1], samples[-1][2], samples[-1][3]
    i = bisect.bisect_right(track.times, t_s)
    t0, x0, y0, yaw0 = samples[i - 1]
    t1, x1, y1, _ = samples[i]
    frac = 0.0 if t1 <= t0 else (t_s - t0) / (t1 - t0)
    return x0 + (x1 - x0) * frac, y0 + (y1 - y0) * frac, yaw0


@dataclass(frozen=True)
class _Event:
    """One measured moment worth a mark on the floor plan.

    Attributes:
        kind: A key of :data:`_EVENT_MARKERS`.
        t_s: When it happened on the timeline, ``None`` for a mark that
            belongs to the end of the drive.
        x: Where the robot was.
        y: Where the robot was.
        caption: Text placed beside the mark.
        color: Mark color.
        partner: A second point the mark is tied to by a line, if any.
    """

    kind: str
    t_s: float | None
    x: float
    y: float
    caption: str
    color: str
    partner: tuple[float, float] | None = None


def _site_policy(result: dict) -> SitePolicy | None:
    raw = result.get("site_policy")
    return SitePolicy.model_validate(raw) if raw else None


def _armed_zones(seed: ScenarioSeed) -> list:
    """Return the seed's speed zones when its zone gate is armed, else none."""
    if seed.gates.speed_zone_violation is None:
        return []
    return list(seed.layout.speed_zones or [])


def _armed_ceiling(seed: ScenarioSeed, result: dict) -> float | None:
    """Return the ceiling the seed's ``max_speed_mps`` gate judged, ``None`` when unarmed."""
    if seed.gates.max_speed_mps is None:
        return None
    ceiling, _ = effective_speed_ceiling(seed.gates, _site_policy(result))
    return ceiling


def _ceiling_speed_series(metrics: dict) -> list[tuple[float, float]]:
    """Return the timed ``(t_s, speed)`` samples behind the ceiling gate's reading.

    The gate reads the rosbag when the run recorded one and the odom
    stream otherwise; both come back on the absolute sim clock. Empty
    when the source kept only its peak, so no mark is drawn for a
    reading the plot cannot place on the floor plan.
    """
    rosbag = metrics.get("rosbag_metrics") or {}
    if rosbag.get("max_speed_mps") is not None:
        first_stamp_s = rosbag.get("first_stamp_s")
        if first_stamp_s is None:
            return []
        return [(first_stamp_s + t, v) for t, v in rosbag.get("speed_samples") or []]
    samples = metrics.get("speed_samples")
    if samples:
        return [(t, v) for t, v in samples]
    return [(t, v) for t, _, _, _, v in metrics.get("speed_track") or []]


def _over_ceiling_flags(
    seed: ScenarioSeed, result: dict, origin_s: float, robot: Track
) -> list[bool]:
    """Flag each robot sample inside an excursion the ceiling gate counted.

    The excursions come from the ceiling gate's own series, so a track
    from another source is painted where the judged reading was over,
    never where its own speed was.
    """
    ceiling = _armed_ceiling(seed, result)
    series = _ceiling_speed_series(result.get("metrics") or {})
    if ceiling is None or not series:
        return [False] * len(robot.samples)
    speed_at = {t: v for t, v in series}
    spans = [
        (start - origin_s, end - origin_s, speed_at.get(end, 0.0) > ceiling)
        for start, end, _ in speed_excursions(series, ceiling)
    ]
    return [
        any(_within_excursion(t, start, end, open_ended) for start, end, open_ended in spans)
        for t in robot.times
    ]


def _within_excursion(t: float, start: float, end: float, open_ended: bool) -> bool:
    """Whether the sample at *t* was over the limit during an excursion from *start* to *end*.

    The sample that closed an excursion is under the limit and stays
    unpainted; *open_ended* means the excursion instead ran to a last
    sample that was still over, which is painted.
    """
    return start <= t < end or (open_ended and t == end)


def _over_limit_mask(seed: ScenarioSeed, result: dict, origin_s: float, robot: Track) -> list[bool]:
    """Flag each robot sample driving faster than a limit a gate in this seed judged.

    Zone limits are judged on the drawn track, the zone gate's own
    source. The ceiling is judged on the series behind the ceiling
    gate's reading. Painting the path for a limit no gate judged, or
    from a source no gate read, would show a failure the results block
    does not carry. The zone stretch painted is therefore the excursion
    the gate counted, not every sample over the limit.
    """
    over_ceiling = _over_ceiling_flags(seed, result, origin_s, robot)
    if robot.speeds is None:
        return over_ceiling
    zones = _armed_zones(seed)
    limits = effective_zone_limits(zones, seed.gates, _site_policy(result))
    track = [(t, x, y, yaw, v) for (t, x, y, yaw), v in zip(robot.samples, robot.speeds)]
    excursions, _ = speed_zone_excursions(track, zones, limits)
    mask: list[bool] = []
    for (t, x, y, _yaw), speed, ceiling_over in zip(robot.samples, robot.speeds, over_ceiling):
        zone_over = any(
            _within_excursion(
                t, start, end, zones[index].contains(x, y) and speed > limits[index].limit_mps
            )
            for start, end, _peak, index in excursions
        )
        mask.append(ceiling_over or zone_over)
    return mask


def _speed_events(
    seed: ScenarioSeed, result: dict, origin_s: float, robot: Track, theme: Theme
) -> list[_Event]:
    """Mark each speed-zone violation and each over-ceiling excursion, from the gates' sources."""
    events: list[_Event] = []
    zones = _armed_zones(seed)
    if zones and robot.speeds is not None:
        limits = effective_zone_limits(zones, seed.gates, _site_policy(result))
        track = [(t, x, y, yaw, v) for (t, x, y, yaw), v in zip(robot.samples, robot.speeds)]
        excursions, _ = speed_zone_excursions(track, zones, limits)
        for start, end, peak, index in excursions:
            t = max((s for s in track if start <= s[0] <= end), key=lambda s: s[4])[0]
            x, y, _ = _position_at(robot, t)
            caption = f"{peak:.2f} m/s in zone {index} (limit {limits[index].limit_mps:.2f})"
            events.append(_Event("speed", t, x, y, caption, theme.zone_forbidden))
    ceiling = _armed_ceiling(seed, result)
    series = _ceiling_speed_series(result.get("metrics") or {})
    if ceiling is not None and series:
        for start, end, peak in speed_excursions(series, ceiling):
            stamp = max((s for s in series if start <= s[0] <= end), key=lambda s: s[1])[0]
            t = stamp - origin_s
            x, y, _ = _position_at(robot, t)
            caption = f"peak {peak:.2f} m/s over the {ceiling:.2f} m/s ceiling"
            events.append(_Event("speed", t, x, y, caption, theme.zone_forbidden))
    return events


def _forbidden_entries(seed: ScenarioSeed, robot: Track, theme: Theme) -> list[_Event]:
    """Mark where the drawn path enters a forbidden zone, one mark per entry."""
    zones = list(seed.layout.forbidden_zones or [])
    if seed.gates.forbidden_zone_entry is None or not zones:
        return []
    events: list[_Event] = []
    inside = False
    for t, x, y, _ in robot.samples:
        hit = next(
            (
                i
                for i, zone in enumerate(zones)
                if zone.x_min <= x <= zone.x_max and zone.y_min <= y <= zone.y_max
            ),
            None,
        )
        if hit is not None and not inside:
            label = zones[hit].label or f"forbidden zone {hit}"
            events.append(_Event("forbidden", t, x, y, f"entered {label}", theme.zone_forbidden))
        inside = hit is not None
    return events


def _open_contacts_log(replay_dir: Path):
    """Open the bundle's contact stream for reading, or return ``None`` without one."""
    gz_path = replay_dir / f"{CONTACTS_LOG_NAME}.gz"
    if gz_path.is_file():
        return gzip.open(gz_path, "rt", encoding="utf-8", errors="replace")
    plain_path = replay_dir / CONTACTS_LOG_NAME
    if plain_path.is_file():
        return open(plain_path, encoding="utf-8", errors="replace")
    return None


def _collision_events(
    replay_dir: Path, origin_s: float, robot: Track, theme: Theme
) -> list[_Event]:
    """Mark where the robot was at the start of each recorded collision."""
    stream = _open_contacts_log(replay_dir)
    if stream is None:
        return []
    with stream:
        stamps = contact_collision_stamps(stream)
    events: list[_Event] = []
    for stamp in stamps or []:
        if stamp is None:
            continue
        t = stamp - origin_s
        x, y, _ = _position_at(robot, t)
        events.append(
            _Event("collision", t, x, y, f"collision at t={t:.1f}s", theme.zone_forbidden)
        )
    return events


def _clearance_event(result: dict, origin_s: float, robot: Track, theme: Theme) -> _Event | None:
    """Mark where the robot's body came closest to a body SimSentry put in the world.

    ``None`` when the run gave no clearance reading. Drawn whether or not
    the seed judges clearance: the reading is a measurement, not a verdict.
    """
    metrics = result.get("metrics") or {}
    stamp, min_clearance = metrics.get("min_clearance_stamp_s"), metrics.get("min_clearance_m")
    if stamp is None or min_clearance is None:
        return None
    t = stamp - origin_s
    x, y, _ = _position_at(robot, t)
    caption = f"clearance {min_clearance:.2f} m"
    if metrics.get("clearance_body"):
        caption += f" to {metrics['clearance_body']}"
    return _Event("clearance", t, x, y, caption, theme.zone_speed)


def _robot_outline(result: dict) -> RobotOutline | None:
    raw = result.get("robot_outline")
    return RobotOutline.model_validate(raw) if raw else None


def _robot_radius(outline: RobotOutline | None) -> float:
    """Return a radius enclosing the robot's body, the default when its outline is unknown."""
    return ROBOT_RADIUS_DEFAULT if outline is None else outline.bounding_radius_m()


def _robot_polygon(outline: RobotOutline, x: float, y: float, yaw: float) -> list[Point]:
    """Return the outline's polygon placed at a world pose."""
    c, s = math.cos(yaw), math.sin(yaw)
    return [(x + c * px - s * py, y + s * px + c * py) for px, py in outline.footprint]


def _trail_until(track: Track, t_s: float) -> tuple[list[float], list[float]]:
    """Return the x and y series of every sample recorded up to *t_s*."""
    xs = [x for t, x, _, _ in track.samples if t <= t_s]
    ys = [y for t, _, y, _ in track.samples if t <= t_s]
    return xs, ys


def _draw_heading(ax, x: float, y: float, yaw: float, reach: float, theme: Theme):
    """Draw the robot's heading tick of length *reach* and return its line artist."""
    (line,) = ax.plot(
        [x, x + reach * math.cos(yaw)],
        [y, y + reach * math.sin(yaw)],
        color=theme.trail,
        linewidth=1.6,
        zorder=13,
    )
    return line


def _robot_marker(ax, x: float, y: float, yaw: float, outline: RobotOutline | None, theme: Theme):
    """Draw the robot's body at a pose and return its patch.

    The patch is the outline's polygon, or a circle when the outline is
    unknown.
    """
    style = {
        "fill": True,
        "facecolor": theme.trail,
        "edgecolor": theme.surface_ax,
        "linewidth": 1.0,
        "zorder": 12,
    }
    if outline is None:
        patch = floorplan.mpatches.Circle((x, y), ROBOT_RADIUS_DEFAULT, **style)
    else:
        patch = floorplan.mpatches.Polygon(_robot_polygon(outline, x, y, yaw), closed=True, **style)
    ax.add_patch(patch)
    return patch


def _move_robot_patch(patch, outline: RobotOutline | None, x: float, y: float, yaw: float):
    """Reposition the robot's patch in place."""
    if outline is None:
        patch.set_center((x, y))
    else:
        patch.set_xy(_robot_polygon(outline, x, y, yaw))


def _verdict_detail(verdict: dict) -> str:
    """Return a gate's measured value, falling back to its own message.

    The message repeats the status token and the gate name that the rendered
    line already shows, so both are stripped off the front.
    """
    if verdict.get("actual"):
        return verdict["actual"]
    detail = (verdict.get("message") or "").strip()
    for token in _GATE_STATUS_TOKENS.values():
        if detail.upper().startswith(f"{token}:"):
            detail = detail[len(token) + 1 :].lstrip()
            break
    name = verdict.get("gate_name") or ""
    if name and detail.startswith(name):
        detail = detail[len(name) :].lstrip()
    return detail or "no measurement"


def _gate_rows(seed: ScenarioSeed, result: dict) -> list[tuple[str, str]]:
    """Build the verdict rows for the gates this seed arms, worst first.

    Gates absent from the seed are dropped: the run reports a verdict for
    every gate the config knows about, and the ones this scenario never
    armed say nothing about it.
    """
    armed = {name for name, value in seed.gates.model_dump().items() if value is not None}
    verdicts = [
        v
        for v in ((result.get("gate_evaluation") or {}).get("verdicts") or [])
        if v.get("gate_name") in armed
    ]
    rank = {status: i for i, status in enumerate(_GATE_STATUS_TOKENS)}
    rows: list[tuple[str, str]] = []
    for verdict in sorted(verdicts, key=lambda v: rank.get(v.get("status"), len(rank))):
        token = _GATE_STATUS_TOKENS.get(verdict.get("status", ""), "????")
        expected = verdict.get("expected")
        limit = f", expected {expected}" if expected else ""
        rows.append((token, f"{verdict.get('gate_name', '?')}: {_verdict_detail(verdict)}{limit}"))
    summary = (result.get("gate_evaluation") or {}).get("summary") or "not evaluated"
    return [("GATES", summary), *rows]


def _timeline_notes(anchored: bool) -> list[str]:
    """State every way the played-back timeline falls short of the recorded one."""
    if anchored:
        return []
    return ["No /clock reading was recorded at goal dispatch, so t=0 is the first robot sample."]


def _drive_text(result: dict) -> str:
    """Name how long the drive took, on the sim clock where the run kept one."""
    nav_wall_s = result.get("nav_duration_s")
    if nav_wall_s is None:
        return "not attempted"
    nav_sim_s = result.get("nav_sim_duration_s")
    if nav_sim_s is None:
        return f"{float(nav_wall_s):.0f} s wall"
    return f"{float(nav_sim_s):.0f} s sim ({float(nav_wall_s):.0f} s wall)"


def _nav_text(result: dict) -> str:
    """Name the navigation outcome, and which bound ended a timed-out one."""
    nav = str(result.get("nav_status") or "not attempted")
    reason = result.get("nav_timeout_reason")
    if reason:
        nav += f" ({_TIMEOUT_REASON_TEXT.get(reason, str(reason).replace('_', ' '))})"
    return nav


def _spec_rows(seed: ScenarioSeed, result: dict, robot: Track) -> list[tuple[str, str]]:
    """Build the spec rows naming what the run was and what it measured."""
    return [
        ("ARCHETYPE", seed.layout.archetype.replace("_", " ")),
        ("ENGINE", str(result.get("engine") or "gazebo")),
        ("ROBOT", str(result.get("robot_model") or "unknown")),
        ("NAV", _nav_text(result)),
        ("DRIVE", _drive_text(result)),
        ("PATH", f"{robot.length_m:.1f} m from {robot.source} ({len(robot.samples)} samples)"),
    ]


def _event_legend_color(kind: str, theme: Theme) -> str:
    if kind in ("speed", "collision", "forbidden"):
        return theme.zone_forbidden
    if kind == "clearance":
        return theme.zone_speed
    return theme.ink


def _event_marker_style(kind: str, color: str, theme: Theme) -> dict:
    """Return the marker keyword arguments shared by a mark and its legend key."""
    hollow = kind in _HOLLOW_EVENT_KINDS
    return {
        "marker": _EVENT_MARKERS[kind],
        "linestyle": "none",
        "color": color,
        "markerfacecolor": "none" if hollow else color,
        "markeredgecolor": color if hollow else theme.surface_ax,
        "markeredgewidth": 1.4 if hollow else 0.8,
        "markersize": 12 if kind == "collision" else 9,
    }


def _legend_handles(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    has_obstruction: bool,
    actors: list[Track | None],
    events: list[_Event],
    over_limit: bool,
    theme: Theme,
) -> list:
    """Build the legend in draw order, naming each actor by type and behavior."""
    handles = base_legend_handles(seed, geometry, has_obstruction, theme)
    handles.append(
        floorplan.mlines.Line2D([], [], color=theme.trail, linewidth=2.0, label="Robot path"),
    )
    if over_limit:
        handles.append(
            floorplan.mlines.Line2D(
                [], [], color=theme.zone_forbidden, linewidth=2.6, label="Over the speed limit"
            ),
        )
    handles.append(
        floorplan.mlines.Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=theme.trail,
            markeredgecolor=theme.surface_ax,
            markersize=9,
            label="Robot final pose",
        )
    )
    for i, actor in enumerate(seed.actors_dynamic):
        traits = [actor.type, actor.behavior.replace("_", " ")]
        if actors[i] is None:
            traits.append("track not recorded")
        caption = f"Actor {i + 1} ({', '.join(traits)})"
        handles.append(
            floorplan.mlines.Line2D(
                [],
                [],
                marker="o",
                color=actor_color(theme, i),
                markerfacecolor=actor_color(theme, i),
                markeredgecolor=theme.surface_ax,
                markersize=8,
                linestyle="--",
                linewidth=1.8,
                label=caption,
            )
        )
        if actor.trigger is not None:
            handles.append(
                floorplan.mlines.Line2D(
                    [],
                    [],
                    marker="o",
                    color="none",
                    markerfacecolor="none",
                    markeredgecolor=actor_color(theme, i),
                    markeredgewidth=1.2,
                    markersize=11,
                    label=f"Actor {i + 1} trigger area",
                )
            )
    kinds = {event.kind for event in events}
    for kind, label in _EVENT_LEGEND.items():
        if kind in kinds:
            style = _event_marker_style(kind, _event_legend_color(kind, theme), theme)
            handles.append(floorplan.mlines.Line2D([], [], label=label, **style))
    return handles


def _draw_triggers(
    ax,
    seed: ScenarioSeed,
    triggers: dict[str, dict | None],
    labels: list,
    keepouts: list,
    theme: Theme,
) -> dict[str, float | None]:
    """Draw each trigger area and caption it with when it released its actor.

    Returns:
        The fire time behind each caption key, ``None`` where the trigger
        never fired.
    """
    fired_at: dict[str, float | None] = {}
    for i, actor in enumerate(seed.actors_dynamic):
        if actor.trigger is None:
            continue
        draw_actor_trigger(ax, actor.trigger, i, keepouts, theme)
        if actor_pose_key(i) not in triggers:
            continue
        record = triggers[actor_pose_key(i)]
        caption = f"T{i + 1} fired t={record['t_s']:.1f}s" if record else f"T{i + 1} never fired"
        key = f"trigger:{i}"
        fired_at[key] = record["t_s"] if record else None
        radius = actor.trigger.radius_m
        labels.append(
            LabelRequest(
                x=actor.trigger.x,
                y=actor.trigger.y + radius,
                text=caption,
                color=actor_color(theme, i),
                fontsize=7.5,
                owner=(
                    actor.trigger.x - radius,
                    actor.trigger.y - radius,
                    actor.trigger.x + radius,
                    actor.trigger.y + radius,
                ),
                key=key,
            )
        )
    return fired_at


@dataclass
class _Canvas:
    """The figure and the deferred work the base plate leaves behind."""

    fig: object
    ax: object
    theme: Theme
    geometry: LayoutGeometry
    labels: list
    keepouts: list
    has_obstruction: bool
    fired_at: dict[str, float | None]
    captions: dict = field(default_factory=dict)
    verdicts: object = None


@dataclass(frozen=True)
class _Run:
    """Everything the overlay draws, read from one replay bundle.

    Attributes:
        robot: The robot track, counted from the timeline origin.
        actors: The driver's actor tracks, which count from goal dispatch.
        anchored: Whether the origin is goal dispatch rather than the
            first robot sample.
        notes: Caveats shown in the banner under the plot.
        outline: The robot's body polygon, ``None`` when the run did not
            record one.
    """

    seed: ScenarioSeed
    result: dict
    robot: Track
    actors: list[Track | None]
    anchored: bool
    notes: list[str]
    events: list[_Event]
    over_limit: list[bool]
    outline: RobotOutline | None


def _draw_base_plate(
    seed: ScenarioSeed, geometry: LayoutGeometry, triggers: dict, theme: Theme
) -> _Canvas:
    """Draw the layout every floor plan of this seed shares."""
    fig, ax = new_floorplan_figure(theme)
    draw_envelope(ax, geometry, theme)

    labels: list[LabelRequest] = []
    keepouts: list[tuple[float, float, float, float]] = []
    has_obstruction = draw_obstacles(ax, geometry, keepouts, theme)
    draw_zones(ax, seed, labels, keepouts, theme)
    draw_aisle_dimension(ax, geometry, params_from_seed(seed).aisle_width_m, theme, keepouts)
    draw_start_goal(
        ax,
        seed.actors_robot.start,
        seed.actors_robot.goal,
        ROBOT_RADIUS_DEFAULT,
        keepouts,
        theme,
    )
    fired_at = _draw_triggers(ax, seed, triggers, labels, keepouts, theme)
    return _Canvas(fig, ax, theme, geometry, labels, keepouts, has_obstruction, fired_at)


def _draw_actor_endpoints(canvas: _Canvas, run: _Run) -> None:
    """Draw each actor's recorded track and mark where it started and finished."""
    theme = canvas.theme
    for i, actor in enumerate(run.seed.actors_dynamic):
        track = run.actors[i]
        color = actor_color(theme, i)
        if track is None:
            if actor.start is None:
                continue
            endpoints = [(actor.start.x, actor.start.y, actor.start.yaw, 0.9)]
        else:
            xs = [x for _, x, _, _ in track.samples]
            ys = [y for _, _, y, _ in track.samples]
            canvas.ax.plot(xs, ys, "--", color=color, linewidth=1.8, zorder=5)
            _draw_direction_arrow(canvas.ax, track, color)
            first, last = track.samples[0], track.samples[-1]
            endpoints = [
                (first[1], first[2], first[3], 0.35),
                (last[1], last[2], last[3], 0.9),
            ]
        for x, y, yaw, alpha in endpoints:
            canvas.ax.add_patch(
                actor_patch(
                    actor.type,
                    x,
                    y,
                    yaw,
                    fill=True,
                    facecolor=color,
                    edgecolor=theme.surface_ax,
                    linewidth=1,
                    alpha=alpha,
                    zorder=10,
                )
            )
        badge_offset = actor_footprint_radius(actor.type)
        anchor_x, anchor_y = endpoints[-1][0], endpoints[-1][1]
        marker_box = (
            anchor_x - badge_offset,
            anchor_y - badge_offset,
            anchor_x + badge_offset,
            anchor_y + badge_offset,
        )
        canvas.keepouts.append(marker_box)
        canvas.labels.append(
            LabelRequest(
                x=anchor_x,
                y=anchor_y + badge_offset,
                text=f"A{i + 1}",
                color=color,
                fontsize=8,
                weight="bold",
                owner=marker_box,
            )
        )


def _draw_direction_arrow(ax, track: Track, color: str) -> None:
    """Point an arrowhead along the track at its halfway point."""
    if track.length_m < _ARROW_MIN_TRACK_M:
        return
    walked = 0.0
    head = len(track.samples) - 1
    for i, (a, b) in enumerate(zip(track.samples, track.samples[1:]), start=1):
        walked += math.dist(a[1:3], b[1:3])
        if walked >= track.length_m / 2.0:
            head = i
            break
    tip = track.samples[head]
    tail = next(
        (
            s
            for s in reversed(track.samples[:head])
            if math.dist(s[1:3], tip[1:3]) >= _ARROW_MIN_TRACK_M / 2.0
        ),
        track.samples[0],
    )
    ax.annotate(
        "",
        xy=(tip[1], tip[2]),
        xytext=(tail[1], tail[2]),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.4, "shrinkA": 0, "shrinkB": 0},
        zorder=6,
    )


def _draw_events(canvas: _Canvas, run: _Run) -> list[tuple[float | None, list]]:
    """Draw every event mark and queue its caption.

    Returns:
        Each event's artists with the timeline instant that reveals them,
        ``None`` for the end of the drive.
    """
    reveals: list[tuple[float | None, list]] = []
    for n, event in enumerate(run.events):
        style = _event_marker_style(event.kind, event.color, canvas.theme)
        (mark,) = canvas.ax.plot([event.x], [event.y], zorder=14, **style)
        artists = [mark]
        if event.partner is not None:
            (tie,) = canvas.ax.plot(
                [event.x, event.partner[0]],
                [event.y, event.partner[1]],
                linestyle=":",
                color=event.color,
                linewidth=1.2,
                zorder=9,
            )
            artists.append(tie)
        reach = ROBOT_RADIUS_DEFAULT
        box = (event.x - reach, event.y - reach, event.x + reach, event.y + reach)
        key = f"event:{n}"
        canvas.keepouts.append(box)
        canvas.fired_at[key] = event.t_s
        canvas.labels.append(
            LabelRequest(
                x=event.x,
                y=event.y + reach,
                text=event.caption,
                color=event.color,
                fontsize=7.5,
                owner=box,
                key=key,
            )
        )
        reveals.append((event.t_s, artists))
    return reveals


def _finish(canvas: _Canvas, run: _Run, title: str) -> None:
    """Add the legend, margin blocks, title and note banner, then settle the layout."""
    theme = canvas.theme
    ax = canvas.ax
    handles = _legend_handles(
        run.seed,
        canvas.geometry,
        canvas.has_obstruction,
        run.actors,
        run.events,
        any(run.over_limit),
        theme,
    )
    legend = draw_legend(ax, handles, theme)
    draw_spec_block(ax, _spec_rows(run.seed, run.result, run.robot), theme)
    ax.set_title(title, color=theme.ink, fontsize=14, fontweight="bold")
    banner = draw_notes_banner(ax, run.notes, theme)
    # Labels resolve against display coordinates, so the axes box must be final.
    finalize_layout(canvas.fig)
    canvas.verdicts = draw_key_value_block(
        ax,
        _gate_rows(run.seed, run.result),
        theme,
        y=axes_fraction_below(ax, legend),
        va="top",
        color=theme.ink,
    )
    canvas.captions = place_labels(ax, canvas.labels, canvas.keepouts, theme, banner)


def _render_still(canvas: _Canvas, run: _Run, output_path: Path) -> Path:
    """Draw the whole drive at once and save it as a still."""
    theme = canvas.theme
    xs = [x for _, x, _, _ in run.robot.samples]
    ys = [y for _, _, y, _ in run.robot.samples]
    canvas.ax.plot(xs, ys, "-", color=theme.trail, linewidth=2.0, zorder=7)
    _over_limit_collection(canvas.ax, _over_limit_segments(run), theme)

    _draw_actor_endpoints(canvas, run)
    _draw_events(canvas, run)

    _, x, y, yaw = run.robot.samples[-1]
    _robot_marker(canvas.ax, x, y, yaw, run.outline, theme)
    reach = _robot_radius(run.outline)
    _draw_heading(canvas.ax, x, y, yaw, reach * _HEADING_ARROW_RADII, theme)
    canvas.keepouts.append((x - reach, y - reach, x + reach, y + reach))

    status = str(run.result.get("status") or "unknown").upper()
    _finish(canvas, run, f"SimSentry: {run.seed.id}  [{status}]")
    return save_floorplan(canvas.fig, output_path)


def _over_limit_segments(run: _Run, t_s: float | None = None) -> list[list[tuple[float, float]]]:
    """Return the path segments driven over the speed limit, up to *t_s* when one is given."""
    samples = run.robot.samples
    mask = run.over_limit
    return [
        [(a[1], a[2]), (b[1], b[2])]
        for a, b, over_a, over_b in zip(samples, samples[1:], mask, mask[1:])
        if (over_a or over_b) and (t_s is None or b[0] <= t_s)
    ]


def _over_limit_collection(ax, segments: list, theme: Theme):
    """Add the collection that redraws over-limit stretches of the path in the failure color.

    Returns:
        The collection, so playback can grow it with the trail.
    """
    from matplotlib.collections import LineCollection

    collection = LineCollection(segments, colors=theme.zone_forbidden, linewidths=2.6, zorder=8)
    ax.add_collection(collection, autolim=False)
    return collection


def _actor_origin(actor: DynamicActor, track: Track | None) -> tuple[float, float, float]:
    """Return where an actor's marker stands before its own clock starts."""
    if track is not None:
        return track.samples[0][1], track.samples[0][2], track.samples[0][3]
    if actor.start is not None:
        return actor.start.x, actor.start.y, actor.start.yaw
    return 0.0, 0.0, 0.0


def _move_actor_patch(patch, actor_type: str, x: float, y: float, yaw: float) -> None:
    """Reposition an actor's patch in place, keeping its to-scale footprint."""
    if actor_type == "forklift":
        patch.set_xy(rotated_rect_corners(x, y, FORKLIFT_SIZE[0], FORKLIFT_SIZE[1], yaw))
    else:
        patch.set_center((x, y))


def _playback_frames(span_s: float, playback: int) -> tuple[int, float]:
    """Return the frame count and the sim seconds each frame advances.

    Args:
        span_s: Timeline length to play back.
        playback: Sim seconds per second of video, a whole number so the
            title can state it plainly.

    Returns:
        ``(frames, step_s)``: the last frame lands on the end of the span.
    """
    step_s = playback / _VIDEO_FPS
    frames = max(2, math.ceil(span_s / step_s) + 1)
    return frames, step_s


def _render_video(canvas: _Canvas, run: _Run, output_path: Path, playback: int) -> Path:
    """Play the drive back on the shared timeline and save it as an MP4."""
    from matplotlib import animation

    if not animation.FFMpegWriter.isAvailable():
        raise SystemExit(
            "Writing an MP4 needs ffmpeg on PATH; install it or name a .png output instead"
        )

    theme = canvas.theme
    ax = canvas.ax
    tracks = [run.robot] + [t for t in run.actors if t is not None]
    t_start = min(t.start_s for t in tracks)
    t_end = max(t.end_s for t in tracks)
    frames, step_s = _playback_frames(t_end - t_start, playback)
    hold_frames = int(_VIDEO_HOLD_S * _VIDEO_FPS)

    (trail,) = ax.plot([], [], "-", color=theme.trail, linewidth=2.0, zorder=7)
    over_limit = _over_limit_collection(ax, [], theme)
    _, x0, y0, yaw0 = run.robot.samples[0]
    robot_patch = _robot_marker(ax, x0, y0, yaw0, run.outline, theme)
    reach = _robot_radius(run.outline) * _HEADING_ARROW_RADII
    heading = _draw_heading(ax, x0, y0, yaw0, reach, theme)

    actor_trails = []
    actor_patches = []
    for i, actor in enumerate(run.seed.actors_dynamic):
        color = actor_color(theme, i)
        (line,) = ax.plot([], [], "--", color=color, linewidth=1.8, zorder=5)
        patch = actor_patch(
            actor.type,
            *_actor_origin(actor, run.actors[i]),
            fill=True,
            facecolor=color,
            edgecolor=theme.surface_ax,
            linewidth=1,
            zorder=10,
        )
        ax.add_patch(patch)
        actor_trails.append(line)
        actor_patches.append(patch)

    status = str(run.result.get("status") or "unknown").upper()
    origin_name = "goal dispatch" if run.anchored else "first sample"
    speed_note = f", playback ×{playback}" if playback > 1 else ""
    event_reveals = _draw_events(canvas, run)
    _finish(canvas, run, f"SimSentry: {run.seed.id}  [{status}]")
    clock = ax.title
    # The verdicts, the captions and the event marks are facts the run has not
    # reached yet, so playback keeps each hidden until its own moment.
    canvas.verdicts.set_visible(False)
    for artist in canvas.captions.values():
        artist.set_visible(False)
    event_artists = [artist for _, artists in event_reveals for artist in artists]
    for artist in event_artists:
        artist.set_visible(False)
    revealed = [canvas.verdicts, *canvas.captions.values(), *event_artists]

    def animate(frame: int):
        # Frames past the run's end hold the final state long enough to read.
        t_s = min(t_start + frame * step_s, t_end)
        ended = frame >= frames - 1
        canvas.verdicts.set_visible(ended)
        for key, artist in canvas.captions.items():
            fired = canvas.fired_at.get(key)
            artist.set_visible(ended if fired is None else t_s >= fired)
        for fired, artists in event_reveals:
            for artist in artists:
                artist.set_visible(ended if fired is None else t_s >= fired)
        trail.set_data(*_trail_until(run.robot, t_s))
        over_limit.set_segments(_over_limit_segments(run, t_s))
        x, y, yaw = _position_at(run.robot, t_s)
        _move_robot_patch(robot_patch, run.outline, x, y, yaw)
        heading.set_data([x, x + reach * math.cos(yaw)], [y, y + reach * math.sin(yaw)])
        for i, track in enumerate(run.actors):
            if track is None:
                continue
            actor_trails[i].set_data(*_trail_until(track, t_s))
            actor_x, actor_y, actor_yaw = _actor_pose_at(track, t_s)
            _move_actor_patch(
                actor_patches[i], run.seed.actors_dynamic[i].type, actor_x, actor_y, actor_yaw
            )
        clock.set_text(
            f"SimSentry: {run.seed.id}  [{status}]  t={t_s:.1f}s from {origin_name}{speed_note}"
        )
        return [
            trail,
            over_limit,
            robot_patch,
            heading,
            clock,
            *actor_trails,
            *actor_patches,
            *revealed,
        ]

    anim = animation.FuncAnimation(
        canvas.fig, animate, frames=frames + hold_frames, interval=1000 // _VIDEO_FPS
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(
        str(output_path),
        writer=animation.FFMpegWriter(fps=_VIDEO_FPS, bitrate=_VIDEO_BITRATE),
        savefig_kwargs={"facecolor": canvas.fig.get_facecolor()},
    )
    return output_path


def render_run(
    replay_dir: Path, output_path: Path, theme_name: str = "dark", playback: int = 1
) -> Path:
    """Render a replay bundle to a PNG, or to an MP4 when the path names one.

    Args:
        replay_dir: Replay bundle directory.
        output_path: Destination, ``.mp4`` for the animation and a still otherwise.
        theme_name: Color theme, one of :data:`THEMES`.
        playback: Sim seconds per second of animation, 1 for real time.

    Returns:
        The path written.

    Raises:
        SystemExit: When the bundle is incomplete or recorded no robot positions.
    """
    require_matplotlib()
    theme = THEMES[theme_name]
    seed, result = _load_bundle(replay_dir)

    robot = _robot_track(result.get("metrics") or {})
    if robot is None:
        raise SystemExit(
            f"{replay_dir} records no timestamped robot positions; there is nothing to plot"
        )
    origin_s, anchored = _dispatch_origin(result, robot)
    robot = _rebased(robot, origin_s)
    actors, triggers = _actor_tracks(replay_dir, len(seed.actors_dynamic))
    actors = [None if track is None else _rebased(track, origin_s) for track in actors]
    outline = _robot_outline(result)
    geometry = build_layout_geometry(seed)

    forbidden = _forbidden_entries(seed, robot, theme)
    events = [
        *_speed_events(seed, result, origin_s, robot, theme),
        *forbidden,
        *_collision_events(replay_dir, origin_s, robot, theme),
    ]
    clearance = _clearance_event(result, origin_s, robot, theme)
    if clearance is not None:
        events.append(clearance)
    notes: list[str] = []

    output_path = Path(output_path)
    video = output_path.suffix.lower() == ".mp4"
    # A still has no timeline: only the animation can misplace an encounter.
    if video:
        notes += _timeline_notes(anchored)
    canvas = _draw_base_plate(seed, geometry, triggers, theme)
    run = _Run(
        seed=seed,
        result=result,
        robot=robot,
        actors=actors,
        anchored=anchored,
        notes=notes,
        events=events,
        over_limit=_over_limit_mask(seed, result, origin_s, robot),
        outline=outline,
    )
    if video:
        return _render_video(canvas, run, output_path, playback)
    return _render_still(canvas, run, output_path)


def _playback_factor(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("playback must be a whole number of 1 or more")
    return value


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot a SimSentry replay bundle as a floor plan of the measured drive.",
    )
    parser.add_argument("--replay", type=Path, required=True, help="Replay bundle directory.")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output path. A .mp4 suffix renders the animation, anything else a still.",
    )
    parser.add_argument(
        "--theme",
        choices=sorted(THEMES),
        default="dark",
        help="Color theme for the rendered plot (default: dark).",
    )
    parser.add_argument(
        "--playback",
        type=_playback_factor,
        default=1,
        metavar="N",
        help="Sim seconds per second of .mp4, a whole number (default: 1, real time).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if not args.replay.is_dir():
        print(f"error: replay bundle not found: {args.replay}", file=sys.stderr)
        return 2
    written = render_run(args.replay, args.output, args.theme, args.playback)
    print(f"Wrote {written}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
