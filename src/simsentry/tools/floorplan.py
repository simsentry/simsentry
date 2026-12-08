# SPDX-License-Identifier: MIT
"""Shared floor-plan drawing vocabulary for the seed preview and the run plot.

Owns the color themes, the to-scale marker sizes, the base plate every
floor plan draws (walls, racking, zones, start and goal) and the label
placement solver, so a seed preview and the plot of that seed's run read
as the same drawing.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from simsentry.pip_line import pip_install_line
from simsentry.scenarios.loader import (
    ActorTrigger,
    ForbiddenZone,
    Pose,
    ScenarioSeed,
    SpeedZone,
)
from simsentry.worlds.layout_helpers import Obstacle

# Importing matplotlib reads and writes its font cache, so a process that never draws must not
# import it. require_matplotlib() imports it into these names.
matplotlib: Any = None
mlines: Any = None
mpatches: Any = None
plt: Any = None
MultipleLocator: Any = None
Bbox: Any = None

# Physical sizes (meters).

HUMAN_RADIUS: float = 0.30
FORKLIFT_SIZE: tuple[float, float] = (2.5, 1.2)
GOAL_TOLERANCE: float = 0.25

_FIGURE_SIZE: tuple[float, float] = (14.0, 9.0)
# Figure fractions. The right margin is the column the legend and spec block sit in.
_MARGIN_LEFT: float = 0.055
_MARGIN_RIGHT: float = 0.78
_MARGIN_TOP: float = 0.94
_MARGIN_BOTTOM: float = 0.075
_ENVELOPE_MARGIN_M: float = 1.5
_RULER_LABEL_EVERY_M: int = 5
_AISLE_DIM_INSET_M: float = 0.9
_AISLE_DIM_TEXT_SPAN_M: float = 2.6
_SPEC_KEY_CHARS: int = 10
_SPEC_VALUE_CHARS: int = 26
_LABEL_PAD_PX: float = 3.0
# Axes fractions of clear air between two stacked margin blocks.
_MARGIN_BLOCK_GAP: float = 0.035
# Ranking weights for the fallback when no offset is clear: covering a mark costs
# its overlap area, crossing one with a leader line costs more, and leaving the
# frame costs most.
_LEADER_CROSSING_COST: float = 1.0e5
_OFF_FRAME_COST: float = 1.0e7
# Past this displacement the label no longer reads as belonging to its anchor,
# so it gets a leader line back to it.
_LABEL_LEADER_PX: float = 20.0


@dataclass(frozen=True)
class Theme:
    """Color tokens for one rendering theme."""

    surface_fig: str
    surface_ax: str
    surface_panel: str
    hairline: str
    ink: str
    ink_body: str
    ink_muted: str
    wall_edge: str
    shelf_fill: str
    shelf_edge: str
    divider_fill: str
    staging_fill: str
    staging_edge: str
    obstruction_fill: str
    obstruction_edge: str
    zone_forbidden: str
    zone_forbidden_fill: str
    zone_speed: str
    zone_speed_fill: str
    pose_start: str
    pose_goal: str
    trail: str
    actors: tuple[str, ...]

    @property
    def label_halo(self) -> dict:
        return {"facecolor": self.surface_ax, "alpha": 0.80, "edgecolor": "none", "pad": 1.6}


_DARK = Theme(
    surface_fig="#0C0E10",
    surface_ax="#0F1113",
    surface_panel="#15181B",
    hairline="#2A2E33",
    ink="#F2F4F6",
    ink_body="#B9BFC7",
    ink_muted="#8C949E",
    wall_edge="#FFFFFF59",
    shelf_fill="#FFFFFF1A",
    shelf_edge="#FFFFFF4D",
    divider_fill="#FFFFFF12",
    staging_fill="#FFFFFF14",
    staging_edge="#FFFFFF40",
    obstruction_fill="#FFFFFF8C",
    obstruction_edge="#F2F4F6",
    zone_forbidden="#F87168",
    zone_forbidden_fill="#F8716817",
    zone_speed="#F0B429",
    zone_speed_fill="#F0B42933",
    pose_start="#4AC26B",
    pose_goal="#4C8DFF",
    trail="#E6EAF0",
    actors=("#5AD1E0", "#D6539B"),
)

# Reusing the dark cyan and amber here would fall to 1.7:1 on a light surface, so
# the light theme sets its own value for every mark.
_LIGHT = Theme(
    surface_fig="#FFFFFF",
    surface_ax="#FAFAFA",
    surface_panel="#F2F4F6",
    hairline="#D8DDE3",
    ink="#0F1113",
    ink_body="#3C4348",
    ink_muted="#6B737B",
    wall_edge="#00000073",
    shelf_fill="#0000001A",
    shelf_edge="#00000059",
    divider_fill="#00000012",
    staging_fill="#00000014",
    staging_edge="#00000047",
    obstruction_fill="#00000073",
    obstruction_edge="#0F1113",
    zone_forbidden="#B71C1C",
    zone_forbidden_fill="#B71C1C1F",
    zone_speed="#B07A05",
    zone_speed_fill="#B07A0533",
    pose_start="#1E9E4A",
    pose_goal="#2A6FE6",
    trail="#22282E",
    actors=("#0E8FA6", "#B32F78"),
)

THEMES: dict[str, Theme] = {"dark": _DARK, "light": _LIGHT}

# Candidate label offsets in points, tried in this order for every label: nearest
# ring first, straight placements before diagonals, so an uncontested label keeps
# the obvious position.
LABEL_OFFSETS: tuple[tuple[float, float], ...] = (
    (0.0, 9.0),
    (0.0, -9.0),
    (15.0, 0.0),
    (-15.0, 0.0),
    (14.0, 11.0),
    (-14.0, 11.0),
    (14.0, -11.0),
    (-14.0, -11.0),
    (0.0, 24.0),
    (0.0, -24.0),
    (32.0, 0.0),
    (-32.0, 0.0),
    (28.0, 22.0),
    (-28.0, 22.0),
    (28.0, -22.0),
    (-28.0, -22.0),
    (0.0, 42.0),
    (0.0, -42.0),
    (52.0, 0.0),
    (-52.0, 0.0),
)


@dataclass(frozen=True)
class LayoutGeometry:
    """Rendered layout envelope + obstacle list."""

    width_x: float
    depth_y: float
    obstacles: list[Obstacle]
    staging_aabb: tuple[float, float, float, float] | None = None


@dataclass(frozen=True)
class LabelRequest:
    """A label to place near an anchor once the geometry is drawn."""

    x: float
    y: float
    text: str
    color: str
    fontsize: float
    weight: str = "normal"
    style: str = "normal"
    owner: tuple[float, float, float, float] | None = None
    key: str | None = None


def require_matplotlib() -> None:
    """Import matplotlib for the drawing functions, or exit with an install hint when it is absent.

    Raises:
        SystemExit: matplotlib (the optional ``viz`` extra) is not installed.
    """
    global matplotlib, mlines, mpatches, plt, MultipleLocator, Bbox
    if plt is not None:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.lines as mlines
        import matplotlib.patches as mpatches
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MultipleLocator
        from matplotlib.transforms import Bbox
    except ImportError:
        raise SystemExit(
            "Floor-plan rendering needs matplotlib (the optional 'viz' extra). "
            f"Install it with: {pip_install_line('simsentry[viz]')}"
        ) from None


def rotated_rect_corners(
    cx: float,
    cy: float,
    sx: float,
    sy: float,
    yaw: float,
) -> list[tuple[float, float]]:
    hx, hy = sx / 2.0, sy / 2.0
    local = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    c, s = math.cos(yaw), math.sin(yaw)
    return [(cx + c * lx - s * ly, cy + s * lx + c * ly) for lx, ly in local]


def segment_intersects_bounds(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> bool:
    """Return whether the segment touches the axis-aligned box."""
    dx, dy = x1 - x0, y1 - y0
    p = (-dx, dx, -dy, dy)
    q = (x0 - x_min, x_max - x0, y0 - y_min, y_max - y0)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u1:
                    u1 = t
            else:
                if t < u2:
                    u2 = t
    return u1 <= u2


def point_to_segment_distance(
    px: float, py: float, x0: float, y0: float, x1: float, y1: float
) -> float:
    """Return the distance from a point to a line segment."""
    dx, dy = x1 - x0, y1 - y0
    length2 = dx * dx + dy * dy
    if length2 == 0.0:
        return math.hypot(px - x0, py - y0)
    t = min(max(((px - x0) * dx + (py - y0) * dy) / length2, 0.0), 1.0)
    return math.hypot(px - (x0 + dx * t), py - (y0 + dy * t))


def segment_to_box_distance(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> float:
    """Return the gap between a segment and an axis-aligned box, 0.0 where they touch."""
    if segment_intersects_bounds(x0, y0, x1, y1, x_min, x_max, y_min, y_max):
        return 0.0
    corners = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
    nearest = min(point_to_segment_distance(cx, cy, x0, y0, x1, y1) for cx, cy in corners)
    for px, py in ((x0, y0), (x1, y1)):
        dx = max(x_min - px, 0.0, px - x_max)
        dy = max(y_min - py, 0.0, py - y_max)
        nearest = min(nearest, math.hypot(dx, dy))
    return nearest


def actor_color(theme: Theme, index: int) -> str:
    return theme.actors[index % len(theme.actors)]


def actor_footprint_radius(actor_type: str) -> float:
    """Return the half-extent used to size an actor's marker and its keepout."""
    if actor_type == "forklift":
        return max(FORKLIFT_SIZE) / 2.0
    return HUMAN_RADIUS if actor_type == "human" else 0.2


def actor_footprint_size(actor_type: str) -> tuple[float, float]:
    """Return an actor body's plan-view length and width in meters."""
    if actor_type == "forklift":
        return FORKLIFT_SIZE
    radius = actor_footprint_radius(actor_type)
    return (2.0 * radius, 2.0 * radius)


def actor_patch(actor_type: str, x: float, y: float, yaw: float, **kwargs):
    """Return a to-scale patch for an actor: a box for forklifts, a circle otherwise."""
    if actor_type == "forklift":
        corners = rotated_rect_corners(x, y, FORKLIFT_SIZE[0], FORKLIFT_SIZE[1], yaw)
        return mpatches.Polygon(corners, closed=True, **kwargs)
    return mpatches.Circle((x, y), actor_footprint_radius(actor_type), **kwargs)


def _keepout_box(ax, x_min: float, y_min: float, x_max: float, y_max: float):
    """Convert a data-space AABB to the display-space box labels must avoid."""
    (x0, y0), (x1, y1) = ax.transData.transform([(x_min, y_min), (x_max, y_max)])
    return Bbox([[min(x0, x1), min(y0, y1)], [max(x0, x1), max(y0, y1)]])


def overlap_area(box, other) -> float:
    """Return the area the two display-space boxes share, zero when disjoint."""
    dx = min(box.x1, other.x1) - max(box.x0, other.x0)
    dy = min(box.y1, other.y1) - max(box.y0, other.y0)
    return dx * dy if dx > 0.0 and dy > 0.0 else 0.0


def _anchor_alignment(dx: float, dy: float) -> tuple[str, str]:
    ha = "left" if dx > 0 else "right" if dx < 0 else "center"
    va = "bottom" if dy > 0 else "top" if dy < 0 else "center"
    return ha, va


def _annotate(ax, req: LabelRequest, offset: tuple[float, float], leader: bool, theme: Theme):
    ha, va = _anchor_alignment(*offset)
    arrowprops = None
    if leader:
        arrowprops = dict(arrowstyle="-", color=req.color, linewidth=0.7, alpha=0.7, shrinkB=0.0)
    return ax.annotate(
        req.text,
        xy=(req.x, req.y),
        xytext=offset,
        textcoords="offset points",
        color=req.color,
        fontsize=req.fontsize,
        fontweight=req.weight,
        fontstyle=req.style,
        ha=ha,
        va=va,
        zorder=12,
        bbox=theme.label_halo,
        arrowprops=arrowprops,
    )


def place_labels(
    ax,
    requests: Sequence[LabelRequest],
    keepouts: Sequence[tuple],
    theme: Theme,
    banner=None,
) -> dict[str, object]:
    """Place each label at the first candidate offset clear of everything already placed.

    Args:
        ax: Axes holding the drawn geometry.
        requests: Labels to place, in priority order.
        keepouts: Data-space AABBs of marks a label must not cover.
        theme: Color tokens the placed labels are drawn with.
        banner: Text block a label must not cover, when the plot has one.

    Returns:
        The placed artist for every request that carried a key.
    """
    placed: dict[str, object] = {}
    if not requests:
        return placed
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # A label may touch the mark it belongs to; everything else is off limits.
    occupied = [(box, _keepout_box(ax, *box)) for box in keepouts]
    if banner is not None:
        occupied.append((None, banner.get_window_extent(renderer)))
    frame = ax.get_window_extent(renderer)

    for req in requests:
        probe = _annotate(ax, req, (0.0, 0.0), leader=False, theme=theme)
        anchor_x, anchor_y = ax.transData.transform((req.x, req.y))
        chosen, chosen_box, chosen_cost = None, None, None
        for offset in LABEL_OFFSETS:
            probe.set_position(offset)
            ha, va = _anchor_alignment(*offset)
            probe.set_ha(ha)
            probe.set_va(va)
            box = probe.get_window_extent(renderer).padded(_LABEL_PAD_PX)
            blocked = [other for src, other in occupied if req.owner is None or src != req.owner]
            cost = sum(overlap_area(box, other) for other in blocked)
            if math.hypot(*offset) > _LABEL_LEADER_PX:
                cost += sum(
                    _LEADER_CROSSING_COST
                    for other in blocked
                    if segment_intersects_bounds(
                        anchor_x,
                        anchor_y,
                        (box.x0 + box.x1) / 2.0,
                        (box.y0 + box.y1) / 2.0,
                        other.x0,
                        other.x1,
                        other.y0,
                        other.y1,
                    )
                )
            if not (frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)):
                cost += _OFF_FRAME_COST
            if cost == 0.0:
                chosen, chosen_box = offset, box
                break
            if chosen_cost is None or cost < chosen_cost:
                chosen, chosen_box, chosen_cost = offset, box, cost
        probe.remove()
        artist = _annotate(
            ax, req, chosen, leader=math.hypot(*chosen) > _LABEL_LEADER_PX, theme=theme
        )
        if req.key is not None:
            placed[req.key] = artist
        occupied.append((None, chosen_box))
    return placed


def new_floorplan_figure(theme: Theme):
    """Return a figure and axes dressed as a floor plan in *theme*."""
    fig, ax = plt.subplots(1, 1, figsize=_FIGURE_SIZE)
    fig.patch.set_facecolor(theme.surface_fig)
    ax.set_facecolor(theme.surface_ax)
    ax.set_aspect("equal")
    ax.set_xlabel("X (m)", color=theme.ink_body, fontsize=11)
    ax.set_ylabel("Y (m)", color=theme.ink_body, fontsize=11)
    # A tick every meter, labeled every five, so a clearance can be read off the
    # plot without counting against a coarse grid.
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(_RULER_LABEL_EVERY_M))
        axis.set_minor_locator(MultipleLocator(1.0))
    ax.tick_params(which="major", colors=theme.ink_muted, length=5.5, labelsize=9)
    ax.tick_params(which="minor", colors=theme.ink_muted, length=2.5)
    for spine in ax.spines.values():
        spine.set_color(theme.hairline)
    return fig, ax


def draw_envelope(ax, geometry: LayoutGeometry, theme: Theme) -> None:
    """Draw the perimeter walls and staging plane, and frame the axes on them."""
    hx = geometry.width_x / 2.0
    hy = geometry.depth_y / 2.0
    ax.add_patch(
        mpatches.Rectangle(
            (-hx, -hy),
            geometry.width_x,
            geometry.depth_y,
            fill=False,
            edgecolor=theme.wall_edge,
            linewidth=1.6,
            zorder=2,
        )
    )
    ax.set_xlim(-hx - _ENVELOPE_MARGIN_M, hx + _ENVELOPE_MARGIN_M)
    ax.set_ylim(-hy - _ENVELOPE_MARGIN_M, hy + _ENVELOPE_MARGIN_M)

    if geometry.staging_aabb is None:
        return
    sx_min, sy_min, sx_max, sy_max = geometry.staging_aabb
    ax.add_patch(
        mpatches.Rectangle(
            (sx_min, sy_min),
            sx_max - sx_min,
            sy_max - sy_min,
            fill=True,
            facecolor=theme.staging_fill,
            edgecolor=theme.staging_edge,
            linewidth=1.2,
            linestyle=":",
            zorder=2,
        )
    )


def draw_obstacle(ax, obs: Obstacle, keepouts: list, theme: Theme) -> None:
    if obs.kind == "obstacle":
        # Cross-hatch is the only texture on the plot, so it carries "not on the
        # map" without spending a categorical hue the actors and zones need.
        rect = mpatches.Rectangle(
            (obs.x_min, obs.y_min),
            obs.x_max - obs.x_min,
            obs.y_max - obs.y_min,
            fill=True,
            facecolor=theme.obstruction_fill,
            edgecolor=theme.obstruction_edge,
            hatch="xxx",
            linewidth=1.4,
            zorder=6,
        )
        ax.add_patch(rect)
        keepouts.append((obs.x_min, obs.y_min, obs.x_max, obs.y_max))
        return
    color = theme.divider_fill if obs.kind == "divider" else theme.shelf_fill
    rect = mpatches.Rectangle(
        (obs.x_min, obs.y_min),
        obs.x_max - obs.x_min,
        obs.y_max - obs.y_min,
        fill=True,
        facecolor=color,
        edgecolor=theme.shelf_edge,
        linewidth=0.5,
        zorder=3,
    )
    ax.add_patch(rect)


def draw_obstacles(ax, geometry: LayoutGeometry, keepouts: list, theme: Theme) -> bool:
    """Draw every obstacle and report whether any of them is unmapped."""
    has_obstruction = False
    for obs in geometry.obstacles:
        draw_obstacle(ax, obs, keepouts, theme)
        has_obstruction = has_obstruction or obs.kind == "obstacle"
    return has_obstruction


def zone_caption(labels: list, zone_box: tuple, text: str, color: str) -> None:
    """Queue a zone caption anchored at the middle of its top edge, outside the zone."""
    x_min, _, x_max, y_max = zone_box
    labels.append(
        LabelRequest(
            x=(x_min + x_max) / 2.0,
            y=y_max,
            text=text,
            color=color,
            fontsize=8,
            style="italic",
        )
    )


def draw_forbidden_zone(ax, fz: ForbiddenZone, labels: list, keepouts: list, theme: Theme) -> None:
    rect = mpatches.Rectangle(
        (fz.x_min, fz.y_min),
        fz.x_max - fz.x_min,
        fz.y_max - fz.y_min,
        fill=True,
        facecolor=theme.zone_forbidden_fill,
        edgecolor=theme.zone_forbidden,
        hatch="///",
        linewidth=1.4,
        linestyle="--",
        zorder=4,
    )
    ax.add_patch(rect)
    zone_box = (fz.x_min, fz.y_min, fz.x_max, fz.y_max)
    keepouts.append(zone_box)
    if fz.label:
        zone_caption(labels, zone_box, fz.label.replace("_", " ").title(), theme.zone_forbidden)


def draw_speed_zone(ax, zone: SpeedZone, labels: list, keepouts: list, theme: Theme) -> None:
    approach = zone.approach_m
    ax.add_patch(
        mpatches.Rectangle(
            (zone.x_min - approach, zone.y_min - approach),
            zone.x_max - zone.x_min + 2 * approach,
            zone.y_max - zone.y_min + 2 * approach,
            fill=False,
            edgecolor=theme.zone_speed,
            alpha=0.55,
            linewidth=0.9,
            linestyle=":",
            zorder=3,
        )
    )
    ax.add_patch(
        mpatches.Rectangle(
            (zone.x_min, zone.y_min),
            zone.x_max - zone.x_min,
            zone.y_max - zone.y_min,
            fill=True,
            facecolor=theme.zone_speed_fill,
            edgecolor=theme.zone_speed,
            linewidth=1.5,
            linestyle="--",
            zorder=4,
        )
    )
    zone_box = (zone.x_min, zone.y_min, zone.x_max, zone.y_max)
    keepouts.append(zone_box)
    name = (zone.label or zone.zone_class).replace("_", " ").title()
    zone_caption(labels, zone_box, f"{name}\n{zone.max_speed_mps:.2f} m/s", theme.zone_speed)


def draw_zones(ax, seed: ScenarioSeed, labels: list, keepouts: list, theme: Theme) -> None:
    for fz in seed.layout.forbidden_zones or []:
        draw_forbidden_zone(ax, fz, labels, keepouts, theme)
    for zone in seed.layout.speed_zones or []:
        draw_speed_zone(ax, zone, labels, keepouts, theme)


def goal_reach(robot_radius: float) -> float:
    """Return the half-length of the goal crosshair arms."""
    return max(GOAL_TOLERANCE, robot_radius) * 2.6


def draw_start_goal(
    ax,
    start: Pose,
    goal: Pose,
    robot_radius: float,
    keepouts: list,
    theme: Theme,
) -> None:
    """Draw the seed's start circle and goal crosshair, reserving both from labels."""
    ax.add_patch(
        mpatches.Circle(
            (start.x, start.y),
            robot_radius,
            fill=True,
            facecolor=theme.pose_start,
            edgecolor=theme.surface_ax,
            linewidth=1.0,
            zorder=11,
        )
    )
    goal_r = max(GOAL_TOLERANCE, robot_radius)
    ax.add_patch(
        mpatches.Circle(
            (goal.x, goal.y),
            goal_r,
            fill=False,
            edgecolor=theme.pose_goal,
            linewidth=1.6,
            zorder=11,
        )
    )
    reach = goal_reach(robot_radius)
    ax.plot(
        [goal.x - reach, goal.x + reach],
        [goal.y, goal.y],
        color=theme.pose_goal,
        linewidth=1.0,
        zorder=11,
    )
    ax.plot(
        [goal.x, goal.x],
        [goal.y - reach, goal.y + reach],
        color=theme.pose_goal,
        linewidth=1.0,
        zorder=11,
    )
    for pose, radius in ((start, robot_radius), (goal, reach)):
        keepouts.append((pose.x - radius, pose.y - radius, pose.x + radius, pose.y + radius))


def draw_actor_trigger(ax, trigger: ActorTrigger, index: int, keepouts: list, theme: Theme) -> None:
    """Draw the trigger area that releases actor *index* when the robot reaches it."""
    color = actor_color(theme, index)
    ax.add_patch(
        mpatches.Circle(
            (trigger.x, trigger.y),
            trigger.radius_m,
            fill=False,
            edgecolor=color,
            linewidth=1.2,
            linestyle="--",
            zorder=6,
        )
    )
    ax.text(
        trigger.x,
        trigger.y,
        f"T{index + 1}",
        color=color,
        fontsize=7,
        ha="center",
        va="center",
        zorder=6,
    )
    keepouts.append(
        (
            trigger.x - trigger.radius_m,
            trigger.y - trigger.radius_m,
            trigger.x + trigger.radius_m,
            trigger.y + trigger.radius_m,
        )
    )


def aisle_rows(geometry: LayoutGeometry) -> list[tuple[float, float]]:
    """Return the distinct racking row spans along y, ordered south to north."""
    kinds = {"shelf", "island"}
    rows = {(round(o.y_min, 3), round(o.y_max, 3)) for o in geometry.obstacles if o.kind in kinds}
    return sorted(rows)


def draw_aisle_dimension(
    ax,
    geometry: LayoutGeometry,
    aisle_width_m: float,
    theme: Theme,
    keepouts: list | None = None,
) -> None:
    """Dimension the aisle gap closest to mid-plot, the archetype's headline spec."""
    rows = aisle_rows(geometry)
    gaps = [
        (abs((rows[i][1] + rows[i + 1][0]) / 2.0), rows[i][1], rows[i + 1][0])
        for i in range(len(rows) - 1)
        if abs((rows[i + 1][0] - rows[i][1]) - aisle_width_m) < 0.05
    ]
    if not gaps:
        return
    _, y0, y1 = min(gaps)
    x = -geometry.width_x / 2.0 + _AISLE_DIM_INSET_M
    ax.annotate(
        "",
        xy=(x, y0),
        xytext=(x, y1),
        arrowprops=dict(
            arrowstyle="<->", color=theme.ink_muted, linewidth=0.9, shrinkA=0, shrinkB=0
        ),
        zorder=8,
    )
    ax.text(
        x + 0.25,
        (y0 + y1) / 2.0,
        f"{aisle_width_m:.2f} m",
        color=theme.ink_muted,
        fontsize=7.5,
        ha="left",
        va="center",
        zorder=8,
        bbox=theme.label_halo,
    )
    if keepouts is not None:
        keepouts.append((x - 0.4, y0, x + _AISLE_DIM_TEXT_SPAN_M, y1))


def key_value_lines(rows: list[tuple[str, str]]) -> list[str]:
    """Lay rows out as a monospace key column with the value wrapped beside it."""
    lines: list[str] = []
    for key, value in rows:
        wrapped = textwrap.wrap(value, width=_SPEC_VALUE_CHARS) or [""]
        lines.append(f"{key:<{_SPEC_KEY_CHARS}}{wrapped[0]}")
        lines.extend(" " * _SPEC_KEY_CHARS + cont for cont in wrapped[1:])
    return lines


def draw_key_value_block(
    ax,
    rows: list[tuple[str, str]],
    theme: Theme,
    y: float = 0.0,
    va: str = "bottom",
    color: str | None = None,
):
    """Render a monospace key/value block in the reserved margin column.

    Args:
        ax: Axes the block is anchored to.
        rows: ``(key, value)`` pairs, one per logical row.
        theme: Color tokens the block is drawn with.
        y: Axes-fraction height the block is anchored at.
        va: Vertical alignment of the block against *y*.
        color: Ink override, defaulting to the theme's body ink.

    Returns:
        The text artist, so a caller can measure or hide it.
    """
    return ax.text(
        1.02,
        y,
        "\n".join(key_value_lines(rows)),
        transform=ax.transAxes,
        color=color or theme.ink_body,
        fontsize=7.5,
        family="monospace",
        ha="left",
        va=va,
        zorder=20,
        linespacing=1.6,
    )


def draw_spec_block(ax, rows: list[tuple[str, str]], theme: Theme) -> None:
    """Render the spec block at the foot of the reserved margin column."""
    draw_key_value_block(ax, rows, theme, y=0.0, va="bottom")


def axes_fraction_below(ax, artist, gap: float = _MARGIN_BLOCK_GAP) -> float:
    """Return the axes-fraction height just under *artist*, for stacking margin blocks."""
    fig = ax.figure
    fig.canvas.draw()
    box = artist.get_window_extent(fig.canvas.get_renderer())
    return ax.transAxes.inverted().transform((box.x0, box.y0))[1] - gap


def draw_notes_banner(ax, lines: Sequence[str], theme: Theme):
    """Render the bottom-left note block, or return None when there is nothing to say."""
    if not lines:
        return None
    return ax.text(
        0.01,
        0.01,
        "\n".join(lines),
        transform=ax.transAxes,
        color=theme.ink,
        fontsize=8,
        ha="left",
        va="bottom",
        bbox=dict(facecolor=theme.surface_panel, edgecolor=theme.hairline, alpha=0.95),
        zorder=20,
    )


def draw_legend(ax, handles: list, theme: Theme):
    """Place the legend at the head of the reserved margin column and return it."""
    return ax.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0,
        facecolor=theme.surface_panel,
        edgecolor=theme.hairline,
        labelcolor=theme.ink_body,
        fontsize=9,
    )


def base_legend_handles(
    seed: ScenarioSeed,
    geometry: LayoutGeometry,
    has_obstruction: bool,
    theme: Theme,
) -> list:
    """Build the legend entries for the base plate, in draw order."""
    handles = [
        mpatches.Patch(facecolor=theme.shelf_fill, edgecolor=theme.shelf_edge, label="Racking"),
    ]
    if geometry.staging_aabb is not None:
        handles.append(
            mpatches.Patch(
                facecolor=theme.staging_fill,
                edgecolor=theme.staging_edge,
                linestyle=":",
                label="Staging area",
            )
        )
    if has_obstruction:
        handles.append(
            mpatches.Patch(
                facecolor=theme.obstruction_fill,
                edgecolor=theme.obstruction_edge,
                hatch="xxx",
                label="Unmapped obstruction",
            )
        )
    if seed.layout.forbidden_zones:
        handles.append(
            mpatches.Patch(
                facecolor=theme.zone_forbidden_fill,
                edgecolor=theme.zone_forbidden,
                hatch="///",
                linestyle="--",
                label="Forbidden zone",
            )
        )
    if seed.layout.speed_zones:
        handles.append(
            mpatches.Patch(
                facecolor=theme.zone_speed,
                alpha=0.40,
                edgecolor=theme.zone_speed,
                linestyle="--",
                label="Speed zone",
            )
        )
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=theme.zone_speed,
                alpha=0.55,
                linestyle=":",
                linewidth=0.9,
                label="Speed zone approach",
            )
        )
    handles.append(
        mlines.Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=theme.pose_start,
            markeredgecolor=theme.surface_ax,
            markersize=9,
            label="Robot start",
        )
    )
    handles.append(
        mlines.Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor=theme.pose_goal,
            markeredgewidth=1.6,
            markersize=9,
            label=f"Robot goal (±{GOAL_TOLERANCE}m)",
        )
    )
    return handles


def finalize_layout(fig) -> None:
    """Reserve the right-hand margin column for the legend and spec block."""
    # Fixed margins, not tight_layout: an equal-aspect axes settles its box after
    # tight_layout has measured it, which pushes the y axis decorations off the
    # canvas, and the measurement makes the output depend on font metrics.
    fig.subplots_adjust(
        left=_MARGIN_LEFT,
        right=_MARGIN_RIGHT,
        top=_MARGIN_TOP,
        bottom=_MARGIN_BOTTOM,
    )


def save_floorplan(fig, output_path: Path) -> Path:
    """Write the figure to *output_path* with reproducible PNG metadata."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        str(output_path),
        dpi=150,
        facecolor=fig.get_facecolor(),
        metadata={"Software": "simsentry", "Creation Time": None},
    )
    plt.close(fig)
    return output_path
