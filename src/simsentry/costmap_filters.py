# SPDX-License-Identifier: MIT
"""Costmap-filter policy: which filters a seed runs, and how they are served.

One place decides whether a seed's forbidden and speed zones reach the nav
stack, renders their masks, writes the params that point Nav2 at them, and
launches their servers, on the ROS domain of the environment it is given.
The keepout mask marks each zone core the gate measures,
and the costmap's own inflation settings inflate it the way they inflate a
wall. The speed mask is marked wider than the zone core, so the stack slows
before the line the gate judges.

A seed keeps no filter when the config opts out (``navigation.keepout_filter``
/ ``navigation.speed_filter``) or when a costmap in the user's own Nav2 params
already loads that filter, under any entry name, in which case their setup is
left untouched. Both cases are recorded on the plan, so the report can say
which of a seed's zones the nav stack was never told about.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from simsentry.adapters.nav2 import (
    CostmapFilterKind,
    configured_costmap_filter,
    inject_keepout_filter_params,
    inject_speed_filter_params,
    kill_costmap_filter_servers,
    launch_costmap_filter_servers,
)
from simsentry.eval.gates import effective_zone_limits
from simsentry.worlds.map_generator import generate_keepout_mask, generate_speed_mask

if TYPE_CHECKING:
    from simsentry.config import ProjectConfig
    from simsentry.eval.gates import SitePolicy
    from simsentry.scenarios.loader import ScenarioSeed
    from simsentry.worlds.generator import WorldGenParams

logger = logging.getLogger(__name__)

# Wall-clock budget for one filter's two servers to reach 'active'.
FILTER_ACTIVATION_TIMEOUT_S: int = 60


@dataclass(frozen=True)
class _ZoneKindText:
    """How one filter's zones are named in a report, a gate and a config file."""

    zones: str
    gate_name: str
    opt_out_key: str


# Keepout before speed, the order the filters are injected and launched in.
_ZONE_ORDER: tuple[CostmapFilterKind, ...] = (CostmapFilterKind.KEEPOUT, CostmapFilterKind.SPEED)

_ZONE_KIND_TEXT: dict[CostmapFilterKind, _ZoneKindText] = {
    CostmapFilterKind.KEEPOUT: _ZoneKindText(
        zones="forbidden zones",
        gate_name="forbidden_zone_entry",
        opt_out_key="navigation.keepout_filter",
    ),
    CostmapFilterKind.SPEED: _ZoneKindText(
        zones="speed zones",
        gate_name="speed_zone_violation",
        opt_out_key="navigation.speed_filter",
    ),
}


# A filter reports the same name whether its params or its servers failed.
_FAILURE_TEMPLATE: str = (
    "{kind}_filter_activation_failed: {exc}. The seed's {zones} never reached Nav2, "
    "so the run was not started."
)


def _failure_message(kind: CostmapFilterKind, exc: Exception) -> str:
    """Return the scenario error text for a filter that did not come up.

    Args:
        kind: The filter that did not come up.
        exc: Why it did not. Its first line leads the text, and the rest of it
            follows the zones sentence.

    Returns:
        The text.
    """
    first, newline, rest = str(exc).partition("\n")
    message = _FAILURE_TEMPLATE.format(
        kind=kind.value, exc=first.rstrip("."), zones=_ZONE_KIND_TEXT[kind].zones
    )
    return f"{message}{newline}{rest}"


class ZoneFilterRecord(BaseModel):
    """Whether one kind of zone reached the nav stack, and why it did not.

    Attributes:
        kind: The costmap filter that publishes this kind of zone.
        published: Whether this run served the mask, so the planner was
            told where the zones are.
        reason: Why the zones stayed out of the nav stack, or ``None``
            when they reached it.
    """

    model_config = {"extra": "forbid"}

    kind: CostmapFilterKind
    published: bool
    reason: str | None = None

    @property
    def gate_name(self) -> str:
        """Name of the gate that judges this kind of zone."""
        return _ZONE_KIND_TEXT[self.kind].gate_name

    def describe(self) -> str:
        """Return the report line for zones that did not reach the nav stack."""
        return (
            f"the seed's {_ZONE_KIND_TEXT[self.kind].zones} did not reach "
            f"the nav stack ({self.reason})"
        )


def serves_speed_mask(zones: "list[ZoneFilterRecord]") -> bool:
    """Return whether a run's zone records say it served SimSentry's speed mask to Nav2.

    Args:
        zones: The run's :attr:`FilterPlan.zones`.

    Returns:
        ``True`` when a speed record is published.
    """
    return any(zone.kind is CostmapFilterKind.SPEED and zone.published for zone in zones)


def _record_opt_out(kind: CostmapFilterKind) -> ZoneFilterRecord:
    """Record the zones of *kind* that the config keeps out of the nav stack."""
    text = _ZONE_KIND_TEXT[kind]
    return ZoneFilterRecord(kind=kind, published=False, reason=f"{text.opt_out_key} is false")


def _leave_filter_to_user(kind: CostmapFilterKind, entry: str, seed_id: str) -> ZoneFilterRecord:
    """Log that the user's own *kind* filter is untouched, and record its zones."""
    logger.info(
        "[%s] Nav2 params already configure a %s filter (%s), "
        "leaving the user's filter setup and servers untouched",
        seed_id,
        kind.value,
        entry,
    )
    return ZoneFilterRecord(
        kind=kind,
        published=False,
        reason=f"the Nav2 params file configures its own {kind.value} filter as {entry}",
    )


class CostmapFilterActivationError(RuntimeError):
    """A seed's filter did not reach the nav stack, so the run must not start."""


class FilterMaskError(RuntimeError):
    """A seed's zones could not be rendered to a mask."""


class FilterMasks(BaseModel):
    """The masks a seed's zones rendered to, or ``None`` where it runs no filter.

    Attributes:
        keepout: Keepout mask YAML, or ``None`` when the seed has no
            forbidden zones or the config opted out.
        speed: Speed mask YAML, or ``None`` on the same two conditions.
        opted_out: Zone kinds the seed carries that the config keeps out
            of the nav stack, so a caller can tell an opt-out from a seed
            without those zones. Empty on the masks a plan serves.
    """

    model_config = {"extra": "forbid"}

    keepout: Path | None = None
    speed: Path | None = None
    opted_out: list[CostmapFilterKind] = Field(default_factory=list)

    def pairs(self) -> "list[tuple[CostmapFilterKind, Path]]":
        """Return ``(kind, mask)`` for each filter to serve, keepout first.

        Returns:
            The pairs in launch order, empty when the seed runs no filter.
        """
        both = ((CostmapFilterKind.KEEPOUT, self.keepout), (CostmapFilterKind.SPEED, self.speed))
        return [(kind, mask) for kind, mask in both if mask is not None]


class FilterPlan(BaseModel):
    """What a run serves after the user's own filter setup is left alone.

    Attributes:
        masks: The masks this run's own servers publish. A filter the user
            already configures is dropped here, so nothing is launched for it.
        params_path: The params file to launch, or ``None`` to keep the base
            file unchanged because this run injects no filter.
        zones: One record per zone kind the seed carries, keepout first,
            saying whether its mask reached the nav stack.
    """

    model_config = {"extra": "forbid"}

    masks: FilterMasks = FilterMasks()
    params_path: Path | None = None
    zones: list[ZoneFilterRecord] = Field(default_factory=list)


def render_filter_masks(
    seed: "ScenarioSeed",
    gen_params: "WorldGenParams",
    output_dir: Path,
    *,
    project_config: "ProjectConfig | None" = None,
    site_policy: "SitePolicy | None" = None,
    robot_top_speed_mps: float | None = None,
) -> FilterMasks:
    """Render a seed's zones to costmap-filter masks.

    Each mask is grid-identical to the seed's map, so the filter reads the
    same cells the gate measures. The speed mask carries the limits the site
    policy resolves to, the numbers the ``speed_zone_violation`` gate judges
    against, and is marked wider than each zone core by its ``approach_m``.
    A speed zone whose command is at or above the robot's top speed is not
    drawn. The keepout mask marks the zone cores alone. A mask is rendered for
    every zone the config admits, whether or not this run ends up serving
    it.

    Args:
        seed: The validated scenario seed.
        gen_params: The world parameters the map was generated from.
        output_dir: Directory the mask files land in, beside the map.
        project_config: Optional project config, read for the two opt-outs.
        site_policy: The site policy whose limits replace the seed's.
        robot_top_speed_mps: The robot's commanded top speed, or ``None``
            when unknown, in which case every speed zone is drawn.

    Returns:
        A :class:`FilterMasks` naming the masks that were rendered and the
        zone kinds the config keeps out of the nav stack.

    Raises:
        FilterMaskError: If either mask generator fails.
    """
    masks = FilterMasks()

    if seed.layout.forbidden_zones:
        if project_config is not None and not project_config.navigation.keepout_filter:
            masks.opted_out.append(CostmapFilterKind.KEEPOUT)
            logger.info(
                "[%s] Keepout filter disabled via navigation.keepout_filter, "
                "zones stay invisible to the nav stack",
                seed.id,
            )
        else:
            logger.info("[%s] Generating keepout mask", seed.id)
            try:
                masks.keepout = generate_keepout_mask(
                    gen_params,
                    seed.layout.forbidden_zones,
                    output_dir=output_dir,
                    name_prefix=seed.id,
                ).yaml_path
            except Exception as exc:
                raise FilterMaskError(f"Keepout mask generation failed: {exc}") from exc

    if seed.layout.speed_zones:
        if project_config is not None and not project_config.navigation.speed_filter:
            masks.opted_out.append(CostmapFilterKind.SPEED)
            logger.info(
                "[%s] Speed filter disabled via navigation.speed_filter, "
                "the nav stack is not told to slow inside the speed zones",
                seed.id,
            )
        else:
            logger.info("[%s] Generating speed mask", seed.id)
            try:
                zone_limits = effective_zone_limits(
                    seed.layout.speed_zones, seed.gates, site_policy, robot_top_speed_mps
                )
                for zone_limit in zone_limits:
                    if not zone_limit.drawn:
                        logger.info("[%s] Speed mask: %s", seed.id, zone_limit.description)
                masks.speed = generate_speed_mask(
                    gen_params,
                    seed.layout.speed_zones,
                    [zone_limit.limit_mps for zone_limit in zone_limits],
                    output_dir=output_dir,
                    name_prefix=seed.id,
                    drawn=[zone_limit.drawn for zone_limit in zone_limits],
                ).yaml_path
            except Exception as exc:
                raise FilterMaskError(f"Speed mask generation failed: {exc}") from exc

    return masks


def inject_filter_params(
    masks: FilterMasks,
    base_params_path: Path | None,
    output_dir: Path,
    seed_id: str = "",
) -> FilterPlan:
    """Write the Nav2 params that point a run's costmaps at its filters.

    A filter the user's own params already load is dropped from the
    returned masks and left entirely to them, servers included. Keepout is
    injected before speed so both land in one file.

    Args:
        masks: The masks this run rendered.
        base_params_path: Params to extend, or ``None`` for stock defaults.
        output_dir: Directory the extended params are written to.
        seed_id: Seed id for the log lines.

    Returns:
        A :class:`FilterPlan` holding the filters this run serves, the
        params file to launch, and one record per zone kind the seed
        carries.

    Raises:
        CostmapFilterActivationError: If either injection fails, under the
            name that filter's failed launch also reports.
    """
    served = FilterMasks()
    zones = [_record_opt_out(kind) for kind in masks.opted_out]
    params_path: Path | None = None
    base = base_params_path

    if masks.keepout is not None:
        entry = configured_costmap_filter(base, CostmapFilterKind.KEEPOUT)
        if entry is not None:
            zones.append(_leave_filter_to_user(CostmapFilterKind.KEEPOUT, entry, seed_id))
        else:
            served.keepout = masks.keepout
            zones.append(ZoneFilterRecord(kind=CostmapFilterKind.KEEPOUT, published=True))
            try:
                base = params_path = inject_keepout_filter_params(
                    base, Path(output_dir) / "nav2_params_keepout.yaml"
                )
            except Exception as exc:
                raise CostmapFilterActivationError(
                    _failure_message(CostmapFilterKind.KEEPOUT, exc)
                ) from exc

    if masks.speed is not None:
        entry = configured_costmap_filter(base, CostmapFilterKind.SPEED)
        if entry is not None:
            zones.append(_leave_filter_to_user(CostmapFilterKind.SPEED, entry, seed_id))
        else:
            served.speed = masks.speed
            zones.append(ZoneFilterRecord(kind=CostmapFilterKind.SPEED, published=True))
            try:
                base = params_path = inject_speed_filter_params(
                    base, Path(output_dir) / "nav2_params_speed.yaml"
                )
            except Exception as exc:
                raise CostmapFilterActivationError(
                    _failure_message(CostmapFilterKind.SPEED, exc)
                ) from exc

    zones.sort(key=lambda record: _ZONE_ORDER.index(record.kind))
    return FilterPlan(masks=served, params_path=params_path, zones=zones)


def launch_configured_filters(
    masks: FilterMasks,
    work_dir: Path,
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: int = FILTER_ACTIVATION_TIMEOUT_S,
    launcher=None,
) -> "dict[CostmapFilterKind, list[subprocess.Popen]]":
    """Launch and activate every filter server a run needs, keepout first.

    Must complete before Nav2 launches, so the latched mask and filter info
    are available when the costmaps configure.

    Args:
        masks: The masks this run serves.
        work_dir: Directory for the servers' log files.
        env: The environment the servers run in, which sets the ROS domain.
            ``None`` inherits this process's.
        timeout_s: Budget for each filter's servers to reach ``active``.
        launcher: Replacement for
            :func:`~simsentry.adapters.nav2.launch_costmap_filter_servers`,
            called with the same keyword arguments. ``None`` calls that
            function directly.

    Returns:
        The server handles per filter kind, so a caller can name and tear down
        each filter separately.

    Raises:
        CostmapFilterActivationError: If any filter fails to come up, after
            tearing down the filters that did. A zone seed that ran anyway
            would flip verdicts without a trace.
    """
    launch = launcher or launch_costmap_filter_servers
    started: dict[CostmapFilterKind, list[subprocess.Popen]] = {}
    for kind, mask_yaml in masks.pairs():
        try:
            started[kind] = launch(
                kind=kind,
                mask_yaml=mask_yaml,
                work_dir=work_dir,
                timeout_s=timeout_s,
                env=env,
            )
        except Exception as exc:
            # The failing kind's own servers are already reaped by the
            # launcher; an earlier kind's are this function's to clean up.
            for procs in started.values():
                kill_costmap_filter_servers(procs)
            raise CostmapFilterActivationError(_failure_message(kind, exc)) from exc
        logger.info("%s filter active (mask %s)", kind.value.capitalize(), mask_yaml.name)
    return started
