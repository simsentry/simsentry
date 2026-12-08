# SPDX-License-Identifier: MIT
"""SimSentry CLI: primary user interface for the warehouse navigation test suite.

Entry point for the ``simsentry`` command. Built on Click (command
routing) and Rich (formatted terminal output). Every ``simsentry``
invocation starts here.

Usage::

    simsentry run --suite ./seeds --tags narrow --format all
    simsentry replay --bundle ./output/replay_001
    simsentry version

This module is intentionally self-contained. It imports only from the
simsentry package itself (``loader``, ``config``) and its declared
dependencies (``click``, ``rich``).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import click
import yaml
from click.core import ParameterSource
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from pydantic import ValidationError

from simsentry.adapters.process_group import (
    end_interrupt_hold,
    install_interrupt_handlers,
    interrupt_signal_name,
    kill_marked_processes,
    mark_run_processes,
)
from simsentry.collision_mesh import UnreadableMeshError
from simsentry.config import (
    ConfigLoadError,
    ProjectConfig,
    RobotConfig,
    load_config,
)
from simsentry.doctor import (
    Nav2FrameReport,
    UsdContractReport,
    inspect_nav2_frames,
    inspect_usd_contract,
    inspect_usd_contract_at,
    run_doctor,
)
from simsentry.eval.gates import (
    GateStatus,
    GateVerdict,
    SitePolicy,
    inconclusive_gates,
    unreachable_gates,
)
from simsentry.cpu_wait import SuiteCpuWait
from simsentry.isolation import CpuSizing
from simsentry.log_format import LOG_DATE_FORMAT, LOG_FORMAT
from simsentry.pip_line import pip_install_line
from simsentry.robot_outline import RobotOutline
from simsentry.top_speed import top_speed_source_text
from simsentry.robot_profile import (
    resolve_costmap_robot_radius,
    resolve_robot_outline,
    resolve_robot_profile,
    resolve_robot_top_speed,
    robot_engines,
)
from simsentry.reports.generate import (
    HTML,
    JSON,
    JUNIT,
    MARKDOWN,
    _get_html_reporter,
    _get_json_reporter,
    emit_reports,
    write_left_out_results,
)
from simsentry.reports.bundle_reader import list_replay_bundles, load_replay_bundle
from simsentry.reports.junit import write_junit_report
from simsentry.reports.markdown import error_detail, format_wall_time, write_markdown_summary
from simsentry.reports.replay import (
    REPLAY_RUNS_DIR,
    BundleReadError,
    load_suite_cpu_sizing,
    load_suite_cpu_wait,
    load_suite_wall_time,
    save_replay_bundle,
    write_suite_run_sidecar,
)
from simsentry.runner import (
    ScenarioResult,
    _bundle_result,
    _get_isaac_suite_runner,
    _seed_error_result,
    run_suite,
)
from simsentry.scenarios.loader import (
    BUILTIN_SEEDS_DIR,
    LIMITS_SEEDS_DIR,
    SchemaValidationError,
    ScenarioSeed,
    SeedLoadError,
    LeftOutSeed,
    SuiteCollisionError,
    SuiteLoad,
    check_unique_seed_ids,
    load_seed,
    load_suites,
    seed_id_pattern,
    validate_seed_yaml,
)
from simsentry.worlds.generator import generate_sdf_file, params_from_seed
from simsentry.worlds.map_generator import generate_map
from simsentry.worlds.route_model import envelope_planning_radius_m, planning_radius_m

try:
    __version__ = importlib_metadata.version("simsentry")
except importlib_metadata.PackageNotFoundError:  # source tree, not installed
    __version__ = "0+unknown"

BANNER = f"SimSentry v{__version__}: Warehouse Navigation Verification"

console = Console(stderr=True)
output_console = Console()  # stdout for data that may be piped

logger = logging.getLogger("simsentry")

# Valid simulation engine backends: single source for the ``--engine``
# choice (run + replay) and for validating an engine value sourced from
# the config file (which bypasses Click's own choice validation).
_ENGINE_CHOICES = ("gazebo", "isaac")


def _configure_logging(verbosity: int) -> None:
    """Map CLI verbosity flags to Python log levels.

    Args:
        verbosity: Number of ``-v`` flags the user passed.
            0 → WARNING, 1 → INFO, 2+ → DEBUG.
    """
    level = logging.WARNING
    if verbosity == 1:
        level = logging.INFO
    elif verbosity >= 2:
        level = logging.DEBUG

    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)


def _load_project_config(config_path: str | None = None) -> ProjectConfig:
    """Load :class:`ProjectConfig` from an optional explicit path.

    Prints a Rich error and exits with code 1 on failure.

    Args:
        config_path: Explicit filesystem path to a ``simsentry.yaml``
            file, or ``None`` for CWD auto-discovery.

    Returns:
        A validated :class:`ProjectConfig`.
    """
    try:
        project_config = load_config(
            config_path=Path(config_path) if config_path else None,
        )
    except (FileNotFoundError, ConfigLoadError) as exc:
        console.print(f"[red]Config error:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc
    return project_config


def _flag_is_default(ctx: click.Context, name: str) -> bool:
    """Return ``True`` when option *name* took its own default value.

    A default-sourced flag yields to the ``simsentry.yaml`` value
    (``flags > config > defaults``); an explicitly-passed flag wins.

    Args:
        ctx: The active Click context.
        name: The option's parameter name (its Python identifier).

    Returns:
        ``True`` if the value came from the option default rather than
        the command line / environment.
    """
    return ctx.get_parameter_source(name) == ParameterSource.DEFAULT


def _resolve_site_policy(project_config: ProjectConfig) -> SitePolicy | None:
    """Return the run's site policy, or ``None`` when the config sets none.

    Args:
        project_config: The loaded project config.

    Returns:
        A :class:`SitePolicy` built from the ``site:`` block, or ``None``
        so gates keep each seed's own limits.
    """
    site = project_config.site
    if site.is_empty():
        return None
    return SitePolicy(
        speed_limit_mps=site.speed_limit_mps,
        speed_zone_limits_mps=dict(site.speed_zone_limits_mps),
        min_clearance_m=site.min_clearance_m,
    )


def _describe_site_policy(policy: SitePolicy) -> str:
    """Render a site policy for the settings block."""
    parts: list[str] = []
    if policy.speed_limit_mps is not None:
        parts.append(f"limit {policy.speed_limit_mps:.2f} m/s")
    zones = ", ".join(f"{cls} {limit:.2f}" for cls, limit in policy.speed_zone_limits_mps.items())
    if zones:
        parts.append(f"zones {zones} m/s")
    if policy.min_clearance_m is not None:
        parts.append(f"clearance {policy.min_clearance_m:.2f} m")
    return "; ".join(parts)


def _resolve_top_speed(
    project_config: ProjectConfig, engine: str
) -> tuple[float | None, str | None]:
    """Resolve the robot under test's commanded top speed.

    Built-in and Pro robots resolve through their profile. A custom robot
    has no profile outside a run, so only the config, its Nav2 params and,
    on Isaac, the bake's speed cap can supply the value. An unknown model returns no top speed, and the
    run's own robot resolution reports that error.

    Args:
        project_config: The loaded project config (``--robot`` already applied).
        engine: The effective engine, selecting the profile's Nav2 overlay.

    Returns:
        ``(top_speed_mps, source)``; ``(None, None)`` when unknown.
    """
    model = project_config.robot.model
    profile = None
    if model != "custom":
        try:
            profile = resolve_robot_profile(model)
        except ValueError:
            return None, None
    return resolve_robot_top_speed(project_config, profile, engine)


def _resolve_costmap_radius(project_config: ProjectConfig, engine: str) -> float | None:
    """Resolve the ``robot_radius`` the robot under test's shipped Nav2 tune sets.

    Args:
        project_config: The loaded project config (``--robot`` already applied).
        engine: The effective engine, selecting the profile's Nav2 overlay.

    Returns:
        The radius in meters, or ``None`` when no shipped tune applies.
    """
    model = project_config.robot.model
    if model == "custom":
        return None
    try:
        profile = resolve_robot_profile(model)
    except ValueError:
        return None
    return resolve_costmap_robot_radius(project_config, profile, engine)


def _use_robot_engine(project_config: ProjectConfig) -> None:
    """Set the config's engine to the robot's own when the robot runs on one engine only.

    Args:
        project_config: The loaded project config (``--robot`` already
            applied). Its ``engine`` is replaced in place.
    """
    try:
        engines = robot_engines(project_config)
    except ValueError:
        return
    if len(engines) != 1 or engines[0] == project_config.engine.lower():
        return
    project_config.engine = engines[0]
    console.print(
        f"[bold]Engine:[/bold] {engines[0]}, the only engine "
        f"{escape(project_config.robot.model)} runs on.\n"
    )


def _require_robot_on_engine(project_config: ProjectConfig, engine: str) -> None:
    """Exit before any seed runs when the robot under test has no asset for the engine.

    Args:
        project_config: The loaded project config (``--robot`` already applied).
        engine: The effective engine of the run.
    """
    try:
        engines = robot_engines(project_config)
    except ValueError:
        return
    if not engines or engine in engines:
        return
    console.print(
        f"[red]{escape(project_config.robot.model)} does not run on {engine}.[/red] "
        f"It runs on {' and '.join(engines)} only."
    )
    raise SystemExit(1)


def _setting_phrase(ctx: click.Context, name: str, flag_phrase: str, config_phrase: str) -> str:
    """Name a resolved setting by its source in a rejection message.

    Meaningful only for a resolved value that differs from the option's
    hardcoded default, where default-sourced implies simsentry.yaml.

    Args:
        ctx: The active Click context.
        name: The option's parameter name (its Python identifier).
        flag_phrase: Wording when the flag was passed explicitly.
        config_phrase: Wording when the value came from simsentry.yaml.

    Returns:
        The phrase matching the resolved value's source.
    """
    return config_phrase if _flag_is_default(ctx, name) else flag_phrase


# Builtin suite names ship with the package; "starter" is the 18-seed free
# pack bundled under simsentry/scenarios/seeds/ and "limits" the
# operational-limit spec seeds under scenarios/seeds_limits/ (both resolved
# package-relative so they work editable and as an installed wheel).
_BUILTIN_SUITES: dict[str, Path] = {
    "starter": BUILTIN_SEEDS_DIR,
    "limits": LIMITS_SEEDS_DIR,
}

_PRO_SUITE_NAMES: frozenset[str] = frozenset({"pro", "pro-limits"})


def _get_pro_suite_resolver():
    """Return the Pro builtin-suite resolver, or ``None`` when Pro is absent.

    Lazy import so the free package never references ``simsentry_pro`` at
    module load.

    Returns:
        A ``(suite_names, resolve, license_error)`` triple when
        simsentry-pro is installed: the frozenset of Pro suite names, the
        license-gated ``resolve(name) -> Path`` callable, and the
        ``ProLicenseError`` type the gate raises. ``None`` otherwise.
    """
    try:
        from simsentry_pro.license import ProLicenseError
        from simsentry_pro.scenarios import PRO_SUITE_NAMES, resolve_pro_suite
    except ImportError:
        return None
    return PRO_SUITE_NAMES, resolve_pro_suite, ProLicenseError


def _pro_seed_suite_dir(suite: str) -> Path | None:
    """Resolve a Pro builtin-suite name to its dir, or ``None`` if not one.

    The Pro seed library is license-gated at this discovery layer: when
    *suite* names a Pro suite but no valid license resolves, the gate's
    decline message (feature name + purchase link) is printed and the
    process exits. A free user's ``--suite starter`` / ``--suite ./dir``
    never reaches the gate because those names don't match.

    Raises:
        SystemExit: When *suite* is a Pro suite but no valid license resolves.
    """
    resolver = _get_pro_suite_resolver()
    if resolver is None:
        return None
    suite_names, resolve, license_error = resolver
    if suite not in suite_names:
        return None
    try:
        return resolve(suite)
    except license_error as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        raise SystemExit(1) from exc


def _resolve_suite_dir(suite: str) -> Path:
    """Resolve a ``--suite`` value to a filesystem path.

    Builtin suite names (see :data:`_BUILTIN_SUITES`) expand to their
    package-relative paths. Pro suite names resolve through the
    license-gated Pro discovery hook. Everything else is treated as a
    filesystem path as-is.

    Raises:
        click.UsageError: When *suite* is a Pro suite name, simsentry-pro
            is not installed, and no directory of that name exists.
    """
    if suite in _BUILTIN_SUITES:
        return _BUILTIN_SUITES[suite]
    pro_dir = _pro_seed_suite_dir(suite)
    if pro_dir is not None:
        return pro_dir
    path = Path(suite)
    if suite in _PRO_SUITE_NAMES and not path.is_dir():
        raise click.UsageError(f"The {suite} suite requires simsentry-pro, which is not installed.")
    return path


def _map_seed_source_paths(suite_dirs: list[Path]) -> dict[str, Path]:
    """Map each seed id to its source YAML path across *suite_dirs*.

    A lightweight id-only read. Full schema and Pydantic validation already
    ran in :func:`load_suites`; this only recovers the on-disk path so
    replay bundles can copy the original ``seed.yaml``.

    Args:
        suite_dirs: Resolved, existing suite directories.

    Returns:
        Mapping of seed id to the path of the YAML it was loaded from.
    """
    source_paths: dict[str, Path] = {}
    for suite_dir in suite_dirs:
        for p in sorted(suite_dir.iterdir()):
            if p.suffix.lower() not in (".yaml", ".yml"):
                continue
            try:
                with open(p, encoding="utf-8") as fh:
                    data = yaml.safe_load(fh)
            except (yaml.YAMLError, OSError) as exc:
                logger.debug("Skipping %s for replay source-path map: %s", p, exc)
                continue
            if isinstance(data, dict) and "id" in data:
                source_paths[data["id"]] = p
    return source_paths


def _resolve_seeds(
    suites: tuple[str, ...],
    seed: Optional[str],
    tags: Optional[str],
) -> tuple[SuiteLoad, dict[str, Path]]:
    """Load scenario seeds from the provided CLI options.

    Exactly one of *suites* or *seed* must be given. Multiple ``--suite``
    values are loaded in order and concatenated; two seed files holding
    one id raise :class:`SuiteCollisionError`.

    Args:
        suites: Tuple of directory paths or builtin suite names.
        seed:  Path to a single YAML seed file.
        tags:  Comma-separated tag filter string, or ``None``.

    Returns:
        A ``(load, source_paths)`` pair: the validated seeds with the
        suite files that did not load, and a mapping of seed id to the
        YAML path it was loaded from (for replay bundles). A ``--seed``
        file that does not load raises instead.

    Raises:
        click.UsageError: If neither or both of *suites* / *seed* are
            provided, or if a resolved path does not exist.
    """
    if suites and seed:
        raise click.UsageError("Provide --suite or --seed, not both.")
    if not suites and not seed:
        raise click.UsageError("Provide --suite or --seed.")

    tag_list: list[str] | None = None
    if tags:
        tag_list = [t.strip() for t in tags.split(",") if t.strip()]

    if seed:
        seed_path = Path(seed)
        if not seed_path.is_file():
            raise click.UsageError(f"Seed file not found: {seed_path}")
        loaded = load_seed(seed_path)
        if tag_list and not set(tag_list).intersection(loaded.tags):
            console.print(
                f"[yellow]Warning:[/yellow] seed '{loaded.id}' does not "
                f"match any of the requested tags ({escape(', '.join(tag_list))}). "
                "When using --seed, the seed always runs regardless of "
                "--tags. Use --suite with --tags to filter by tag.",
            )
        return SuiteLoad(seeds=[loaded]), {loaded.id: seed_path}

    suite_dirs: list[Path] = []
    for s in suites:
        suite_dir = _resolve_suite_dir(s)
        if not suite_dir.is_dir():
            raise click.UsageError(f"Suite directory not found: {suite_dir}")
        suite_dirs.append(suite_dir)

    return load_suites(suite_dirs, tags=tag_list), _map_seed_source_paths(suite_dirs)


def _left_out_results(
    left_out: list[LeftOutSeed],
    *,
    engine: str,
    robot_model: str,
    suite_started_at: str,
) -> list[ScenarioResult]:
    """Return one ``config`` error per seed file the suite left out, for the reports and the exit code."""
    return [
        ScenarioResult(
            seed_id=item.seed_id,
            status="error",
            error_kind="config",
            error_message=f"{item.path.name} did not load, so the suite did not run it. {item.error}",
            engine=engine,  # type: ignore[arg-type]
            robot_model=robot_model,
            suite_started_at=suite_started_at,
            seed_file=str(item.path),
        )
        for item in left_out
    ]


def _print_left_out(left_out: list[LeftOutSeed]) -> None:
    """Name every seed file the suite left out, with why it did not load."""
    noun = "file" if len(left_out) == 1 else "files"
    console.print(
        f"[bold red]{len(left_out)} seed {noun} did not load and will not run:[/bold red]"
    )
    for item in left_out:
        console.print(f"  {escape(str(item.path))}: {escape(item.error)}")
    console.print()


def _write_run_reports(
    results: list[ScenarioResult],
    report_path: Path,
    report_formats: set[str],
    *,
    suite_started_at: str,
    wall_elapsed: float,
    suites: list[str] | None,
    interrupted: bool = False,
) -> None:
    """Write the run's reports from its results and print where they went.

    Args:
        results: Every scenario result of this run, the left-out seed files included.
        report_path: The run's report directory.
        report_formats: The formats to write. The markdown summary is always written.
        suite_started_at: ISO 8601 stamp of the suite's start.
        wall_elapsed: Seconds the suite ran, used when no suite sidecar records it.
        suites: The suite names the run was invoked with.
        interrupted: Whether a signal stopped the run. Then only the JUnit report
            and the summary are written, and the command that writes the others
            is printed.
    """
    try:
        # The final XML is written from this invocation's results, never from
        # every bundle in replays/. Bundles left in a shared
        # workspace by earlier runs cannot surface as testcases in this run's
        # report. `simsentry report` is the explicit regenerate-from-bundles
        # accumulator. The wall time comes from the suite sidecar when
        # present so a later regeneration from bundles is byte-identical.
        sidecar_wall_time = load_suite_wall_time(report_path / "replays")
        cpu_sizing = load_suite_cpu_sizing(report_path / "replays")
        cpu_wait = load_suite_cpu_wait(report_path / "replays")
        write_junit_report(
            results,
            report_path,
            timestamp=suite_started_at,
            replays_dir=report_path / "replays",
            suite_wall_time_s=(
                sidecar_wall_time if sidecar_wall_time is not None else wall_elapsed
            ),
            cpu_sizing=cpu_sizing,
            cpu_wait=cpu_wait,
        )
        # The sidecar wall time is preferred for the same reason as the
        # JUnit time attribute: `simsentry report` reads it back, so the
        # regenerated summary is byte-identical.
        write_markdown_summary(
            results,
            report_path,
            replays_dir=report_path / "replays",
            suite_wall_time_s=(
                sidecar_wall_time if sidecar_wall_time is not None else wall_elapsed
            ),
            suites=suites,
            cpu_sizing=cpu_sizing,
            cpu_wait=cpu_wait,
        )
        extra_formats = report_formats - {JUNIT}
        if extra_formats and interrupted:
            # Both read every bundle's result, so their time grows with what the run recorded.
            for fmt, name in ((JSON, "simsentry_results.json"), (HTML, "report.html")):
                if fmt in extra_formats:
                    (report_path / name).unlink(missing_ok=True)
        elif extra_formats:
            # include_all_replays=False scopes the Pro reports to the seed
            # ids in the XML written above, the same invocation-scoping.
            emit_reports(
                replays_dir=report_path / "replays",
                output_dir=report_path,
                formats=extra_formats,
                include_all_replays=False,
            )
        if JUNIT in report_formats:
            console.print(
                f"  JUnit report: [bold]{escape(str(report_path / 'simsentry_results.xml'))}[/bold]"
            )
        console.print(f"  Run summary : [bold]{escape(str(report_path / 'summary.md'))}[/bold]")
        if extra_formats and interrupted:
            rerun_format = "all" if HTML in extra_formats else "json"
            console.print(
                "  The run was interrupted, so it wrote no JSON or HTML report. Write them with "
                f"[bold]simsentry report --input {escape(str(report_path))} "
                f"--format {rerun_format}[/bold]"
            )
        elif JSON in report_formats:
            console.print(
                f"  JSON report : [bold]{escape(str(report_path / 'simsentry_results.json'))}[/bold]"
            )
        if HTML in report_formats and not interrupted:
            console.print(
                f"  HTML report : [bold]{escape(str(report_path / 'report.html'))}[/bold]"
            )
    except Exception as exc:
        console.print(f"[yellow]Warning: report generation failed: {escape(str(exc))}[/yellow]")


def _gate_summary(seed: ScenarioSeed) -> str:
    """Return a compact string summarizing the active gates.

    Each active gate is represented by a short token so the table column
    stays narrow.

    Args:
        seed: A loaded scenario seed.

    Returns:
        Space-separated gate tokens, e.g. ``"col fz es clr goal spd"``.
    """
    parts: list[str] = []
    g = seed.gates
    if g.collisions is not None:
        parts.append(f"col≤{g.collisions.max}")
    if g.forbidden_zone_entry is not None:
        parts.append(f"fz≤{g.forbidden_zone_entry.max}")
    if g.speed_zone_violation is not None:
        parts.append(f"sz≤{g.speed_zone_violation.max}")
    if g.min_clearance_m is not None:
        parts.append(f"clr≥{g.min_clearance_m.min}m")
    if g.goal_reached:
        parts.append("goal")
    if g.max_speed_mps is not None:
        parts.append(f"spd≤{g.max_speed_mps.max}")
    return " ".join(parts) if parts else "-"


def _add_seed_id_column(table: Table, seed_ids: list[str]) -> None:
    """Add a Seed ID column as wide as its longest id, never wrapped or cut.

    Args:
        table: The table to add the column to.
        seed_ids: Every seed id the table will hold.
    """
    # A CI log is not a terminal, so Rich lays the table out at 80 columns, and a
    # cut id loses the digits that tell the seeds apart.
    table.add_column(
        "Seed ID",
        style="bold",
        no_wrap=True,
        min_width=max((len(seed_id) for seed_id in seed_ids), default=None),
    )


def _build_seed_table(seeds: list[ScenarioSeed]) -> Table:
    """Build a Rich table summarizing the loaded scenario seeds.

    Args:
        seeds: List of validated seeds to display.

    Returns:
        A :class:`rich.table.Table` ready for printing.
    """
    table = Table(
        title="Scenario Seeds",
        title_style="bold cyan",
        show_lines=False,
        pad_edge=True,
        expand=False,
    )
    table.add_column("#", style="dim", justify="right", width=4)
    _add_seed_id_column(table, [s.id for s in seeds])
    table.add_column("Archetype")
    table.add_column("Surface")
    table.add_column("Dynamic Actors", justify="right")
    table.add_column("Tags")
    table.add_column("Gates")

    for idx, s in enumerate(seeds, start=1):
        actor_count = len(s.actors_dynamic)
        actor_str = str(actor_count) if actor_count else "-"

        tag_text = Text(", ".join(s.tags), style="dim")
        gate_text = _gate_summary(s)

        table.add_row(
            str(idx),
            s.id,
            s.layout.archetype,
            s.layout.surface,
            actor_str,
            tag_text,
            gate_text,
        )

    return table


def _scenarios(count: int) -> str:
    return "scenario" if count == 1 else "scenarios"


def _status_style(status: str) -> str:
    """Return a Rich markup style string for a scenario status.

    Args:
        status: One of ``"passed"``, ``"failed"``, ``"error"``,
            ``"timeout"``.

    Returns:
        A Rich style tag string, e.g. ``"bold green"``.
    """
    return {
        "passed": "bold green",
        "failed": "bold red",
        "error": "bold red",
        "timeout": "bold yellow",
    }.get(status, "dim")


def _result_line(done: int, total: int, result: ScenarioResult) -> Text:
    """Return the one-line progress text for a finished scenario.

    Args:
        done: How many scenarios have finished, this one included.
        total: How many scenarios the run holds.
        result: The finished scenario's result.

    Returns:
        ``[done/total] seed status``, the status word in its verdict style.
    """
    return Text.assemble(
        (f"[{done}/{total}] {result.seed_id} ", "dim"),
        (result.status, _status_style(result.status)),
    )


def _build_results_table(results: list[ScenarioResult]) -> Table:
    """Build a Rich table summarizing scenario execution results.

    Args:
        results: List of results returned by :func:`run_suite`.

    Returns:
        A :class:`rich.table.Table` ready for printing.
    """
    table = Table(
        title="Scenario Results",
        title_style="bold cyan",
        show_lines=False,
        pad_edge=True,
        expand=False,
    )
    table.add_column("#", style="dim", justify="right", width=4)
    _add_seed_id_column(table, [r.seed_id for r in results])
    table.add_column("Status")
    table.add_column("Goal Reached", justify="center")
    table.add_column("Gates")
    table.add_column("Duration", justify="right")
    table.add_column("Nav Status")

    for idx, r in enumerate(results, start=1):
        style = _status_style(r.status)
        status_text = Text(r.status.upper(), style=style)
        duration_text = f"{r.duration_s:.1f} s"
        nav_text = r.nav_status or "-"

        # Gate evaluation summary
        if r.gate_evaluation is not None:
            ge = r.gate_evaluation
            if not ge.all_passed:
                gate_text = Text(ge.summary, style="red")
            elif ge.inconclusive:
                gate_text = Text(ge.summary, style="yellow")
            else:
                gate_text = Text(ge.summary, style="green")
            goal_text = Text(
                "✓" if r.goal_reached else "✗", style="green" if r.goal_reached else "red"
            )
        else:
            gate_text = Text("-", style="dim")
            goal_text = Text("-", style="dim")

        table.add_row(
            str(idx),
            r.seed_id,
            status_text,
            goal_text,
            gate_text,
            duration_text,
            nav_text,
        )

    return table


# Gate verdict messages open with this tag; the section heading already
# says the gates failed, so it is stripped from the rendered line.
_FAIL_MESSAGE_PREFIX = "FAIL: "
_SKIP_MESSAGE_PREFIX = "SKIP: "

# Widest gate name (``forbidden_zone_entry``) plus separating spaces, so
# the measured values line up in a column.
_GATE_NAME_WIDTH = 22


def _failed_gates(result: ScenarioResult) -> list[GateVerdict]:
    if result.gate_evaluation is None:
        return []
    return [v for v in result.gate_evaluation.verdicts if v.status == GateStatus.FAILED]


def _is_inconclusive(result: ScenarioResult) -> bool:
    """Whether an error result's only defect is an unmeasured gate."""
    return result.error_kind == "gates_inconclusive"


def _unreported_results(
    seeds: list[ScenarioSeed],
    reported: list[ScenarioResult],
    replays_dir: Path,
    suite_started_at: str,
) -> list[ScenarioResult]:
    """Return the results this run saved in bundles but never reported, in seed order.

    An interrupt ends a scenario after its bundle is saved and before its
    result reaches this process. A bundle counts only when it carries this
    run's ``suite_started_at``, so one an earlier run left in the same folder
    is never reported as this run's.

    Args:
        seeds: The seeds this run selected.
        reported: The results already reported.
        replays_dir: The run's ``replays/`` folder.
        suite_started_at: This run's start timestamp.

    Returns:
        One result per seed that has no reported result and a bundle from
        this run.
    """
    reported_ids = {result.seed_id for result in reported}
    found = []
    for seed in seeds:
        if seed.id in reported_ids:
            continue
        result = _bundle_result(replays_dir / seed.id, suite_started_at)
        if result is not None:
            found.append(result)
    return found


def _interrupted_results(
    seeds: list[ScenarioSeed],
    reported: list[ScenarioResult],
    exc: KeyboardInterrupt,
    *,
    output_dir: Path,
    seed_yaml_paths: dict[str, Path],
    engine: str,
    suite_started_at: str,
    project_config: ProjectConfig,
    site_policy: SitePolicy | None,
    robot_top_speed_mps: float | None,
    robot_top_speed_source: str | None,
) -> list[ScenarioResult]:
    """Return an ``interrupted`` error for each seed an interrupted run has no result for.

    Args:
        seeds: The seeds this run selected.
        reported: The results the run reported and the ones its bundles hold.
        exc: The interrupt, which names the signal in the error text.
        output_dir: The run's report folder. Each error is saved in a bundle under its ``replays/``.
        seed_yaml_paths: Each seed's YAML file, by seed id, copied into its bundle.
        engine: Stamped on every result.
        suite_started_at: This run's start timestamp.
        project_config: The run's config, which names the robot.
        site_policy: Stamped on every result.
        robot_top_speed_mps: Stamped on every result.
        robot_top_speed_source: Stamped on every result.

    Returns:
        One result per seed that has none in *reported*.
    """
    reported_ids = {result.seed_id for result in reported}
    message = (
        f"Interrupted by {interrupt_signal_name(exc)} before the scenario started or finished, "
        "so there is no verdict."
    )
    results = []
    for seed in seeds:
        if seed.id in reported_ids:
            continue
        result = _seed_error_result(
            seed,
            message,
            error_kind="interrupted",
            engine=engine,
            suite_started_at=suite_started_at,
            project_config=project_config,
            site_policy=site_policy,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
        )
        # Replaces a bundle an earlier run left, which `simsentry report` would read as this run's.
        save_replay_bundle(
            seed=seed,
            result=result,
            output_dir=output_dir,
            seed_yaml_path=seed_yaml_paths.get(seed.id),
        )
        results.append(result)
    return results


def _print_replay_hint(result: ScenarioResult, replays_dir: Path | None) -> None:
    if replays_dir is None or result.seed_file is not None:
        return
    hint = Text("    ")
    hint.append("replay: ", style="dim")
    hint.append(f"simsentry replay --bundle {Path(replays_dir) / result.seed_id}")
    # Wrapping a copy-pasteable one-liner at the console width breaks it.
    output_console.print(hint, soft_wrap=True)


def _print_failed_gates(
    results: list[ScenarioResult],
    replays_dir: Path | None,
) -> None:
    """Print the measured failure behind each red Gates cell.

    Args:
        results: Scenario results from one suite invocation.
        replays_dir: Directory holding per-seed replay bundles, used for
            the one-command reproduction hint. ``None`` omits the hints.
    """
    failing = [(r, failed) for r in results if (failed := _failed_gates(r))]
    if not failing:
        return

    output_console.print("[bold]Failed gates:[/bold]")
    for result, verdicts in failing:
        output_console.print()
        output_console.print(Text(f"  {result.seed_id}", style="bold red"))
        for verdict in verdicts:
            line = Text("    ")
            line.append(f"{verdict.gate_name:<{_GATE_NAME_WIDTH}}", style="bold")
            line.append(verdict.message.removeprefix(_FAIL_MESSAGE_PREFIX) or verdict.actual)
            output_console.print(line)
        _print_replay_hint(result, replays_dir)
    output_console.print()


def _print_inconclusive_gates(
    results: list[ScenarioResult],
    replays_dir: Path | None,
) -> None:
    """Print the gate with no verdict behind each yellow Gates cell.

    Args:
        results: Scenario results from one suite invocation.
        replays_dir: Directory holding per-seed replay bundles, used for
            the replay hint of a scenario whose only defect is an
            unmeasured gate. ``None`` omits the hints.
    """
    inconclusive = [
        (r, gates)
        for r in results
        if r.gate_evaluation is not None and (gates := inconclusive_gates(r.gate_evaluation))
    ]
    if not inconclusive:
        return

    output_console.print("[bold]Inconclusive gates (no verdict):[/bold]")
    for result, verdicts in inconclusive:
        output_console.print()
        output_console.print(Text(f"  {result.seed_id}", style="bold yellow"))
        for verdict in verdicts:
            line = Text("    ")
            line.append(f"{verdict.gate_name:<{_GATE_NAME_WIDTH}}", style="bold")
            line.append(verdict.message.removeprefix(_SKIP_MESSAGE_PREFIX))
            output_console.print(line)
        if _is_inconclusive(result):
            _print_replay_hint(result, replays_dir)
    output_console.print()


def _print_errors_and_timeouts(
    results: list[ScenarioResult],
    replays_dir: Path | None,
) -> None:
    """Print the first line of what went wrong in each error and timeout.

    An error whose only defect is an unmeasured gate is left out: its
    message is built from the gate reasons the inconclusive block prints.

    Args:
        results: Scenario results from one suite invocation.
        replays_dir: Directory holding per-seed replay bundles, used for
            the replay hint of a scenario with no failed gate. ``None``
            omits the hints.
    """
    listed = [r for r in results if r.status in ("error", "timeout") and not _is_inconclusive(r)]
    if not listed:
        return

    output_console.print("[bold]Errors and timeouts:[/bold]")
    for result in listed:
        output_console.print()
        output_console.print(Text(f"  {result.seed_id}", style=_status_style(result.status)))
        first_line = error_detail(result).split("\n", 1)[0]
        # Wrapped here, not by Rich, so every line keeps the indent and a long
        # path stays whole for copying.
        wrapped = textwrap.fill(
            first_line,
            width=output_console.width,
            initial_indent="    ",
            subsequent_indent="    ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        output_console.print(Text(wrapped), soft_wrap=True)
        if not _failed_gates(result):
            _print_replay_hint(result, replays_dir)
    output_console.print()


def _print_result_details(results: list[ScenarioResult], replays_dir: Path | None) -> None:
    """Print what went wrong in every scenario that did not pass, under the results table.

    Each scenario gets one replay hint, in the first of these blocks that
    applies: its failed gates, its unmeasured gates when they are its only
    defect, its error or timeout.

    Args:
        results: Scenario results from one suite invocation.
        replays_dir: Directory holding per-seed replay bundles, used for
            the one-command reproduction hints. ``None`` omits the hints.
    """
    _print_failed_gates(results, replays_dir)
    _print_inconclusive_gates(results, replays_dir)
    _print_errors_and_timeouts(results, replays_dir)


def _require_display_for_gui(ctx: click.Context, headless: bool) -> None:
    """Fail fast when a GUI run is requested but ``DISPLAY`` is unset.

    Engine-agnostic: a display-less host gets a named refusal before any
    engine boots. Only unset-ness is checked here; the Gazebo adapter
    separately probes the display for liveness on its GUI path.

    Args:
        ctx: The active Click context, used to name the GUI request by
            its source in the refusal.
        headless: The resolved headless value (flags > config > default).

    Raises:
        SystemExit: When *headless* is ``False`` and ``DISPLAY`` is unset.
    """
    if headless or os.environ.get("DISPLAY"):
        return
    gui_request = _setting_phrase(
        ctx, "headless", "--no-headless", "headless: false (simsentry.yaml)"
    )
    remedy = _setting_phrase(ctx, "headless", "drop the flag", "set headless: true")
    console.print(
        f"[red]{gui_request} needs a reachable X display but DISPLAY is unset; "
        f"set DISPLAY or {remedy}.[/red]"
    )
    raise SystemExit(1)


def _get_pro_license_check():
    """Return the Pro license-check callable, or ``None`` when Pro is absent.

    Lazy import so the free package never references ``simsentry_pro`` at
    module load.

    Returns:
        The ``check_pro_license`` callable when simsentry-pro is
        installed, otherwise ``None``.
    """
    try:
        from simsentry_pro.license import check_pro_license
    except ImportError:
        return None
    return check_pro_license


def _enforce_pro_license() -> None:
    """Fail fast when a Pro feature is requested without a valid license.

    The authoritative gate lives inside the Pro entry points so every
    caller is covered; this CLI-side check is a convenience that aborts
    before any work starts. A no-op when simsentry-pro is absent (the
    caller has already surfaced the missing-package notice).
    """
    check = _get_pro_license_check()
    if check is not None and not check():
        console.print(
            "[yellow]simsentry-pro license check failed.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)


# A requirement with an environment marker or a version range does not match.
_EXACT_SIMSENTRY_REQUIREMENT = re.compile(
    r"simsentry(?:\[[^\]]*\])?\s*==\s*([^\s,;]+)", re.IGNORECASE
)


def _installed_pro_release() -> tuple[str, str | None] | None:
    """Return the installed simsentry-pro version and the simsentry release it requires.

    Returns:
        ``(pro_version, required)``, where *required* is ``None`` when
        simsentry-pro requires no exact simsentry release (the PyPI
        placeholder), or ``None`` when simsentry-pro is not installed.
    """
    try:
        pro_version = importlib_metadata.version("simsentry-pro")
    except importlib_metadata.PackageNotFoundError:
        return None
    for requirement in importlib_metadata.requires("simsentry-pro") or []:
        match = _EXACT_SIMSENTRY_REQUIREMENT.fullmatch(requirement.strip())
        if match:
            return pro_version, match.group(1)
    return pro_version, None


def _release_mismatch(pro: tuple[str, str | None] | None) -> str | None:
    """Return the message for a simsentry-pro that requires another simsentry release.

    Args:
        pro: What :func:`_installed_pro_release` returned.

    Returns:
        The message naming both versions and the pip line that installs
        the release simsentry-pro requires, or ``None`` when they match.
    """
    if pro is None or pro[1] in (None, __version__):
        return None
    pro_version, required = pro
    return (
        f"simsentry-pro {pro_version} requires simsentry {required}, "
        f"and simsentry {__version__} is installed. "
        f"Install the release it requires: {pip_install_line(f'simsentry=={required}')}"
    )


def _require_isaac_engine() -> None:
    """Exit before any seed runs when the Isaac Sim engine cannot run here.

    The engine needs simsentry-pro installed and a valid license.
    """
    if _get_isaac_suite_runner() is None:
        console.print(
            "[yellow]The Isaac Sim engine is a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    _enforce_pro_license()


def _get_scenario_generator():
    """Return the Pro scenario-generator entry point, or ``None`` when Pro is absent.

    When simsentry-pro is installed, returns a callable with signature
    ``(taxonomy_name: str, count: int, output_dir: Path, seed_prefix: str,
    rng_seed: int | None, robot_model: str | None, robot_top_speed_mps:
    float | None, robot_top_speed_source: str | None, site_policy:
    SitePolicy | None, robot_envelope_m: float | None) -> list[Path]``.
    The callable resolves the taxonomy name to a :class:`Taxonomy`
    instance and delegates to ``generate_and_save`` (which enforces the
    Pro license and writes the speed-gate note into each file's header).
    """
    try:
        from simsentry_pro.generator import WAREHOUSE_NAV, generate_and_save
    except ImportError:
        return None

    taxonomies = {"warehouse_nav": WAREHOUSE_NAV}

    def _run(
        taxonomy_name: str,
        count: int,
        output_dir: Path,
        seed_prefix: str,
        rng_seed: Optional[int],
        robot_model: Optional[str],
        robot_top_speed_mps: Optional[float],
        robot_top_speed_source: Optional[str],
        site_policy: Optional[SitePolicy],
        robot_envelope_m: Optional[float],
    ) -> list[Path]:
        if taxonomy_name not in taxonomies:
            raise ValueError(
                f"unknown taxonomy: {taxonomy_name!r}; available: {sorted(taxonomies)}"
            )
        return generate_and_save(
            taxonomies[taxonomy_name],
            count,
            output_dir,
            seed_prefix,
            rng_seed,
            robot_model=robot_model,
            robot_top_speed_mps=robot_top_speed_mps,
            robot_top_speed_source=robot_top_speed_source,
            site_policy=site_policy,
            robot_envelope_m=robot_envelope_m,
        )

    return _run


def _get_robot_envelope_max_m() -> Optional[float]:
    """Return the widest robot circle the Pro generator can draw for.

    Returns:
        The largest ``--robot-envelope-m`` in meters when simsentry-pro is
        installed, otherwise ``None``.
    """
    try:
        from simsentry_pro.generator import ROBOT_ENVELOPE_MAX_M
    except ImportError:
        return None
    return ROBOT_ENVELOPE_MAX_M


@click.group(invoke_without_command=True)
@click.pass_context
def main(ctx: click.Context) -> None:
    """SimSentry: CI-ready warehouse navigation verification for ROS 2.

    \b
    Quick start:
      simsentry run --suite starter --report ./output
      simsentry validate --suite ./my_seeds
      simsentry replay --list --report ./output
    """
    if ctx.invoked_subcommand is None:
        console.print(f"[bold cyan]{BANNER}[/bold cyan]")
        console.print("Run [bold]simsentry --help[/bold] for usage.\n")
    elif ctx.invoked_subcommand != "version":
        mismatch = _release_mismatch(_installed_pro_release())
        if mismatch is not None:
            console.print(f"[red]{escape(mismatch)}[/red]")
            raise SystemExit(2)


@main.command(
    epilog="""\b
Examples:
  simsentry run --suite starter
  simsentry run --suite starter --suite ./my_seeds
  simsentry run --seed ./my_seeds/narrow_aisle.yaml
  simsentry run --suite starter --tags narrow --report ./out -vv
""",
)
@click.option(
    "--engine",
    type=click.Choice(_ENGINE_CHOICES, case_sensitive=False),
    default="gazebo",
    show_default=True,
    help=(
        'Simulation engine backend ("isaac" requires simsentry-pro). '
        "If omitted, a robot that supports only one engine runs on that engine."
    ),
)
@click.option(
    "--robot",
    "robot",
    type=str,
    default=None,
    help=(
        "Robot under test (e.g. turtlebot3_waffle, turtlebot3_burger, "
        "carter, custom). Overrides simsentry.yaml's robot.model."
    ),
)
@click.option(
    "--suite",
    type=click.Path(),
    multiple=True,
    help='Directory of YAML seeds or a named suite ("starter" or "limits"; "pro" and "pro-limits" require simsentry-pro). May be passed multiple times to merge suites.',
)
@click.option(
    "--seed",
    "seed_path",
    type=click.Path(),
    default=None,
    help="Path to a single YAML seed file (alternative to --suite).",
)
@click.option(
    "--tags",
    type=str,
    default=None,
    help="Comma-separated tag filter: runs seeds matching ANY listed tag (OR logic).",
)
@click.option(
    "--report",
    "report_dir",
    type=click.Path(),
    default="./output",
    show_default=True,
    help="Output directory for reports and replay bundles.",
)
@click.option(
    "--format",
    "report_format",
    type=click.Choice(["junit", "json", "all"], case_sensitive=False),
    default="junit",
    show_default=True,
    help=(
        "Report output format. 'junit' (free), 'json' (Pro: adds JSON "
        "alongside JUnit), or 'all' (Pro: JUnit + JSON + HTML)."
    ),
)
@click.option(
    "--headless/--no-headless",
    default=True,
    show_default=True,
    help=(
        "Run the simulation without a GUI (default). --no-headless opens "
        "the simulator window (gzclient on Gazebo, the Isaac Sim window on "
        "Isaac); it needs a local X display and a sequential run "
        "(--parallel above 1 rejects it). A multi-seed suite opens one viewer per "
        "scenario in sequence."
    ),
)
@click.option(
    "--timeout",
    type=int,
    default=None,
    help="Override max_runtime_s for every scenario (seconds).",
)
@click.option(
    "--parallel",
    type=int,
    default=1,
    show_default=True,
    help=(
        "Run this many distinct seeds concurrently: Gazebo across worker "
        "processes, Isaac across envs in one SimulationApp."
    ),
)
@click.option(
    "--reps",
    type=int,
    default=1,
    show_default=True,
    help=(
        "Run each scenario this many times and gate on the worst result "
        "(worst-of-N). It measures how much your own stack varies, for example "
        "a controller that samples trajectories without a fixed seed. Applies "
        "to both engines (default 1)."
    ),
)
@click.option(
    "--dry-run/--no-dry-run",
    default=False,
    show_default=True,
    help="If set, only display the scenario summary without executing.",
)
@click.option(
    "--keep-work-dir",
    is_flag=True,
    default=False,
    help=(
        "Keep the run's work directory under the system temp directory. It "
        "contains the logs and streams the replay bundles are copied from. Without "
        "this flag the directory is removed when the run ends, unless a bundle "
        "could not be saved."
    ),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase verbosity (-v info, -vv debug). The default log level is warning.",
)
@click.pass_context
def run(
    ctx: click.Context,
    engine: str,
    robot: Optional[str],
    suite: tuple[str, ...],
    seed_path: Optional[str],
    tags: Optional[str],
    report_dir: str,
    report_format: str,
    headless: bool,
    timeout: Optional[int],
    parallel: int,
    reps: int,
    dry_run: bool,
    keep_work_dir: bool,
    config_path: Optional[str],
    verbose: int,
) -> None:
    """Load scenario seeds and run warehouse navigation tests.

    Provide either --suite (a directory of YAML seeds or a named suite)
    or --seed (single file). Seeds are validated against the
    scenario_seed_v1 schema, then displayed as a summary table.

    Each scenario runs on an occupancy grid rasterized from the seed's
    layout, and Nav2 localizes against it with AMCL.
    """
    _configure_logging(verbose)
    mark_run_processes()
    # A signal during setup waits for the seed list, so the interrupt branch can list every seed.
    install_interrupt_handlers(hold=True)
    console.print(f"[bold cyan]{BANNER}[/bold cyan]\n")

    project_config = _load_project_config(config_path)

    # A present simsentry.yaml must name the robot under test: silently
    # defaulting it would verify the wrong geometry yet still emit a green
    # report. A fresh clone with no config file keeps the convenience default.
    if (
        robot is None
        and project_config.has_config_source()
        and "model" not in project_config.robot.model_fields_set
    ):
        console.print(
            f"[red]Config error:[/red] {escape(str(project_config._source_path))} is present "
            "but does not set [bold]robot.model[/bold].\n"
            "Add a robot block to simsentry.yaml (model: turtlebot3_waffle) or "
            "pass [bold]--robot[/bold] to choose the robot under test."
        )
        raise SystemExit(1)

    # --robot overrides robot.model from simsentry.yaml (CLI > config). Rebuild
    # through the model so the BYOS field validator re-runs; a bare attribute
    # assignment skips it, leaving orphaned BYOS fields on a non-custom model.
    if robot is not None:
        try:
            project_config.robot = RobotConfig(
                **{**project_config.robot.model_dump(), "model": robot}
            )
        except ValidationError as exc:
            console.print(f"[red]Invalid --robot {escape(repr(robot))}:[/red] {escape(str(exc))}")
            raise SystemExit(1) from exc

    # Merge precedence: CLI flags > config > defaults.
    # A flag still holding its default yields to simsentry.yaml; an
    # explicitly-passed flag wins (resolved via Click's parameter source).
    effective_report_dir = (
        str(project_config.report_dir) if _flag_is_default(ctx, "report_dir") else report_dir
    )

    engine_from_config = _flag_is_default(ctx, "engine")
    effective_engine = (project_config.engine if engine_from_config else engine).lower()
    if effective_engine not in _ENGINE_CHOICES:
        console.print(
            f"[red]Invalid engine {escape(repr(effective_engine))}.[/red] Valid: {', '.join(_ENGINE_CHOICES)}."
        )
        raise SystemExit(1)
    if effective_engine == "isaac":
        _require_isaac_engine()
    if engine_from_config:
        _use_robot_engine(project_config)
        if project_config.engine != effective_engine:
            effective_engine = project_config.engine
            if effective_engine == "isaac":
                _require_isaac_engine()
    _require_robot_on_engine(project_config, effective_engine)

    effective_headless = project_config.headless if _flag_is_default(ctx, "headless") else headless

    fmt = (
        project_config.report_format if _flag_is_default(ctx, "report_format") else report_format
    ).lower()
    if fmt == "junit":
        report_formats: set[str] = {JUNIT}
    elif fmt == "json":
        report_formats = {JUNIT, JSON}
    elif fmt == "all":
        report_formats = {JUNIT, JSON, HTML}
    else:
        console.print(
            f"[red]Invalid report_format {escape(repr(fmt))}.[/red] Valid: junit, json, all."
        )
        raise SystemExit(1)

    if JSON in report_formats and _get_json_reporter() is None:
        console.print(
            "[yellow]JSON evidence reports are a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    if HTML in report_formats and _get_html_reporter() is None:
        console.print(
            "[yellow]HTML evidence reports are a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    if JSON in report_formats or HTML in report_formats:
        _enforce_pro_license()

    effective_report_format = "+".join(sorted(report_formats))

    # Timeout: an explicit flag wins, including --timeout 0, which would be
    # swallowed by `or` and let config override the operator (flags > config).
    effective_timeout = project_config.timeout if _flag_is_default(ctx, "timeout") else timeout
    if effective_timeout is not None and effective_timeout < 1:
        console.print(f"[red]--timeout must be >= 1 (got {effective_timeout}).[/red]")
        raise SystemExit(1)

    # Parallelism / confidence: explicit flag wins, then config (CLI > config > 1).
    effective_parallel = project_config.parallel if _flag_is_default(ctx, "parallel") else parallel
    effective_reps = project_config.reps if _flag_is_default(ctx, "reps") else reps
    if effective_parallel < 1:
        console.print(f"[red]--parallel must be >= 1 (got {effective_parallel}).[/red]")
        raise SystemExit(1)
    if effective_reps < 1:
        console.print(f"[red]--reps must be >= 1 (got {effective_reps}).[/red]")
        raise SystemExit(1)

    gui_request = _setting_phrase(
        ctx, "headless", "--no-headless", "headless: false (simsentry.yaml)"
    )
    if effective_parallel > 1 and not effective_headless:
        parallel_setting = _setting_phrase(
            ctx,
            "parallel",
            f"--parallel {effective_parallel}",
            f"parallel: {effective_parallel} (simsentry.yaml)",
        )
        console.print(
            f"[red]{gui_request} cannot be combined with {parallel_setting}: "
            "parallel runs are headless by design (Gazebo workers render on "
            "private virtual displays; vectorized Isaac envs never open a "
            "window). Run headless, or set parallel to 1 to watch scenarios "
            "sequentially.[/red]"
        )
        raise SystemExit(1)

    # Site policy and top speed are config-only settings. They are resolved
    # once here and passed down as the authoritative values, because the
    # runner never re-reads the config.
    site_policy = _resolve_site_policy(project_config)
    top_speed, top_speed_source = _resolve_top_speed(project_config, effective_engine)

    try:
        suite_load, seed_source_paths = _resolve_seeds(suite, seed_path, tags)
    except (SeedLoadError, SchemaValidationError, SuiteCollisionError) as exc:
        console.print(f"[red]Error loading seeds:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc
    except click.UsageError:
        raise  # let Click handle its own errors
    seeds = suite_load.seeds
    left_out = suite_load.left_out
    report_path = Path(effective_report_dir)
    suite_started_at = datetime.now(timezone.utc).isoformat()
    suite_labels = list(suite) if suite else None
    left_out_results = _left_out_results(
        left_out,
        engine=effective_engine,
        robot_model=project_config.robot.model,
        suite_started_at=suite_started_at,
    )
    if left_out:
        _print_left_out(left_out)
    if not seeds and left_out:
        if dry_run:
            raise SystemExit(1)
        write_suite_run_sidecar(report_path, suite_started_at, 0.0, suites=suite_labels)
        write_left_out_results(report_path / "replays", left_out_results)
        _write_run_reports(
            left_out_results,
            report_path,
            report_formats,
            suite_started_at=suite_started_at,
            wall_elapsed=0.0,
            suites=suite_labels,
        )
        raise SystemExit(1)

    if not seeds:
        # A typo in a CI job's filter must not pass the job with nothing verified.
        selection = " ".join(
            [*(f"--suite {s}" for s in suite), *([f"--tags {tags}"] if tags else [])]
        )
        console.print(f"[red]No scenarios matched {escape(selection)}. Nothing was run.[/red]")
        raise SystemExit(1)

    table = _build_seed_table(seeds)
    output_console.print(table)
    output_console.print()

    console.print(f"  Engine        : [bold]{effective_engine}[/bold]")
    console.print(f"  Robot model   : [bold]{escape(project_config.robot.model)}[/bold]")
    if top_speed is not None:
        console.print(
            f"  Top speed     : [bold]{top_speed:.2f} m/s[/bold] "
            f"(from {escape(top_speed_source_text(str(top_speed_source)))})"
        )
    if site_policy is not None:
        console.print(
            f"  Site policy   : [bold]{escape(_describe_site_policy(site_policy))}[/bold]"
        )
    console.print(f"  Headless      : [bold]{effective_headless}[/bold]")
    console.print(f"  Report dir    : [bold]{escape(str(effective_report_dir))}[/bold]")
    console.print(f"  Report format : [bold]{effective_report_format}[/bold]")
    if effective_timeout is not None:
        console.print(
            f"  Timeout       : [bold]{effective_timeout} s[/bold] per scenario, "
            "replacing each seed's max_runtime_s"
        )
    # Gazebo only spawns the pool for >1 seed (or >1 rep); a single-seed
    # reps=1 Gazebo run executes sequentially, so don't advertise workers it
    # won't use. Isaac vectorizes even a single seed.
    if effective_parallel > 1 and (
        effective_engine == "isaac" or len(seeds) > 1 or effective_reps > 1
    ):
        unit = "seeds/stage (in-sim)" if effective_engine == "isaac" else "workers"
        console.print(f"  Parallel      : [bold]{effective_parallel} {unit}[/bold]")
    if effective_reps > 1:
        console.print(
            f"  Reps          : [bold]{effective_reps}[/bold] per scenario, the worst result counts"
        )
    console.print(f"  Dry run       : [bold]{dry_run}[/bold]")
    console.print()

    if dry_run:
        console.print(
            f"[dim]Loaded [bold]{len(seeds)}[/bold] {_scenarios(len(seeds))}. "
            "--dry-run is set, so no scenario runs.[/dim]\n"
        )
        raise SystemExit(1 if left_out else 0)

    _require_display_for_gui(ctx, effective_headless)

    if shutil.which("ros2") is None:
        console.print(
            "[bold red]ROS 2 not found on PATH.[/bold red] "
            "Source your ROS 2 installation:\n"
            "  [bold]source /opt/ros/humble/setup.bash[/bold]\n"
            "Or install SimSentry in the dev container, as the install page shows:\n"
            "  [bold]https://simsentry.io/docs/install/#in-the-dev-container[/bold]",
            soft_wrap=True,
        )
        raise SystemExit(1)

    # Suppress log collisions with the spinner in non-verbose mode.
    if verbose == 0:
        from rich.logging import RichHandler

        logging.getLogger().handlers.clear()
        logging.getLogger().addHandler(
            RichHandler(console=console, show_path=False, show_time=False)
        )

    write_left_out_results(report_path / "replays", left_out_results)
    console.print(f"[bold]Running {len(seeds)} {_scenarios(len(seeds))}…[/bold]\n")

    results: list[ScenarioResult] = []
    use_progress = verbose == 0  # spinner only when not verbose
    interrupt: KeyboardInterrupt | None = None
    wall_start = time.monotonic()
    sizings: list[CpuSizing] = []
    cpu_waits: list[SuiteCpuWait] = []
    queued_again: dict[int, ScenarioResult] = {}

    def _refresh_reports() -> None:
        """Write JUnit XML and the markdown summary so partial progress survives cancellation.

        Uses the in-memory list rather than re-scanning ``replays/`` to
        avoid picking up bundles from earlier invocations that share the
        output directory.
        """
        try:
            reported = [*results, *queued_again.values(), *left_out_results]
            write_junit_report(
                reported,
                report_path,
                timestamp=suite_started_at,
                replays_dir=report_path / "replays",
                suite_wall_time_s=time.monotonic() - wall_start,
                cpu_sizing=sizings[-1] if sizings else None,
                cpu_wait=cpu_waits[-1] if cpu_waits else None,
            )
            write_markdown_summary(
                reported,
                report_path,
                replays_dir=report_path / "replays",
                suite_wall_time_s=time.monotonic() - wall_start,
                suites=suite_labels,
                cpu_sizing=sizings[-1] if sizings else None,
                cpu_wait=cpu_waits[-1] if cpu_waits else None,
            )
        except Exception:
            logger.exception("Partial report write failed")

    def _on_rerun(idx: int, queued: ScenarioResult) -> None:
        queued_again[idx] = queued
        _refresh_reports()

    def _run_kwargs(on_result) -> dict:
        return dict(
            seeds=seeds,
            headless=effective_headless,
            parallel=effective_parallel,
            reps=effective_reps,
            timeout_override_s=effective_timeout,
            replay_dir=report_path,
            seed_yaml_paths=seed_source_paths,
            project_config=project_config,
            suite_started_at=suite_started_at,
            engine=effective_engine,
            on_result=on_result,
            suite_names=suite_labels,
            site_policy=site_policy,
            robot_top_speed_mps=top_speed,
            robot_top_speed_source=top_speed_source,
            keep_work_dir=keep_work_dir,
            on_cpu_sizing=sizings.append,
            on_cpu_wait=cpu_waits.append,
            on_rerun=_on_rerun,
        )

    ordered: list[ScenarioResult] | None = None
    try:
        end_interrupt_hold()
        if use_progress:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                TimeElapsedColumn(),
                console=console,
                transient=True,
            ) as progress:
                task = progress.add_task(
                    f"Running {len(seeds)} {_scenarios(len(seeds))}…", total=len(seeds)
                )

                def _on_result(idx: int, result: ScenarioResult) -> None:
                    queued_again.pop(idx, None)
                    results.append(result)
                    _refresh_reports()
                    progress.update(
                        task,
                        advance=1,
                        description=_result_line(len(results), len(seeds), result).plain,
                    )

                ordered = run_suite(**_run_kwargs(_on_result))
        else:

            def _on_result(idx: int, result: ScenarioResult) -> None:
                queued_again.pop(idx, None)
                results.append(result)
                _refresh_reports()
                console.print(_result_line(len(results), len(seeds), result))

            ordered = run_suite(**_run_kwargs(_on_result))
    except KeyboardInterrupt as exc:
        interrupt = exc
        kill_marked_processes()
        console.print(f"\n[yellow]Interrupted by {interrupt_signal_name(exc)}.[/yellow]")
    except ValueError as exc:
        # A pool the host cannot hold (a master port in the ephemeral range, or
        # more threads than the container's process limit) is rejected in
        # run_pool's pre-flight before any worker spawns; surface its guidance
        # cleanly instead of a raw traceback.
        console.print(f"[red]Cannot start run:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    # Seed-ordered results for the table; on interrupt keep the
    # completion-ordered partial the callback accumulated, then the
    # scenarios the interrupt ended.
    without_result: list[ScenarioResult] = []
    if ordered is not None:
        results = ordered
    elif interrupt is not None:
        results = [
            *results,
            *_unreported_results(seeds, results, report_path / "replays", suite_started_at),
        ]
        without_result = _interrupted_results(
            seeds,
            results,
            interrupt,
            output_dir=report_path,
            seed_yaml_paths=seed_source_paths,
            engine=effective_engine,
            suite_started_at=suite_started_at,
            project_config=project_config,
            site_policy=site_policy,
            robot_top_speed_mps=top_speed,
            robot_top_speed_source=top_speed_source,
        )
        results = [*results, *without_result]

    results = [*results, *left_out_results]
    wall_elapsed = time.monotonic() - wall_start

    results_table = _build_results_table(results)
    output_console.print(results_table)
    output_console.print()
    _print_result_details(results, report_path / "replays")

    _write_run_reports(
        results,
        report_path,
        report_formats,
        suite_started_at=suite_started_at,
        wall_elapsed=wall_elapsed,
        suites=suite_labels,
        interrupted=interrupt is not None,
    )
    console.print()

    passed = sum(1 for r in results if r.status == "passed")
    errored = sum(1 for r in results if r.status == "error")
    total = len(seeds) + len(left_out_results)

    if passed == total:
        console.print(f"[bold green]{passed}/{total} scenarios passed[/bold green]")
    else:
        console.print(f"[bold red]{passed}/{total} scenarios passed[/bold red]")

    ran = len(results) - len(left_out_results) - len(without_result)
    console.print(
        f"[dim]Total wall time: {format_wall_time(wall_elapsed)} for {ran} {_scenarios(ran)}[/dim]"
    )

    if errored > 0 and verbose < 2:
        console.print(
            "[dim]Tip: each scenario's replay bundle contains its log, simsentry_run.log. "
            "Run again with -vv for debug output.[/dim]"
        )

    console.print()

    if interrupt is not None:
        raise SystemExit(130)

    raise SystemExit(0 if passed == total else 1)


_CHECK = Text("✓", style="bold green")
_CROSS = Text("✗", style="bold red")
_SKIP = Text("-", style="dim")


@dataclass
class _SeedValidation:
    """Collects per-seed validation outcomes for the summary table.

    Attributes:
        path: Filesystem path of the seed file.
        seed_id: Extracted seed ID, or the filename if loading failed.
        schema_ok: ``True`` if JSON Schema validation passed.
        schema_errors: Human-readable schema error strings.
        model_ok: ``True`` if Pydantic model construction succeeded.
        model_error: Pydantic error summary, if any.
        coherence_ok: ``True`` if the pre-run coherence overlay raised no
            FAIL-severity finding (WARN findings still pass).
        coherence_findings: ``(severity, message)`` findings from the
            coherence overlay.
        coherence_error: Diagnostic when the overlay itself was
            unavailable or crashed (the seed then passes this level;
            the Coherence column renders as skipped, not passed).
        world_ok: ``True`` if SDF generation succeeded (strict only).
        world_error: Exception message from SDF generation.
        map_ok: ``True`` if map generation succeeded (strict only).
        map_error: Exception message from map generation.
        strict: Whether strict (world + map) checks were attempted.
        unreachable_gates: Speed gates and zones the robot under test is
            not expected to trip; advisory only, never part of ``passed``.
        envelope_checked: Whether the robot's outline was known, so the
            envelope check ran.
        envelope_findings: ``(severity, message)`` findings from the
            envelope check.
        envelope_ok: ``True`` when the envelope check raised no FAIL. A
            robot too wide for the seed's route fails it.
    """

    path: Path
    seed_id: str = ""
    schema_ok: bool = False
    schema_errors: list[str] = field(default_factory=list)
    model_ok: bool = False
    model_error: str = ""
    coherence_ok: bool = False
    coherence_findings: list[tuple[str, str]] = field(default_factory=list)
    coherence_error: str = ""
    world_ok: bool = False
    world_error: str = ""
    map_ok: bool = False
    map_error: str = ""
    strict: bool = False
    unreachable_gates: list[str] = field(default_factory=list)
    envelope_checked: bool = False
    envelope_findings: list[tuple[str, str]] = field(default_factory=list)
    envelope_ok: bool = True

    @property
    def passed(self) -> bool:
        """Return ``True`` if all attempted checks passed."""
        base = self.schema_ok and self.model_ok and self.coherence_ok and self.envelope_ok
        if self.strict:
            return base and self.world_ok and self.map_ok
        return base


def _collect_yaml_paths(
    suites: tuple[str, ...],
    seed: Optional[str],
) -> list[Path]:
    """Resolve CLI options to a list of YAML file paths.

    Unlike :func:`_resolve_seeds`, this function does **not** parse or
    validate the files. It only discovers them on disk. This allows
    the validate command to report parse/schema errors instead of
    aborting.

    Args:
        suites: Tuple of directory paths or builtin suite names.
        seed: Path to a single YAML seed file.

    Returns:
        Sorted list of YAML paths (sorted within each suite, then
        concatenated in the order the suites were passed).

    Raises:
        click.UsageError: If neither or both options are provided, or
            paths do not exist.
    """
    if suites and seed:
        raise click.UsageError("Provide --suite or --seed, not both.")
    if not suites and not seed:
        raise click.UsageError("Provide --suite or --seed.")

    yaml_suffixes = {".yaml", ".yml"}

    if seed:
        p = Path(seed)
        if not p.is_file():
            raise click.UsageError(f"Seed file not found: {p}")
        return [p]

    paths: list[Path] = []
    for s in suites:
        suite_dir = _resolve_suite_dir(s)
        if not suite_dir.is_dir():
            raise click.UsageError(f"Suite directory not found: {suite_dir}")
        paths.extend(
            sorted(
                p for p in suite_dir.iterdir() if p.is_file() and p.suffix.lower() in yaml_suffixes
            )
        )
    return paths


def _validate_one(
    path: Path,
    strict: bool,
    verbose: bool,
    tmp_root: Path | None = None,
    *,
    site_policy: SitePolicy | None = None,
    top_speed_mps: float | None = None,
    outline: RobotOutline | None = None,
    costmap_radius_m: float | None = None,
) -> _SeedValidation:
    """Run all validation levels for a single seed file.

    Args:
        path: Filesystem path to the YAML seed.
        strict: If ``True``, also attempt SDF and map generation.
        verbose: If ``True``, capture full error detail.
        tmp_root: Parent directory for strict-mode SDF/map artifacts.
            When ``None``, a fresh private temp directory is created.
        site_policy: The site policy the speed-gate check
            checks against. ``None`` uses the seed's own limits.
        top_speed_mps: The robot under test's commanded top speed for
            the check. ``None`` skips it.
        outline: The robot under test's plan-view outline, checked
            against each seed's route. ``None`` skips the check. A robot
            smaller than the default robot radius also has the start and
            goal clearance checked against its own planning radius.
        costmap_radius_m: The ``robot_radius`` the robot's shipped Nav2 tune
            sets, which the route check plans for. ``None`` when no shipped
            tune applies.

    Returns:
        A populated :class:`_SeedValidation`.
    """
    result = _SeedValidation(path=path, strict=strict, seed_id=path.stem)

    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
    except yaml.YAMLError as exc:
        result.schema_errors = [f"YAML parse error: {exc}"]
        return result

    if not isinstance(data, dict):
        result.schema_errors = ["Expected a YAML mapping at the top level"]
        return result

    errors = validate_seed_yaml(data)
    if errors:
        result.schema_errors = errors
        return result

    result.schema_ok = True

    try:
        seed_model = ScenarioSeed.from_raw(data)
    except Exception as exc:
        result.model_error = str(exc)
        return result

    result.model_ok = True
    result.seed_id = seed_model.id
    result.unreachable_gates = unreachable_gates(
        seed_model.gates, seed_model.layout.speed_zones, top_speed_mps, site_policy
    )

    # Pre-run coherence overlay: geometric authoring checks (poses vs
    # obstacles) plus route-based gate-liveness heuristics. FAIL
    # findings fail the seed; WARN findings are advisory. A crash in
    # the overlay must not block validation of an otherwise-valid seed.
    try:
        from simsentry.tools.visualize_seed import (
            build_layout_geometry,
            robot_envelope_warnings,
        )
        from simsentry.tools.visualize_seed import (
            validate_seed as coherence_validate_seed,
        )

        geometry = build_layout_geometry(seed_model)
        findings = coherence_validate_seed(seed_model, geometry, outline)
        envelope_findings = (
            robot_envelope_warnings(seed_model, geometry, outline, costmap_radius_m)
            if outline is not None
            else []
        )
    except Exception as exc:
        result.coherence_error = str(exc)
        result.coherence_ok = True
    else:
        result.coherence_findings = [(w.severity, w.message) for w in findings]
        result.coherence_ok = all(sev != "FAIL" for sev, _ in result.coherence_findings)
        result.envelope_checked = outline is not None
        result.envelope_findings = [(w.severity, w.message) for w in envelope_findings]
        result.envelope_ok = all(sev != "FAIL" for sev, _ in result.envelope_findings)

    if not strict:
        return result

    if tmp_root is None:
        tmp_root = Path(tempfile.mkdtemp(prefix="simsentry_validate_"))
    tmp_dir = tmp_root / result.seed_id
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        params = params_from_seed(seed_model)
        generate_sdf_file(params, tmp_dir / "world.sdf")
        result.world_ok = True
    except Exception as exc:
        result.world_error = str(exc) if not verbose else repr(exc)
        # If SDF fails, skip map generation entirely.
        result.map_error = "Skipped (SDF generation failed)"
        return result

    try:
        generate_map(params, output_dir=tmp_dir, name_prefix="validate_map")
        result.map_ok = True
    except Exception as exc:
        result.map_error = str(exc) if not verbose else repr(exc)

    return result


def _build_validation_table(
    results: list[_SeedValidation],
    strict: bool,
) -> Table:
    """Build a Rich table summarizing validation results.

    Args:
        results: Per-seed validation outcomes.
        strict: Whether strict columns should be shown.

    Returns:
        A :class:`rich.table.Table` ready for printing.
    """
    table = Table(
        title="Validation Results",
        title_style="bold cyan",
        show_lines=False,
        pad_edge=True,
        expand=False,
    )
    table.add_column("#", style="dim", justify="right", width=4)
    _add_seed_id_column(table, [v.seed_id for v in results])
    table.add_column("Schema", justify="center")
    table.add_column("Model", justify="center")
    table.add_column("Coherence", justify="center")
    envelope_checked = any(v.envelope_checked for v in results)
    if envelope_checked:
        table.add_column("Envelope", justify="center")
    if strict:
        table.add_column("World", justify="center")
        table.add_column("Map", justify="center")
    table.add_column("Status", justify="center")

    for idx, v in enumerate(results, start=1):
        schema_icon = _CHECK if v.schema_ok else _CROSS
        model_icon = _CHECK if v.model_ok else (_SKIP if not v.schema_ok else _CROSS)
        if not v.model_ok or v.coherence_error:
            coherence_icon: str | Text = _SKIP
        elif not v.coherence_ok:
            coherence_icon = _CROSS
        elif v.coherence_findings:
            coherence_icon = Text("warn", style="yellow")
        else:
            coherence_icon = _CHECK
        status = Text("PASS", style="bold green") if v.passed else Text("FAIL", style="bold red")

        row: list[str | Text] = [
            str(idx),
            escape(v.seed_id),
            schema_icon,
            model_icon,
            coherence_icon,
        ]

        if envelope_checked:
            if not v.envelope_checked:
                row.append(_SKIP)
            elif not v.envelope_ok:
                row.append(_CROSS)
            elif v.envelope_findings:
                row.append(Text("warn", style="yellow"))
            else:
                row.append(_CHECK)

        if strict:
            if not v.model_ok:
                row.append(_SKIP)
                row.append(_SKIP)
            else:
                row.append(_CHECK if v.world_ok else _CROSS)
                row.append(_CHECK if v.map_ok else _CROSS)

        row.append(status)
        table.add_row(*row)

    return table


def _print_error_details(
    results: list[_SeedValidation],
    verbose: bool,
) -> None:
    """Print per-seed error details below the summary table.

    In normal mode, shows the first 3 schema errors and a one-line
    summary for model/world/map failures. In verbose mode (``-v``),
    shows all schema errors and full error messages.

    Args:
        results: Per-seed validation outcomes.
        verbose: Whether to show extended detail.
    """
    failed = [v for v in results if not v.passed]
    if not failed:
        return

    console.print()
    console.print("[bold]Error details:[/bold]")

    for v in failed:
        console.print(f"\n  [bold red]{escape(v.seed_id)}[/bold red] ({escape(v.path.name)})")

        if v.schema_errors:
            limit = None if verbose else 3
            shown = v.schema_errors[:limit]
            for err in shown:
                console.print(f"    [dim]schema:[/dim] {escape(str(err))}")
            remaining = len(v.schema_errors) - len(shown)
            if remaining > 0:
                console.print(f"    [dim]… and {remaining} more (use -v to see all)[/dim]")

        if v.model_error:
            console.print(f"    [dim]model:[/dim]  {escape(str(v.model_error))}")

        for severity, message in v.coherence_findings:
            style = "red" if severity == "FAIL" else "yellow"
            console.print(
                f"    [dim]coherence:[/dim] [{style}]\\[{severity}][/{style}] {escape(message)}"
            )
        if v.coherence_error:
            console.print(
                f"    [dim]coherence:[/dim] checks unavailable: {escape(str(v.coherence_error))}"
            )

        for severity, message in v.envelope_findings:
            style = "red" if severity == "FAIL" else "yellow"
            console.print(
                f"    [dim]robot:[/dim]  [{style}]\\[{severity}][/{style}] {escape(message)}"
            )

        if v.world_error and v.strict:
            console.print(f"    [dim]world:[/dim]  {escape(str(v.world_error))}")

        if v.map_error and v.map_error != "Skipped (SDF generation failed)" and v.strict:
            console.print(f"    [dim]map:[/dim]    {escape(str(v.map_error))}")


def _print_coherence_warnings(results: list[_SeedValidation]) -> None:
    """Print advisory coherence findings for seeds that still passed.

    Failed seeds print their findings in the error-details section; this
    keeps pass-with-WARN findings and an unavailable overlay from
    disappearing silently.

    Args:
        results: Per-seed validation outcomes.
    """
    flagged = [v for v in results if v.passed and (v.coherence_findings or v.coherence_error)]
    if not flagged:
        return

    console.print()
    console.print("[bold]Coherence warnings (advisory):[/bold]")
    for v in flagged:
        console.print(f"\n  [bold yellow]{escape(v.seed_id)}[/bold yellow] ({escape(v.path.name)})")
        for severity, message in v.coherence_findings:
            console.print(f"    [yellow]\\[{severity}][/yellow] {escape(message)}")
        if v.coherence_error:
            console.print(f"    coherence checks unavailable: {escape(str(v.coherence_error))}")


def _print_unreachable_gates(
    results: list[_SeedValidation],
    robot_model: str,
    top_speed: float | None,
    top_speed_source: str | None,
) -> None:
    """Print which speed gates and zones the robot under test is not expected to trip.

    Advisory only: such a gate never fails validation or changes the exit
    code.

    Args:
        results: Per-seed validation outcomes.
        robot_model: The robot under test.
        top_speed: The robot's commanded top speed, or ``None`` when unknown.
        top_speed_source: Where the top speed came from.
    """
    console.print()
    if top_speed is None:
        console.print(
            f"[bold]Speed gates:[/bold] top speed unknown for "
            f"[bold]{escape(robot_model)}[/bold]; set robot.top_speed_mps in simsentry.yaml "
            "to see which speed gates it can trip."
        )
        return
    console.print(
        f"[bold]Speed gates[/bold] ({escape(robot_model)}, top speed {top_speed:.2f} m/s "
        f"from {escape(top_speed_source_text(str(top_speed_source)))}):"
    )
    flagged = [v for v in results if v.unreachable_gates]
    if not flagged:
        console.print("  Every speed gate and zone can trip on this robot.")
        return
    for v in flagged:
        console.print(f"\n  [bold yellow]{escape(v.seed_id)}[/bold yellow] ({escape(v.path.name)})")
        for entry in v.unreachable_gates:
            console.print(
                f"    [dim]\\[NOTE][/dim] not expected to trip on {escape(robot_model)}: "
                f"{escape(str(entry))}."
            )


def _print_robot_envelope(
    results: list[_SeedValidation],
    robot_model: str,
    outline: RobotOutline | None,
    costmap_radius_m: float | None,
) -> None:
    """Print which seeds the robot under test is too wide to drive.

    Args:
        results: Per-seed validation outcomes.
        robot_model: The robot under test.
        outline: The robot's plan-view outline, or ``None`` when unknown.
        costmap_radius_m: The ``robot_radius`` the robot's shipped Nav2 tune
            sets, or ``None`` when no shipped tune applies.
    """
    console.print()
    if outline is None:
        console.print(
            f"[bold]Robot envelope:[/bold] outline unknown for "
            f"[bold]{escape(robot_model)}[/bold]; set robot.footprint in simsentry.yaml "
            "to see which seeds it fits."
        )
        return
    length, width = outline.extent_m()
    bounding_m = outline.bounding_radius_m()
    radius = envelope_planning_radius_m(bounding_m, costmap_radius_m)
    source = (
        f" from its {costmap_radius_m:.2f} m costmap robot_radius"
        if costmap_radius_m is not None and radius > planning_radius_m(bounding_m)
        else ""
    )
    console.print(
        f"[bold]Robot envelope[/bold] ({escape(robot_model)}, {length:.2f} x {width:.2f} m body, "
        f"{radius:.2f} m planning radius{source}):"
    )
    too_wide = [v for v in results if not v.envelope_ok]
    if too_wide:
        names = ", ".join(v.seed_id for v in too_wide)
        console.print(f"  [red]too wide for {len(too_wide)} seed(s):[/red] {names}")
    flagged = [v for v in results if v.passed and v.envelope_findings]
    if not flagged and not too_wide:
        console.print("  this robot fits every seed's route")
        return
    for v in flagged:
        console.print(f"\n  [bold yellow]{escape(v.seed_id)}[/bold yellow] ({escape(v.path.name)})")
        for severity, message in v.envelope_findings:
            console.print(f"    [yellow]\\[{severity}][/yellow] {escape(message)}")


_CONTRACT_LABELS: dict[str, tuple[str, str]] = {
    "error": ("FAIL", "red"),
    "warning": ("WARN", "yellow"),
    "info": ("INFO", "cyan"),
}


def _print_usd_contract(report: UsdContractReport | None) -> None:
    """Print the USD contract check for a custom Isaac robot.

    Args:
        report: The check's report, or ``None`` when the config names no
            Isaac USD, in which case nothing is printed.
    """
    if report is None:
        return
    console.print()
    console.print(f"[bold]USD contract[/bold] ({escape(str(report.usd_ref))}):")
    for finding in report.findings:
        label, style = _CONTRACT_LABELS[finding.level]
        console.print(f"  [{style}]\\[{label}][/{style}] [bold]{finding.check}[/bold]")
        console.print(f"      {finding.message}", markup=False, highlight=False)
    console.print("  [dim]advisory only; the contract check never fails a seed[/dim]")


def _print_nav2_frames(report: Nav2FrameReport | None) -> None:
    """Print the Nav2 base frame check for an Isaac project.

    Args:
        report: The check's report, or ``None`` when it did not run, in
            which case nothing is printed.
    """
    if report is None or not report.findings:
        return
    console.print()
    console.print(f"[bold]Nav2 frames[/bold] ({escape(str(report.params_path))}):")
    for finding in report.findings:
        label, style = _CONTRACT_LABELS[finding.level]
        console.print(f"  [{style}]\\[{label}][/{style}] [bold]{finding.check}[/bold]")
        console.print(f"      {finding.message}", markup=False, highlight=False)
    console.print("  [dim]advisory only; the frame check never fails a seed[/dim]")


@main.command(
    epilog="""\b
Examples:
  simsentry validate --suite starter
  simsentry validate --suite starter --suite ./my_seeds
  simsentry validate --seed ./my_seeds/narrow_aisle.yaml --strict -v
  simsentry validate --suite starter --robot carter
""",
)
@click.option(
    "--suite",
    type=click.Path(),
    multiple=True,
    help='Directory of YAML seeds or a named suite ("starter" or "limits"; "pro" and "pro-limits" require simsentry-pro). May be passed multiple times.',
)
@click.option(
    "--seed",
    "seed_path",
    type=click.Path(),
    default=None,
    help="Path to a single YAML seed file (alternative to --suite).",
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Also attempt SDF world and map generation (slower).",
)
@click.option(
    "--robot",
    "robot",
    type=str,
    default=None,
    help=(
        "Robot to check the seeds against (e.g. turtlebot3_waffle, carter, "
        "custom). Overrides simsentry.yaml's robot.model. It lists the speed "
        "gates and zones this robot is not expected to trip and the seeds it "
        "cannot drive at its planning radius. It never changes a seed."
    ),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help=(
        "Increase verbosity (-v shows every error in full). The log level is warning by "
        "default, info with -v and debug with -vv."
    ),
)
def validate(
    suite: tuple[str, ...],
    seed_path: Optional[str],
    strict: bool,
    robot: Optional[str],
    config_path: Optional[str],
    verbose: int,
) -> None:
    """Validate scenario seed files without running simulations.

    Performs up to five levels of checking for each seed:

    1. Schema: YAML parse + JSON Schema validation.
    2. Model: Pydantic model construction.
    3. Coherence: geometric authoring checks plus route-based
       gate-liveness heuristics (FAIL findings fail the seed, WARN
       findings are advisory).
    4. Envelope: whether the robot under test fits the seed's route
       at its planning radius (only when its outline is known). A robot too
       wide to reach the goal fails the seed. A route that leaves the seed's
       intended corridor at this robot's radius gets a warning.
    5. World and Map: SDF world and map generation (``--strict`` only).

    Two notes follow the table, both about the robot under test
    (``--robot`` > ``simsentry.yaml`` ``robot.model``). The first lists the
    speed gates and zones it is not expected to trip under the config's site
    policy, and is advisory only. The second lists the seeds it cannot
    drive at its planning radius. Both use the engine in ``simsentry.yaml``,
    or the robot's own engine when it runs on one engine only.

    A custom robot described by an Isaac USD (``robot.isaac_usd_path``)
    gets a third note, the USD contract check: the asset is read for the
    articulation root, the chassis prim named by ``robot.base_frame``, the
    ``/cmd_vel``, ``/odom``, ``/tf`` and lidar nodes the Isaac path uses,
    and the links ``robot.contact_exclude_links`` names, each finding
    under a check id. On ``engine: isaac`` the outline is measured from
    the asset, and a fourth note follows it: every ``base_frame_id`` and
    ``robot_base_frame`` in the Nav2 params file is compared against
    ``robot.base_frame``, and a mismatch warns under ``nav2-base-frame``.
    Both notes are advisory, and the contract check needs
    ``simsentry-pro`` with the ``pxr`` bindings importable.

    Exit code 0 when every seed passes. Exit code 1 when:

    \b
    - any seed fails
    - two seeds share an id
    - no YAML file is found
    - the robot model is not a known profile
    - the robot's outline needs a collision mesh SimSentry cannot read
    """
    _configure_logging(verbose)
    console.print(f"[bold cyan]{BANNER}[/bold cyan]\n")

    project_config = _load_project_config(config_path)
    if robot is not None:
        try:
            project_config.robot = RobotConfig(
                **{**project_config.robot.model_dump(), "model": robot}
            )
        except ValidationError as exc:
            console.print(f"[red]Invalid --robot {escape(repr(robot))}:[/red] {escape(str(exc))}")
            raise SystemExit(1) from exc
    if project_config.robot.model != "custom":
        try:
            resolve_robot_profile(project_config.robot.model)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            raise SystemExit(1) from exc
    _use_robot_engine(project_config)
    site_policy = _resolve_site_policy(project_config)
    top_speed, top_speed_source = _resolve_top_speed(project_config, project_config.engine)
    costmap_radius = _resolve_costmap_radius(project_config, project_config.engine)
    usd_contract = inspect_usd_contract(project_config)
    nav2_frames = inspect_nav2_frames(project_config)
    try:
        outline = resolve_robot_outline(
            project_config,
            usd_outline=usd_contract.outline if usd_contract is not None else None,
        )
    except UnreadableMeshError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise SystemExit(1) from exc

    paths = _collect_yaml_paths(suite, seed_path)

    if not paths:
        # A wrong folder in a CI job must not pass the job with nothing validated.
        selection = " ".join(f"--suite {s}" for s in suite)
        console.print(
            f"[red]No YAML files found in {escape(selection)}. Nothing was validated.[/red]"
        )
        raise SystemExit(1)

    is_verbose = verbose >= 1

    console.print(
        f"  Validating [bold]{len(paths)}[/bold] seed {'file' if len(paths) == 1 else 'files'}"
        f"{' [dim](strict mode)[/dim]' if strict else ''}\n"
    )

    results: list[_SeedValidation] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="simsentry_validate_")) if strict else None

    if len(paths) >= 2 and not is_verbose:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task = progress.add_task("Validating…", total=len(paths))
            for p in paths:
                progress.update(task, description=f"Validating {p.name}")
                results.append(
                    _validate_one(
                        p,
                        strict=strict,
                        verbose=is_verbose,
                        tmp_root=tmp_root,
                        site_policy=site_policy,
                        top_speed_mps=top_speed,
                        outline=outline,
                        costmap_radius_m=costmap_radius,
                    )
                )
                progress.advance(task)
    else:
        for p in paths:
            results.append(
                _validate_one(
                    p,
                    strict=strict,
                    verbose=is_verbose,
                    tmp_root=tmp_root,
                    site_policy=site_policy,
                    top_speed_mps=top_speed,
                    outline=outline,
                    costmap_radius_m=costmap_radius,
                )
            )

    table = _build_validation_table(results, strict=strict)
    output_console.print(table)

    _print_error_details(results, verbose=is_verbose)
    _print_coherence_warnings(results)
    _print_unreachable_gates(results, project_config.robot.model, top_speed, top_speed_source)
    _print_robot_envelope(results, project_config.robot.model, outline, costmap_radius)
    _print_usd_contract(usd_contract)
    _print_nav2_frames(nav2_frames)

    if tmp_root is not None and tmp_root.exists():
        try:
            shutil.rmtree(tmp_root)
        except OSError as exc:
            logger.debug("Failed to clean up %s: %s", tmp_root, exc)

    # `simsentry run` makes the same check at load, so a set that passes here also loads there.
    collision: SuiteCollisionError | None = None
    try:
        check_unique_seed_ids((r.seed_id, r.path.parent) for r in results if r.model_ok)
    except SuiteCollisionError as exc:
        collision = exc

    passed = sum(1 for r in results if r.passed)
    total = len(results)
    all_valid = passed == total and collision is None
    console.print()

    if all_valid:
        console.print(f"[bold green]{passed}/{total} seeds valid[/bold green]\n")
    else:
        console.print(f"[bold red]{passed}/{total} seeds valid[/bold red]")
        if collision is not None:
            console.print(f"[red]Error loading seeds:[/red] {escape(str(collision))}")
        console.print()

    raise SystemExit(0 if all_valid else 1)


_DOCTOR_LEVEL_STYLES: dict[str, str] = {
    "error": "bold red",
    "warning": "yellow",
    "info": "cyan",
}


@main.command(
    epilog="""\b
Examples:
  simsentry doctor
  simsentry doctor --config ./simsentry.yaml
""",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase verbosity (-v info, -vv debug). The default log level is warning.",
)
def doctor(config_path: Optional[str], verbose: int) -> None:
    """Statically lint the project's custom robot configuration.

    Cross-checks the custom robot's URDF (drive plugin, lidar, frame
    links) and the navigation.nav2_params file named in simsentry.yaml
    for integration problems that otherwise surface only mid-run. A
    custom Isaac robot's USD (robot.isaac_usd_path) is checked against
    the contract the Isaac path reads, each finding under a usd- check id.
    On the Isaac engine the params file's base frames are compared
    against robot.base_frame (nav2-base-frame). The engine is the one in
    simsentry.yaml, or the robot's own engine when it runs on one engine
    only.

    Advisory only; findings never gate a run. Exit code 0 whenever
    the lint ran, regardless of findings; 1 when no simsentry.yaml is
    found or it cannot be loaded.
    """
    _configure_logging(verbose)
    console.print(f"[bold cyan]{BANNER}[/bold cyan]\n")

    project_config = _load_project_config(config_path)
    if not project_config.has_config_source():
        console.print(
            "[red]No simsentry.yaml found.[/red] doctor lints the project "
            "config, run from the project directory or pass --config."
        )
        raise SystemExit(1)

    _use_robot_engine(project_config)
    report = run_doctor(project_config)

    if report.urdf_path is not None:
        console.print(f"  URDF        : [bold]{escape(str(report.urdf_path))}[/bold]")
    if report.nav2_params_path is not None:
        console.print(f"  Nav2 params : [bold]{escape(str(report.nav2_params_path))}[/bold]")
    if report.usd_path is not None:
        console.print(f"  Isaac USD   : [bold]{escape(str(report.usd_path))}[/bold]")
    console.print()

    for finding in report.findings:
        style = _DOCTOR_LEVEL_STYLES[finding.level]
        output_console.print(f"[{style}]{finding.level:<7}[/{style}] [bold]{finding.check}[/bold]")
        output_console.print(f"    {finding.message}", markup=False, highlight=False)
        output_console.print()

    if not report.findings:
        console.print("[bold green]No findings.[/bold green]\n")
    else:
        console.print(
            f"[bold]{report.count_level('error')} error(s), "
            f"{report.count_level('warning')} warning(s), "
            f"{report.count_level('info')} info[/bold] "
            "(advisory only; doctor never gates a run).\n"
        )
    raise SystemExit(0)


@main.command(
    epilog="""\b
Examples:
  simsentry replay --list --report ./output
  simsentry replay --seed narrow_aisle_001 --report ./output
  simsentry replay --bundle ./output/replays/narrow_aisle_001
""",
)
@click.option(
    "--bundle",
    type=click.Path(exists=True),
    default=None,
    help="Path to a specific replay bundle directory.",
)
@click.option(
    "--seed",
    "seed_id",
    type=str,
    default=None,
    help="Seed ID to replay. The command reads the bundle from `replays/<seed_id>/` in the `--report` directory.",
)
@click.option(
    "--list",
    "list_bundles",
    is_flag=True,
    default=False,
    help="List available replay bundles.",
)
@click.option(
    "--report",
    "report_dir",
    type=click.Path(),
    default="./output",
    show_default=True,
    help="Output directory containing replay bundles.",
)
@click.option(
    "--engine",
    type=click.Choice(_ENGINE_CHOICES, case_sensitive=False),
    default=None,
    help=(
        'Engine to replay on ("isaac" requires simsentry-pro). Defaults to the engine '
        "recorded in the bundle."
    ),
)
@click.option(
    "--robot",
    "robot",
    type=str,
    default=None,
    help=(
        "Robot under test for the replay (e.g. turtlebot3_waffle, "
        "turtlebot3_burger, custom). Defaults to the robot recorded in "
        "the bundle, then simsentry.yaml's robot.model."
    ),
)
@click.option(
    "--headless/--no-headless",
    default=True,
    show_default=True,
    help=(
        "Run the replay without a GUI (default). --no-headless opens the "
        "simulator window (gzclient on Gazebo, the Isaac Sim window on "
        "Isaac) and needs a local X display."
    ),
)
@click.option(
    "--timeout",
    type=int,
    default=None,
    help="Override max_runtime_s for the replayed scenario (seconds).",
)
@click.option(
    "--keep-work-dir",
    is_flag=True,
    default=False,
    help=(
        "Keep the run's work directory under the system temp directory. It "
        "contains the logs and streams the replay bundles are copied from. Without "
        "this flag the directory is removed when the run ends, unless a bundle "
        "could not be saved."
    ),
)
@click.option(
    "-v",
    "--verbose",
    count=True,
    help="Increase verbosity (-v info, -vv debug). The default log level is warning.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
@click.pass_context
def replay(
    ctx: click.Context,
    bundle: Optional[str],
    seed_id: Optional[str],
    list_bundles: bool,
    report_dir: str,
    engine: Optional[str],
    robot: Optional[str],
    headless: bool,
    timeout: Optional[int],
    keep_work_dir: bool,
    verbose: int,
    config_path: Optional[str],
) -> None:
    """Replay a scenario from a saved replay bundle.

    Re-runs a scenario using the original seed file stored in the
    bundle. The replay is a fresh execution: the world and map are
    regenerated from the seed. A stack that varies by its own design,
    such as a controller that samples trajectories without a fixed seed,
    can reach a different verdict. ``run --reps N`` measures how much
    it varies.

    The replayed bundle is read-only input: the fresh bundle is written
    to ``<report-dir>/replay_runs/replays/<seed_id>/``. The exception is
    replaying a bundle that is already at that path. When replaying
    such a bundle, the re-run overwrites the previous replay result in place.

    Use ``--list`` to discover available bundles, ``--bundle`` to point
    at a specific bundle directory, or ``--seed <id>`` to look up a
    bundle by seed ID under the report directory (``--report``).
    """
    _configure_logging(verbose)
    mark_run_processes()
    install_interrupt_handlers(hold=True)
    console.print(f"[bold cyan]{BANNER}[/bold cyan]\n")

    project_config = _load_project_config(config_path)

    # Merge precedence: CLI flags > config > defaults.
    effective_report_dir = (
        str(project_config.report_dir) if _flag_is_default(ctx, "report_dir") else report_dir
    )
    effective_headless = project_config.headless if _flag_is_default(ctx, "headless") else headless
    # Timeout: an explicit flag wins (including --timeout 0), then config.
    effective_timeout = project_config.timeout if _flag_is_default(ctx, "timeout") else timeout
    if effective_timeout is not None and effective_timeout < 1:
        console.print(f"[red]--timeout must be >= 1 (got {effective_timeout}).[/red]")
        raise SystemExit(1)

    if list_bundles:
        bundles = list_replay_bundles(Path(effective_report_dir))
        if not bundles:
            console.print(
                f"[yellow]No replay bundles found in {escape(str(effective_report_dir))}/replays/[/yellow]"
            )
            raise SystemExit(0)

        table = Table(
            title="Replay Bundles",
            title_style="bold cyan",
            show_lines=False,
            pad_edge=True,
            expand=False,
        )
        table.add_column("#", style="dim", justify="right", width=4)
        _add_seed_id_column(table, [b.metadata.seed_id for b in bundles])
        table.add_column("Status")
        table.add_column("Timestamp")
        table.add_column("Path", style="dim")

        for idx, b in enumerate(bundles, start=1):
            style = _status_style(b.metadata.status)
            table.add_row(
                str(idx),
                escape(b.metadata.seed_id),
                Text(b.metadata.status.upper(), style=style),
                escape(b.metadata.timestamp),
                escape(str(b.bundle_path)),
            )

        output_console.print(table)
        raise SystemExit(0)

    if bundle:
        bundle_path = Path(bundle)
    elif seed_id:
        # The id becomes a path component under replays/; a non-conforming
        # value must fail here, not resolve to an arbitrary location.
        pattern = seed_id_pattern()
        if not pattern.fullmatch(seed_id):
            console.print(
                f"[red]Invalid seed id {escape(repr(seed_id))}[/red] (expected pattern {escape(pattern.pattern)})."
            )
            raise SystemExit(1)
        bundle_path = Path(effective_report_dir) / "replays" / seed_id
    else:
        raise click.UsageError("Provide --bundle, --seed <id>, or --list.")

    try:
        bundle_data = load_replay_bundle(bundle_path)
    except (FileNotFoundError, BundleReadError) as exc:
        console.print(f"[red]Error:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    seed_yaml = bundle_data.seed_path

    # Replay engine: CLI flag wins, else the bundle's recorded engine.
    recorded_engine = bundle_data.result.engine
    effective_engine = (engine or recorded_engine).lower()
    if effective_engine == "isaac":
        _require_isaac_engine()

    # Robot under test: flag > bundle > config > default.
    # Replaying the wrong robot silently re-verifies the wrong geometry, so
    # the bundle's recorded robot wins over the local config.
    recorded_robot = bundle_data.result.robot_model or bundle_data.metadata.robot_model
    if robot is not None:
        effective_robot, robot_source = robot, "from --robot"
    elif recorded_robot:
        effective_robot, robot_source = recorded_robot, "from the bundle"
    elif "model" in project_config.robot.model_fields_set:
        effective_robot, robot_source = None, "from simsentry.yaml"
    else:
        effective_robot, robot_source = None, "the default"
    if effective_robot is not None:
        # Rebuild through the model so the BYOS field validator re-runs;
        # bare attribute assignment skips it.
        try:
            project_config.robot = RobotConfig(
                **{**project_config.robot.model_dump(), "model": effective_robot}
            )
        except ValidationError as exc:
            console.print(
                f"[red]Invalid robot {escape(repr(effective_robot))} ({robot_source}):[/red] {escape(str(exc))}"
            )
            raise SystemExit(1) from exc

    console.print(f"  Bundle   : [bold]{escape(str(bundle_path))}[/bold]")
    console.print(f"  Seed     : [bold]{escape(bundle_data.metadata.seed_id)}[/bold]")
    recorded_robot_text = f"robot {recorded_robot}" if recorded_robot else "robot not recorded"
    console.print(
        f"  Recorded : {escape(bundle_data.metadata.status)}, "
        f"engine {escape(recorded_engine)}, {escape(recorded_robot_text)}"
    )
    console.print(
        f"  Replay   : [bold]engine {effective_engine}, "
        f"robot {escape(project_config.robot.model)}[/bold] ({robot_source})"
    )
    # The current config's site policy and top speed apply to the replay,
    # the same way --robot does. A replay re-verifies against the policy
    # the config holds now, not the one the bundle recorded.
    site_policy = _resolve_site_policy(project_config)
    top_speed, top_speed_source = _resolve_top_speed(project_config, effective_engine)
    policy_parts: list[str] = []
    if top_speed is not None:
        policy_parts.append(
            f"top speed {top_speed:.2f} m/s (from {top_speed_source_text(str(top_speed_source))})"
        )
    if site_policy is not None:
        policy_parts.append(f"site policy {_describe_site_policy(site_policy)}")
    if policy_parts:
        console.print(f"  Policy   : [bold]{escape('; '.join(policy_parts))}[/bold]")
    console.print()

    try:
        loaded_seed = load_seed(seed_yaml)
    except (SeedLoadError, SchemaValidationError) as exc:
        console.print(f"[red]Error loading seed from bundle:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    _require_display_for_gui(ctx, effective_headless)

    console.print(f"[bold]Replaying scenario '{loaded_seed.id}'…[/bold]\n")

    # The fresh bundle is written under replay_runs/ so the replayed bundle
    # (often the only copy of a CI failure's evidence) is not overwritten
    # by its own re-run, and the run's reports keep describing the run.
    replay_runs_dir = Path(effective_report_dir) / REPLAY_RUNS_DIR
    fresh = replay_runs_dir / "replays" / loaded_seed.id

    started = False
    try:
        end_interrupt_hold()
        started = True
        results = run_suite(
            seeds=[loaded_seed],
            headless=effective_headless,
            parallel=1,
            timeout_override_s=effective_timeout,
            replay_dir=replay_runs_dir,
            seed_yaml_paths={loaded_seed.id: seed_yaml},
            project_config=project_config,
            engine=effective_engine,
            site_policy=site_policy,
            robot_top_speed_mps=top_speed,
            robot_top_speed_source=top_speed_source,
            keep_work_dir=keep_work_dir,
        )
    except KeyboardInterrupt as exc:
        kill_marked_processes()
        if started:
            console.print(
                f"\n[yellow]Interrupted by {interrupt_signal_name(exc)}.[/yellow] "
                f"The replay's bundle is [bold]{escape(str(fresh))}[/bold].\n"
            )
        else:
            console.print(
                f"\n[yellow]Interrupted by {interrupt_signal_name(exc)} before the replay started.[/yellow]\n"
            )
        raise SystemExit(130) from None

    results_table = _build_results_table(results)
    output_console.print(results_table)
    output_console.print()
    # No replay hint: the fresh bundle's location is printed just below.
    _print_result_details(results, replays_dir=None)

    if fresh.resolve() == bundle_path.resolve():
        # Replaying a replay-run bundle with the report dir set to its own
        # root: source and destination coincide and the re-run wins the slot.
        console.print(
            f"  Source bundle [dim]{escape(str(bundle_path))}[/dim] was overwritten in place "
            "by the fresh result.\n"
        )
    else:
        console.print(
            f"  Source bundle [dim]{escape(str(bundle_path))}[/dim] is unchanged; "
            f"fresh result saved to [bold]{escape(str(fresh))}[/bold].\n"
        )

    passed = sum(1 for r in results if r.status == "passed")
    total = len(results)

    if passed == total:
        console.print(f"[bold green]{passed}/{total} scenarios passed[/bold green]\n")
    else:
        console.print(f"[bold red]{passed}/{total} scenarios passed[/bold red]\n")

    raise SystemExit(0 if passed == total else 1)


@main.command(
    epilog="""\b
Examples:
  simsentry generate --taxonomy warehouse_nav --count 20 --output-dir scenarios/generated/
  simsentry generate --taxonomy warehouse_nav --count 5 --output-dir /tmp/smoke --rng-seed 42
  simsentry generate --taxonomy warehouse_nav --count 5 --output-dir ./out --robot turtlebot3_burger
  simsentry generate --taxonomy warehouse_nav --count 5 --output-dir ./out --robot-envelope-m 1.0
""",
)
@click.option(
    "--taxonomy",
    type=click.Choice(["warehouse_nav"], case_sensitive=False),
    required=True,
    help="Taxonomy to draw from.",
)
@click.option(
    "--count",
    type=int,
    default=1,
    show_default=True,
    help="Number of seeds to generate (>= 1).",
)
@click.option(
    "--output-dir",
    type=click.Path(),
    required=True,
    help="Destination directory for generated YAML seeds.",
)
@click.option(
    "--seed-prefix",
    type=str,
    default="wh_nav_gen",
    show_default=True,
    help="Prefix for generated seed ids (e.g. 'wh_nav_gen' -> 'wh_nav_gen_001').",
)
@click.option(
    "--rng-seed",
    type=int,
    default=None,
    help="Optional integer seed for the random number generator (enables determinism).",
)
@click.option(
    "--robot",
    "robot",
    type=str,
    default=None,
    help=(
        "Robot to check the generated speed gates against (e.g. turtlebot3_waffle, "
        "carter, custom). Overrides simsentry.yaml's robot.model. It lists the "
        "speed gates and zones this robot is not expected to trip. It never "
        "changes a seed."
    ),
)
@click.option(
    "--robot-envelope-m",
    "robot_envelope_m",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help=(
        "Diameter, in meters, of the robot class the seeds are generated for: "
        "every robot whose outline fits in a circle of this diameter. Unlike "
        "--robot this changes what is drawn. Placement gaps, margins and the "
        "route check all scale with it. Defaults to the taxonomy's own value."
    ),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
def generate(
    taxonomy: str,
    count: int,
    output_dir: str,
    seed_prefix: str,
    rng_seed: Optional[int],
    robot: Optional[str],
    robot_envelope_m: Optional[float],
    config_path: Optional[str],
) -> None:
    """Generate scenario seeds from a taxonomy (Pro only).

    Writes each generated seed as a YAML file into ``--output-dir``.
    Identical in shape to the shipped starter-pack seeds; validate
    with ``simsentry validate --suite <output-dir> --strict``.

    Seeds are drawn for a robot class, not one robot: every robot whose
    outline fits in a circle of the envelope's diameter. Placement gaps
    and margins are measured against that circle. The start and goal
    clearances, the detour each placed piece must leave and the route
    check use the class's planning radius. That radius is the circle's,
    or the wider one a shipped Nav2 tune sets for a built-in robot inside
    the class. Each file's header records the class it was drawn for and
    the largest robot that fits its layout.

    Speed gates and zones use the pack's site policy: absolute limits
    that the ``site:`` block of ``simsentry.yaml`` replaces at run time.
    Every moving actor is triggered by the robot's progress. The robot
    under test (``--robot`` > ``simsentry.yaml`` ``robot.model``) never
    changes a seed. It only sets the note in each file's header, which
    lists the speed gates and zones it is not expected to trip. That note is
    measured against the ``site:`` block when the config sets one, so it
    matches what ``simsentry run`` reports under the same config. It uses
    the engine in ``simsentry.yaml``, or the robot's own engine when it
    runs on one engine only.
    """
    gen = _get_scenario_generator()
    if gen is None:
        console.print(
            "[yellow]Scenario generation is a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)

    if count < 1:
        console.print(f"[red]--count must be >= 1, got {count}[/red]")
        raise SystemExit(1)

    envelope_max_m = _get_robot_envelope_max_m()
    if (
        robot_envelope_m is not None
        and envelope_max_m is not None
        and robot_envelope_m > envelope_max_m
    ):
        console.print(
            f"[red]--robot-envelope-m must be at most {envelope_max_m:.2f} m to fit the "
            f"narrowest aisle, got {robot_envelope_m:g}.[/red]",
            soft_wrap=True,
        )
        raise SystemExit(1)

    if robot_envelope_m is not None:
        console.print(
            f"[bold]Robot envelope:[/bold] seeds are drawn for robots whose "
            f"outline fits in a {robot_envelope_m:.2f} m circle.\n"
        )

    project_config = _load_project_config(config_path)
    if robot is not None:
        try:
            project_config.robot = RobotConfig(
                **{**project_config.robot.model_dump(), "model": robot}
            )
        except ValidationError as exc:
            console.print(f"[red]Invalid --robot {escape(repr(robot))}:[/red] {escape(str(exc))}")
            raise SystemExit(1) from exc
    robot_model = project_config.robot.model
    _use_robot_engine(project_config)
    top_speed, top_speed_source = _resolve_top_speed(project_config, project_config.engine)
    site_policy = _resolve_site_policy(project_config)
    if site_policy is not None:
        console.print(
            f"[bold]Site policy:[/bold] {escape(_describe_site_policy(site_policy))}. "
            "The speed-gate note in each generated file's header is measured against it.\n"
        )
    if top_speed is None:
        console.print(
            f"[bold]Speed gates:[/bold] top speed unknown for "
            f"[bold]{escape(robot_model)}[/bold]; set robot.top_speed_mps in simsentry.yaml "
            "to see which speed gates it can trip.\n"
        )
    else:
        console.print(
            f"[bold]Robot:[/bold] {escape(robot_model)}, top speed {top_speed:.2f} m/s "
            f"from {escape(top_speed_source_text(str(top_speed_source)))}.\n"
        )

    out_dir = Path(output_dir)
    parent = out_dir.parent
    if not out_dir.exists() and not parent.exists():
        console.print(f"[red]Output directory parent does not exist:[/red] {escape(str(parent))}")
        raise SystemExit(1)

    try:
        paths = gen(
            taxonomy.lower(),
            count,
            out_dir,
            seed_prefix,
            rng_seed,
            robot_model,
            top_speed,
            top_speed_source,
            site_policy,
            robot_envelope_m,
        )
    except Exception as exc:
        console.print(f"[red]Failed to generate scenarios:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    for p in paths:
        output_console.print(str(p))
    raise SystemExit(0)


def _get_isaac_usd_tools():
    """Return the Pro bridge build and verify entry points, or ``None`` when Pro is absent.

    Lazy import so the free package never references ``simsentry_pro`` at
    module load.

    Returns:
        A ``(resolve_build_spec, build_bridge_usd, verify_bridge_usd,
        ProLicenseError)`` tuple when simsentry-pro is installed, otherwise
        ``None``.
    """
    try:
        from simsentry_pro.byos.bridge_builder import build_bridge_usd, resolve_build_spec
        from simsentry_pro.byos.bridge_verify import verify_bridge_usd
        from simsentry_pro.license import ProLicenseError
    except ImportError:
        return None
    return resolve_build_spec, build_bridge_usd, verify_bridge_usd, ProLicenseError


def _require_isaac_usd_tools():
    """Return the Pro entry points or print the Pro notice and exit."""
    tools = _get_isaac_usd_tools()
    if tools is None:
        console.print(
            "[yellow]Building and verifying an Isaac bridge USD is a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    return tools


def _get_pinned_assets():
    """Return simsentry-pro's module for Isaac USD files kept as a verified copy, or ``None``.

    Lazy import so the free package never references ``simsentry_pro`` at
    module load.
    """
    try:
        from simsentry_pro.robots import pinned_assets
    except ImportError:
        return None
    return pinned_assets


@main.group(name="isaac-usd")
def isaac_usd() -> None:
    """Build and verify a bridge-ready Isaac Sim robot USD, and fetch Carter's USD files (Pro only).

    ``build`` bakes a two-wheel differential-drive URDF with a rigidly
    mounted planar lidar into one flattened USD that carries the drive,
    odometry, TF and lidar graphs the Isaac path reads. ``verify``
    drives the result forward under PhysX and reports what went wrong
    when it does not move. Both print the USD contract check afterwards.

    Both run under Isaac Sim's Python, with the ROS 2 setup sourced:

    \b
      /isaac-sim/python.sh /isaac-sim/kit/python/bin/simsentry isaac-usd build ...

    The output is a file you commit and reference with
    ``robot.isaac_usd_path``; nothing runs at scenario time.

    ``fetch`` writes the USD files of the built-in Carter robot and its
    low lidar to this host, where an Isaac Sim run of Carter reads them.
    It runs under any Python and needs no Isaac Sim.
    """


@isaac_usd.command(
    name="build",
    epilog="""\b
Examples:
  simsentry isaac-usd build --urdf robots/my_robot.urdf --output robots/my_robot_ros.usd
  simsentry isaac-usd build --urdf robots/my_robot.urdf --output robots/my_robot_ros.usd --lidar-link laser_frame --wheel-joints left_wheel_joint right_wheel_joint --wheel-radius 0.033 --wheel-separation 0.297
""",
)
@click.option(
    "--urdf",
    "urdf_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="Plain URDF of the robot (xacro pre-flattened).",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False),
    required=True,
    help="Destination USD file; its directory is created.",
)
@click.option(
    "--lidar-link",
    type=str,
    default=None,
    help=(
        "URDF link the lidar is mounted on. The RTX lidar is created there. Defaults "
        "to the link the URDF's ray sensor is attached to, and on that link the "
        "lidar is mounted at the sensor's `<pose>`."
    ),
)
@click.option(
    "--wheel-joints",
    nargs=2,
    type=str,
    default=None,
    metavar="LEFT RIGHT",
    help=(
        "Drive-wheel joint names, left first. Defaults to the URDF's "
        "libgazebo_ros_diff_drive block when it names one joint per side."
    ),
)
@click.option(
    "--wheel-radius",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Drive-wheel radius in meters. Defaults to half the plugin block's wheel_diameter.",
)
@click.option(
    "--wheel-separation",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Left-to-right wheel separation in meters. Defaults to the plugin block's wheel_separation.",
)
@click.option(
    "--root-link",
    type=str,
    default=None,
    help=(
        "URDF root link, the articulation's floating base. Defaults to the URDF's single root link."
    ),
)
@click.option(
    "--chassis-link",
    type=str,
    default=None,
    help=(
        "ROS base frame published on /odom and /tf, the prim robot.base_frame "
        "names. Defaults to simsentry.yaml's robot.base_frame (base_link)."
    ),
)
@click.option(
    "--max-linear",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help=(
        "Differential controller linear speed cap in m/s. Defaults to simsentry.yaml's "
        "robot.top_speed_mps, else 0.5."
    ),
)
@click.option(
    "--max-angular",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Differential controller angular speed cap in rad/s (default 1.5).",
)
@click.option(
    "--max-wheel-acceleration",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help=(
        "Wheel rim acceleration limit in m/s^2, the differential controller's linear "
        "acceleration limit; the turn limit follows from the wheel separation. Defaults to "
        "the plugin block's max_wheel_acceleration, and without one there is no limit."
    ),
)
@click.option(
    "--lidar-config",
    type=str,
    default=None,
    help="RTX lidar profile, single-plane (default Example_Rotary_2D).",
)
@click.option(
    "--lidar-near-range",
    type=click.FloatRange(min=0.0, min_open=True),
    default=None,
    help="Lidar near range in meters, so close aisle walls register (default 0.12).",
)
@click.option(
    "--caster-link",
    "caster_link",
    type=str,
    multiple=True,
    help=(
        "Link whose colliders get a low-friction caster contact. Repeat it for each "
        "caster. Replaces the casters found from the URDF geometry."
    ),
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
def isaac_usd_build(
    urdf_path: str,
    output_path: str,
    lidar_link: Optional[str],
    wheel_joints: Optional[tuple[str, str]],
    wheel_radius: Optional[float],
    wheel_separation: Optional[float],
    root_link: Optional[str],
    chassis_link: Optional[str],
    max_linear: Optional[float],
    max_angular: Optional[float],
    max_wheel_acceleration: Optional[float],
    lidar_config: Optional[str],
    lidar_near_range: Optional[float],
    caster_link: tuple[str, ...],
    config_path: Optional[str],
) -> None:
    """Bake a bridge-ready Isaac Sim USD from a differential-drive URDF (Pro only).

    Imports the URDF, switches the wheel joints to velocity drives, gives
    each caster a low-friction contact, attaches an RTX lidar under
    ``--lidar-link``, authors the ``/cmd_vel``, ``/odom``, ``/tf`` and
    ``/point_cloud`` graphs, and writes one flattened USD to ``--output``.
    Textures the URDF's visuals use are copied into a directory next to it,
    named after the output file with ``_materials`` appended to its stem.
    A directory of that name from an earlier build is replaced.
    Values a flag leaves unset are read from the URDF: the wheel joints,
    radius, separation and acceleration limit from its
    ``libgazebo_ros_diff_drive`` block, the root link from its topology,
    the lidar link and the lidar's pose in it from its ray sensor, the
    casters from its geometry. The linear speed cap defaults to
    ``robot.top_speed_mps``. The scope is a two-wheel differential-drive
    base with a rigidly mounted planar lidar.

    Runs under Isaac Sim's Python. The USD contract check is printed for
    the written file; run ``simsentry isaac-usd verify`` on it next.

    Exit code 0 when the file was written, 1 otherwise.
    """
    resolve_spec, build, _verify, license_error = _require_isaac_usd_tools()
    project_config = _load_project_config(config_path)
    robot_cfg = project_config.robot
    effective_chassis = chassis_link if chassis_link is not None else robot_cfg.base_frame
    effective_max_linear = max_linear if max_linear is not None else robot_cfg.top_speed_mps
    try:
        spec = resolve_spec(
            Path(urdf_path),
            Path(output_path),
            lidar_link=lidar_link,
            wheel_joints=tuple(wheel_joints) if wheel_joints else None,
            wheel_radius_m=wheel_radius,
            wheel_separation_m=wheel_separation,
            root_link=root_link,
            chassis_link=effective_chassis,
            max_linear_mps=effective_max_linear,
            max_angular_radps=max_angular,
            max_wheel_acceleration_mps2=max_wheel_acceleration,
            lidar_config=lidar_config,
            lidar_near_range_m=lidar_near_range,
            caster_links=tuple(caster_link) if caster_link else None,
        )
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise SystemExit(1) from exc

    console.print(
        f"[bold]Bake:[/bold] {escape(str(spec.urdf_path))} -> {escape(str(spec.output_path))}"
    )
    console.print(f"  {escape(spec.describe())}")
    try:
        written = build(spec)
    except license_error as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        raise SystemExit(1) from exc
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise SystemExit(1) from exc

    console.print(f"[green]Bridge USD written:[/green] {escape(str(written))}")
    _print_usd_contract(
        inspect_usd_contract_at(
            str(written),
            spec.chassis_link,
            exclude_links=list(robot_cfg.contact_exclude_links),
        )
    )
    raise SystemExit(0)


@isaac_usd.command(
    name="verify",
    epilog="""\b
Examples:
  simsentry isaac-usd verify --usd robots/my_robot_ros.usd
  simsentry isaac-usd verify --usd robots/my_robot_ros.usd --wheel-links left_wheel right_wheel --duration 10
""",
)
@click.option(
    "--usd",
    "usd_path",
    type=click.Path(exists=True, dir_okay=False),
    required=True,
    help="The bridge USD to verify.",
)
@click.option(
    "--chassis-link",
    type=str,
    default=None,
    help=(
        "Chassis prim the PhysX pose is read from. Defaults to simsentry.yaml's "
        "robot.base_frame (base_link)."
    ),
)
@click.option(
    "--wheel-links",
    nargs=2,
    type=str,
    default=None,
    metavar="LEFT RIGHT",
    help=(
        "Drive-wheel link names for the spin readout, which distinguishes a broken "
        "drive chain from missing traction. Without this option, the command prints no spin "
        "readout."
    ),
)
@click.option(
    "--duration",
    type=click.FloatRange(min=0.0, min_open=True),
    default=8.0,
    show_default=True,
    help="Seconds of driving forward.",
)
@click.option(
    "--config",
    "config_path",
    type=click.Path(exists=False),
    default=None,
    help="Path to simsentry.yaml project config.",
)
def isaac_usd_verify(
    usd_path: str,
    chassis_link: Optional[str],
    wheel_links: Optional[tuple[str, str]],
    duration: float,
    config_path: Optional[str],
) -> None:
    """Drive a bridge USD forward under PhysX and check its contract (Pro only).

    References the USD into a ground-plane world, plays it, publishes a
    forward ``/cmd_vel`` for ``--duration`` seconds and reads the chassis
    pose from PhysX. A pass means the chassis drove forward; otherwise
    the verdict states the failure: it drove backward, the wheels spin
    without traction, the wheels do not spin, or nothing moved. The
    USD contract check is printed afterwards.

    Runs under Isaac Sim's Python with the ROS 2 setup sourced, which
    the ``/cmd_vel`` publisher needs.

    Exit code 0 on a pass, 1 otherwise.
    """
    _resolve_spec, _build, verify, license_error = _require_isaac_usd_tools()
    project_config = _load_project_config(config_path)
    robot_cfg = project_config.robot
    effective_chassis = chassis_link if chassis_link is not None else robot_cfg.base_frame
    try:
        result = verify(
            Path(usd_path),
            chassis_link=effective_chassis,
            wheel_links=tuple(wheel_links) if wheel_links else None,
            duration_s=duration,
        )
    except license_error as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        raise SystemExit(1) from exc
    except RuntimeError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise SystemExit(1) from exc

    if result.passed:
        console.print(f"[green]\\[PASS][/green] {escape(result.message)}")
    else:
        console.print(f"[red]\\[FAIL] {escape(str(result.verdict))}[/red] {escape(result.message)}")
    console.print(f"  forward {result.forward_m:.3f} m, lateral {result.lateral_m:.3f} m")
    if result.wheel_omega_radps is not None:
        left, right = result.wheel_omega_radps
        console.print(f"  wheel speed left {left:.2f} rad/s, right {right:.2f} rad/s")
    _print_usd_contract(
        inspect_usd_contract_at(
            str(Path(usd_path).resolve()),
            effective_chassis,
            exclude_links=list(robot_cfg.contact_exclude_links),
        )
    )
    raise SystemExit(0 if result.passed else 1)


@isaac_usd.command(
    name="fetch",
    epilog="""\b
Examples:
  simsentry isaac-usd fetch
  simsentry isaac-usd fetch --from /mnt/assets/Assets/Isaac/5.1
""",
)
@click.option(
    "--from",
    "source",
    type=str,
    default=None,
    metavar="ROOT",
    help=(
        "Read the files from this assets root: an http or https URL, or a local "
        "directory with the same layout. Defaults to NVIDIA's asset server."
    ),
)
def isaac_usd_fetch(source: Optional[str]) -> None:
    """Write the USD files of the built-in Carter robot and its low lidar to this host (Pro only).

    An Isaac Sim run of Carter reads these files from this host, and it
    checks each against its pinned size and sha256 first. Run this once
    on every host that runs Isaac Sim, after installing simsentry-pro. A
    file that already matches is kept, so a second run changes nothing.

    The files go to ~/.cache/simsentry/isaac_assets/5.1, or to
    $SIMSENTRY_ISAAC_ASSETS_DIR/5.1 when that variable is set. Set it for
    the run as well. The files are NVIDIA's, under the NVIDIA
    Isaac Sim Additional Software and Materials License. Delete the
    directory to remove them.

    Exit code 0 when every file is on disk and matches, 1 otherwise.
    """
    assets = _get_pinned_assets()
    if assets is None:
        console.print(
            "[yellow]Fetching Carter's USD files is a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    try:
        report = assets.fetch_pinned_copies(source)
    except assets.PinnedAssetError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise SystemExit(1) from exc
    file_count = report.written + report.kept
    if report.written:
        summary = (
            f"Wrote {report.written} of {file_count} files to {report.root} "
            f"({report.total_bytes:,} bytes in all)."
        )
    else:
        summary = f"All {file_count} files in {report.root} already match their pins."
    output_console.print(summary, soft_wrap=True, highlight=False)
    output_console.print(
        f"The files are NVIDIA's, under the {assets.ISAAC_ASSETS_LICENSE}:",
        soft_wrap=True,
        highlight=False,
    )
    output_console.print(assets.ISAAC_ASSETS_LICENSE_URL, soft_wrap=True, highlight=False)
    output_console.print("Delete the directory to remove them.", highlight=False)
    raise SystemExit(0)


@main.command()
@click.option(
    "--input",
    "input_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    required=True,
    help="Path to a past `simsentry run` output directory.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(),
    default=None,
    help=(
        "File to write when `--format` is html, json or markdown. The default is "
        "`report.html`, `simsentry_results.json` or `summary.md` in the `--input` directory. "
        "Ignored for junit and all."
    ),
)
@click.option(
    "--format",
    "report_format",
    type=click.Choice(["junit", "json", "html", "markdown", "all"], case_sensitive=False),
    default="html",
    show_default=True,
    help="Report format(s) to emit. 'all' emits junit + json + html + markdown.",
)
@click.option(
    "--all-replays/--no-all-replays",
    "all_replays",
    default=False,
    show_default=True,
    help="Include replay bundles missing from simsentry_results.xml.",
)
def report(
    input_dir: str,
    output_path: Optional[str],
    report_format: str,
    all_replays: bool,
) -> None:
    """Generate reports from a past run directory.

    JUnit XML and the markdown run summary are emitted by the free
    package; JSON and HTML evidence reports require ``simsentry-pro`` and
    a valid license. ``--format all`` emits every format, so it also
    requires ``simsentry-pro`` and a valid license.
    """
    input_path = Path(input_dir)

    fmt = report_format.lower()
    if fmt == "all":
        formats = {JUNIT, JSON, HTML, MARKDOWN}
    elif fmt == "junit":
        formats = {JUNIT}
    elif fmt == "json":
        formats = {JSON}
    elif fmt == "markdown":
        formats = {MARKDOWN}
    else:
        formats = {HTML}

    if JSON in formats and _get_json_reporter() is None:
        console.print(
            "[yellow]JSON evidence reports are a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    if HTML in formats and _get_html_reporter() is None:
        console.print(
            "[yellow]HTML evidence reports are a Pro feature.[/yellow]\n"
            "Learn more at [bold]https://simsentry.io[/bold]"
        )
        raise SystemExit(1)
    if JSON in formats or HTML in formats:
        _enforce_pro_license()

    html_output: Path | None = None
    json_output: Path | None = None
    markdown_output: Path | None = None
    if formats == {HTML}:
        html_output = Path(output_path) if output_path else input_path / "report.html"
    elif formats == {JSON}:
        json_output = Path(output_path) if output_path else input_path / "simsentry_results.json"
    elif formats == {MARKDOWN}:
        markdown_output = Path(output_path) if output_path else input_path / "summary.md"

    try:
        emit_reports(
            replays_dir=input_path / "replays",
            output_dir=input_path,
            formats=formats,
            include_all_replays=all_replays,
            html_output_path=html_output,
            json_output_path=json_output,
            markdown_output_path=markdown_output,
        )
    except Exception as exc:
        console.print(f"[red]Failed to render report:[/red] {escape(str(exc))}")
        raise SystemExit(1) from exc

    if JUNIT in formats:
        output_console.print(
            f"JUnit report written to {escape(str(input_path / 'simsentry_results.xml'))}"
        )
    if MARKDOWN in formats:
        output_console.print(
            f"Markdown summary written to {escape(str(markdown_output or input_path / 'summary.md'))}"
        )
    if JSON in formats:
        output_console.print(
            f"JSON report written to {escape(str(json_output or input_path / 'simsentry_results.json'))}"
        )
    if HTML in formats:
        output_console.print(
            f"HTML report written to {escape(str(html_output or input_path / 'report.html'))}"
        )


@main.command()
def version() -> None:
    """Print the SimSentry version string, with simsentry-pro's when it is installed."""
    pro = _installed_pro_release()
    if pro is None:
        output_console.print(f"SimSentry v{__version__}")
        return
    output_console.print(f"SimSentry v{__version__}, simsentry-pro v{pro[0]}")
    mismatch = _release_mismatch(pro)
    if mismatch is not None:
        console.print(f"[yellow]{escape(mismatch)}[/yellow]")
