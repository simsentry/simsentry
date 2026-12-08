# SPDX-License-Identifier: MIT
"""Report artifact emitter.

Reads replay bundles from disk and regenerates downstream report
formats (JUnit XML and the markdown run summary directly; JSON and
HTML evidence reports via ``simsentry_pro`` when installed) without
re-running the scenarios.
"""

from __future__ import annotations

import logging
from pathlib import Path

import defusedxml.ElementTree as DET
from defusedxml import DefusedXmlException
from pydantic import TypeAdapter, ValidationError

from simsentry.reports.junit import write_junit_report
from simsentry.reports.markdown import generate_markdown_summary
from simsentry.reports.bundle_reader import read_bundle_result
from simsentry.reports.replay import (
    BundleReadError,
    load_suite_cpu_sizing,
    load_suite_cpu_wait,
    load_suite_names,
    load_suite_wall_time,
)
from simsentry.runner import ScenarioResult

logger = logging.getLogger(__name__)

_JUNIT_FILENAME: str = "simsentry_results.xml"
_JSON_FILENAME: str = "simsentry_results.json"
_HTML_FILENAME: str = "report.html"
_MARKDOWN_FILENAME: str = "summary.md"
LEFT_OUT_FILENAME: str = "left_out.json"
_LEFT_OUT_RESULTS: TypeAdapter[list[ScenarioResult]] = TypeAdapter(list[ScenarioResult])

JUNIT: str = "junit"
JSON: str = "json"
HTML: str = "html"
MARKDOWN: str = "markdown"
_VALID_FORMATS: frozenset[str] = frozenset({JUNIT, JSON, HTML, MARKDOWN})


def _get_html_reporter():
    """Return the simsentry-pro HTML renderer, or ``None`` when Pro is absent."""
    try:
        from simsentry_pro.reports.html import render_html_report

        return render_html_report
    except ImportError:
        return None


def _get_json_reporter():
    """Return the simsentry-pro JSON renderer, or ``None`` when Pro is absent."""
    try:
        from simsentry_pro.reports.json import render_json_report

        return render_json_report
    except ImportError:
        return None


def _extract_xml_seed_ids(xml_path: Path) -> frozenset[str] | None:
    """Return the set of seed ids listed as ``<testcase name="…">`` in *xml_path*.

    Returns ``None`` when the file is missing or malformed; callers
    should fall back to "all replays on disk" in that case.
    """
    if not xml_path.is_file():
        return None
    # The XML comes from disk and may not be SimSentry's own output; DTDs
    # (entity expansion) are forbidden outright.
    try:
        tree = DET.parse(xml_path, forbid_dtd=True)
    except (DET.ParseError, DefusedXmlException) as exc:
        logger.warning("Malformed JUnit XML at %s: %s", xml_path, exc)
        return None
    root = tree.getroot()
    suite = root.find("testsuite") if root.tag == "testsuites" else root
    if suite is None or suite.tag != "testsuite":
        return None
    return frozenset(tc.get("name") for tc in suite.iter("testcase") if tc.get("name"))


def _load_results_from_replays(replays_dir: Path) -> list[ScenarioResult]:
    """Parse every ``result.json`` under *replays_dir* into :class:`ScenarioResult`.

    Returns a list sorted by ``seed_id``. Bundles without a readable
    ``result.json`` are skipped with a warning.
    """
    if not replays_dir.is_dir():
        return []

    results: list[ScenarioResult] = []
    for bundle in sorted(replays_dir.iterdir()):
        if not bundle.is_dir():
            continue
        result_json = bundle / "result.json"
        if not result_json.is_file():
            logger.warning("Skipping bundle without result.json: %s", bundle)
            continue
        try:
            results.append(read_bundle_result(bundle))
        except (OSError, BundleReadError) as exc:
            logger.warning("Skipping bundle %s: %s", bundle, exc)

    return results


def write_left_out_results(replays_dir: Path, results: list[ScenarioResult]) -> None:
    """Record the seed files a suite run left out next to the bundles, or remove an earlier record.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.
        results: One ``config`` error per seed file the run left out. An
            empty list removes the record an earlier run wrote there.
    """
    path = Path(replays_dir) / LEFT_OUT_FILENAME
    try:
        if not results:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_LEFT_OUT_RESULTS.dump_json(results, indent=2))
    except OSError:
        logger.exception("Failed to write %s", path)


def load_left_out_results(replays_dir: Path) -> list[ScenarioResult]:
    """Return the seed files the run left out, as recorded next to the bundles.

    Args:
        replays_dir: The ``replays/`` directory holding the bundles.

    Returns:
        One ``config`` error per left-out seed file. The list is empty when
        the run left none out or the record cannot be read.
    """
    path = Path(replays_dir) / LEFT_OUT_FILENAME
    if not path.is_file():
        return []
    try:
        return _LEFT_OUT_RESULTS.validate_json(path.read_bytes())
    except (OSError, ValidationError) as exc:
        logger.warning("Failed to read %s: %s", path, exc)
        return []


def is_earlier_bundle_of_left_out(result: ScenarioResult, left_out: list[ScenarioResult]) -> bool:
    """Return whether *result* is a bundle an earlier run wrote under a seed id this run left out.

    Args:
        result: A result read from a replay bundle.
        left_out: The run's left-out seed files, as :func:`load_left_out_results` returns them.

    Returns:
        ``True`` when the run left out a file naming the bundle's seed id
        and the bundle holds another run's ``suite_started_at``.
    """
    return any(
        item.seed_id == result.seed_id and item.suite_started_at != result.suite_started_at
        for item in left_out
    )


def _derive_suite_timestamp(results: list[ScenarioResult]) -> str | None:
    """Return ``min(suite_started_at)`` across *results*, or ``None``.

    Results without a stamp are skipped. When no result carries a
    stamp, returns ``None`` and lets :func:`write_junit_report` default
    to the current UTC time.
    """
    stamps = [r.suite_started_at for r in results if r.suite_started_at is not None]
    return min(stamps) if stamps else None


def emit_reports(
    replays_dir: Path,
    output_dir: Path,
    formats: set[str],
    include_all_replays: bool = True,
    html_output_path: Path | None = None,
    json_output_path: Path | None = None,
    markdown_output_path: Path | None = None,
) -> None:
    """Generate report artifacts from replay bundles and the seed files the run left out.

    Args:
        replays_dir: Directory containing ``<seed_id>/result.json``
            bundles written by ``simsentry run``.
        output_dir: Destination directory for ``simsentry_results.xml``
            and the default JSON / HTML / markdown locations. Created
            if missing.
        formats: Subset of ``{"junit", "json", "html", "markdown"}``.
            Unknown entries raise :class:`ValueError`.
        include_all_replays: When ``False``, filter replays to the seed
            ids listed in ``output_dir/simsentry_results.xml``, less a
            bundle an earlier run wrote under a seed id the run left out.
            Ignored if that file is absent.
        html_output_path: Destination file for the HTML report.
            Defaults to ``output_dir/report.html``. Parent directories
            are created if missing.
        json_output_path: Destination file for the JSON report.
            Defaults to ``output_dir/simsentry_results.json``. Parent
            directories are created if missing.
        markdown_output_path: Destination file for the markdown run
            summary. Defaults to ``output_dir/summary.md``. Parent
            directories are created if missing.

    Raises:
        ValueError: If *formats* contains an unknown entry.
        RuntimeError: If ``"json"`` or ``"html"`` is requested but
            ``simsentry-pro`` is not installed.
    """
    unknown = formats - _VALID_FORMATS
    if unknown:
        raise ValueError(
            f"Unknown report format(s): {sorted(unknown)}. Valid: {sorted(_VALID_FORMATS)}."
        )
    if not formats:
        return

    replays_dir = Path(replays_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_results = _load_results_from_replays(replays_dir)
    left_out = load_left_out_results(replays_dir)

    if include_all_replays:
        results = all_results
    else:
        xml_seed_ids = _extract_xml_seed_ids(output_dir / _JUNIT_FILENAME)
        if xml_seed_ids is None:
            results = all_results
        else:
            results = [
                r
                for r in all_results
                if r.seed_id in xml_seed_ids and not is_earlier_bundle_of_left_out(r, left_out)
            ]
    results = [*results, *left_out]

    if JUNIT in formats:
        timestamp = _derive_suite_timestamp(results)
        write_junit_report(
            results,
            output_dir,
            timestamp=timestamp,
            replays_dir=replays_dir,
            suite_wall_time_s=load_suite_wall_time(replays_dir),
            cpu_sizing=load_suite_cpu_sizing(replays_dir),
            cpu_wait=load_suite_cpu_wait(replays_dir),
        )

    if MARKDOWN in formats:
        markdown_path = (
            Path(markdown_output_path) if markdown_output_path else output_dir / _MARKDOWN_FILENAME
        )
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        generate_markdown_summary(
            results,
            output_path=markdown_path,
            replays_dir=replays_dir,
            suite_wall_time_s=load_suite_wall_time(replays_dir),
            suites=load_suite_names(replays_dir),
            cpu_sizing=load_suite_cpu_sizing(replays_dir),
            cpu_wait=load_suite_cpu_wait(replays_dir),
        )

    if JSON in formats:
        renderer = _get_json_reporter()
        if renderer is None:
            raise RuntimeError(
                "JSON evidence reports require simsentry-pro, which is not installed."
            )
        json_path = Path(json_output_path) if json_output_path else output_dir / _JSON_FILENAME
        json_path.parent.mkdir(parents=True, exist_ok=True)
        renderer(
            output_dir,
            json_path,
            include_all_replays=include_all_replays,
        )

    if HTML in formats:
        renderer = _get_html_reporter()
        if renderer is None:
            raise RuntimeError(
                "HTML evidence reports require simsentry-pro, which is not installed."
            )
        html_path = Path(html_output_path) if html_output_path else output_dir / _HTML_FILENAME
        html_path.parent.mkdir(parents=True, exist_ok=True)
        renderer(
            output_dir,
            html_path,
            include_all_replays=include_all_replays,
        )
