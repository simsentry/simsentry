# SPDX-License-Identifier: MIT
"""Tests for the closing summary of ``ci/run-ci.sh``, run against stub commands."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from simsentry.eval.gates import GateResults, GateStatus, GateVerdict
from simsentry.reports.junit import generate_junit_xml
from simsentry.runner import ScenarioResult

_SCRIPT = Path(__file__).resolve().parents[2] / "ci" / "run-ci.sh"
_INSTALLER = _SCRIPT.parents[1] / "docker" / "simsentry-install"

pytestmark = pytest.mark.skipif(
    not _SCRIPT.is_file() or not _INSTALLER.is_file() or shutil.which("bash") is None,
    reason="needs the repository's ci/run-ci.sh, docker/simsentry-install and bash",
)

# The process stubs keep the script's cleanup from signaling a real simulator on the test host.
_STUBS: dict[str, str] = {
    "simsentry": (
        "#!/bin/sh\n"
        'case "$1" in\n'
        '    version) echo "SimSentry v${SIMSENTRY_VERSION:-0.1.0}" ;;\n'
        "    validate) exit 0 ;;\n"
        '    run) printf "%s" "${ROS_LOCALHOST_ONLY-unset}" > "${FIXTURE_XML%/*}/localhost_only.txt";'
        ' cp "$FIXTURE_XML" "$REPORT_DIR/simsentry_results.xml"; exit "$FIXTURE_RC" ;;\n'
        "esac\n"
    ),
    "ros2": "#!/bin/sh\nexit 0\n",
    "xdpyinfo": "#!/bin/sh\nexit 0\n",
    "pip": "#!/bin/sh\nexit 0\n",
    "pgrep": "#!/bin/sh\nexit 1\n",
    "pkill": "#!/bin/sh\nexit 0\n",
}


def _gate_failure() -> ScenarioResult:
    verdict = GateVerdict(
        gate_name="collisions",
        status=GateStatus.FAILED,
        expected="max: 0",
        actual="2 collisions",
        message="FAIL: 2 collisions (max allowed: 0)",
    )
    return ScenarioResult(
        seed_id="wh_nav_bas_004",
        status="failed",
        duration_s=80.0,
        gate_evaluation=GateResults(
            verdicts=[verdict],
            all_passed=False,
            evaluated=1,
            passed=0,
            failed=1,
            skipped=0,
            summary="1 of 1 gate(s) failed",
        ),
    )


def _timeout() -> ScenarioResult:
    return ScenarioResult(
        seed_id="wh_nav_bas_007",
        status="timeout",
        duration_s=300.0,
        nav_timeout_reason="sim_budget_spent",
    )


def _engine_exited() -> ScenarioResult:
    return ScenarioResult(
        seed_id="wh_nav_bas_012",
        status="error",
        duration_s=40.0,
        error_message=(
            "engine_exited: gzserver exited with signal SIGABRT 31 s after goal dispatch. "
            "A run whose simulator exited has no navigation verdict."
        ),
        error_kind="infrastructure",
    )


def _setup_timeout() -> ScenarioResult:
    return ScenarioResult(
        seed_id="wh_nav_bas_002",
        status="timeout",
        duration_s=240.0,
        error_message="Wall-clock budget exhausted before Nav2 launch",
        error_kind="setup_timeout",
    )


def _robot_refused() -> ScenarioResult:
    return ScenarioResult(
        seed_id="wh_nav_bas_001",
        status="error",
        duration_s=30.0,
        error_message="Drive preflight failed: the robot drives opposite to its commands",
        error_kind="robot_refused",
    )


def _interrupted() -> ScenarioResult:
    return ScenarioResult(
        seed_id="wh_nav_bas_003",
        status="error",
        duration_s=45.0,
        error_message="Interrupted by SIGTERM before the scenario finished, so there is no verdict.",
        error_kind="interrupted",
    )


def _script_env(
    tmp_path: Path, results: list[ScenarioResult], rc: int, stubs: dict[str, str]
) -> dict[str, str]:
    stub_dir = tmp_path / "stubs"
    stub_dir.mkdir()
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    (tmp_path / "constraints.txt").write_text("", encoding="utf-8")
    (tmp_path / "bin").mkdir()
    shutil.copy(_INSTALLER, tmp_path / "bin" / "simsentry-install")
    (tmp_path / "bin" / "simsentry-install").chmod(0o755)
    for name, body in stubs.items():
        stub = (venv_bin if name == "pip" else stub_dir) / name
        stub.write_text(body, encoding="utf-8")
        stub.chmod(0o755)
    fixture = tmp_path / "fixture.xml"
    generate_junit_xml(results, output_path=fixture)
    env = {
        **os.environ,
        "PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "DISPLAY": ":99",
        "SCENARIO_PATH": "starter",
        "REPORT_DIR": str(tmp_path / "out"),
        "STRICT_VALIDATE": "false",
        "VERBOSE": "0",
        "FIXTURE_XML": str(fixture),
        "FIXTURE_RC": str(rc),
        "SIMSENTRY_VENV": str(tmp_path / "venv"),
    }
    env.pop("SIMSENTRY_CONFIG", None)
    env.pop("TAGS", None)
    env.pop("TURTLEBOT3_MODEL", None)
    return env


def _run_script(
    tmp_path: Path, results: list[ScenarioResult], rc: int
) -> subprocess.CompletedProcess:
    env = _script_env(tmp_path, results, rc, _STUBS)
    return subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )


def test_a_mixed_run_prints_each_outcome_count(tmp_path: Path) -> None:
    done = _run_script(tmp_path, [_gate_failure(), _timeout(), _engine_exited()], rc=1)

    assert done.returncode == 1
    assert "Result: NOT ALL PASSED  (exit 1)" in done.stdout
    assert (
        "1 failed a gate, 0 ended because the run refused the robot or found it too wide for the seed, 1 timed out, 1 errored with no robot verdict"
        in done.stdout
    )


def test_the_failing_list_names_each_seed_by_its_id(tmp_path: Path) -> None:
    second_failure = _gate_failure().model_copy(update={"seed_id": "wh_nav_bas_009"})
    passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", duration_s=60.0)
    done = _run_script(tmp_path, [_gate_failure(), second_failure, _engine_exited(), passed], rc=1)

    listed = [line.split("✗ ", 1)[1] for line in done.stdout.splitlines() if "✗ " in line]
    assert listed == ["wh_nav_bas_004", "wh_nav_bas_009", "wh_nav_bas_012"]


def test_a_run_with_only_an_engine_exit_names_no_gate_failure(tmp_path: Path) -> None:
    done = _run_script(tmp_path, [_engine_exited()], rc=1)

    assert done.returncode == 1
    assert "GATE FAILURES" not in done.stdout + done.stderr
    assert (
        "0 failed a gate, 0 ended because the run refused the robot or found it too wide for the seed, 0 timed out, 1 errored with no robot verdict"
        in done.stdout
    )


def test_a_setup_timeout_counts_as_timed_out(tmp_path: Path) -> None:
    """JUnit writes it as an error, but result.json and summary.md call it a timeout."""
    done = _run_script(tmp_path, [_setup_timeout(), _timeout()], rc=1)

    assert (
        "0 failed a gate, 0 ended because the run refused the robot or found it too wide for the seed, 2 timed out, 0 errored with no robot verdict"
        in done.stdout
    )


def test_the_run_keeps_its_ros_traffic_on_loopback(tmp_path: Path) -> None:
    """Two jobs on one host reach each other across Docker's bridge unless the run stays on loopback."""
    env = _script_env(tmp_path, [_gate_failure()], 1, _STUBS)
    env.pop("ROS_LOCALHOST_ONLY", None)

    subprocess.run(["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60)

    assert (tmp_path / "localhost_only.txt").read_text(encoding="utf-8") == "1"


def test_the_script_sets_loopback_over_the_environments_zero(tmp_path: Path) -> None:
    """The ROS setup script leaves 0 in a container's environment when nothing set the variable."""
    env = _script_env(tmp_path, [_gate_failure()], 1, _STUBS)
    env["ROS_LOCALHOST_ONLY"] = "0"

    subprocess.run(["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60)

    assert (tmp_path / "localhost_only.txt").read_text(encoding="utf-8") == "1"


def test_a_refused_robot_counts_as_a_failed_robot_check(tmp_path: Path) -> None:
    done = _run_script(tmp_path, [_robot_refused(), _engine_exited()], rc=1)

    assert (
        "0 failed a gate, 1 ended because the run refused the robot or found it too wide for the seed, 0 timed out, 1 errored with no robot verdict"
        in done.stdout
    )


def test_a_failed_validation_exits_2_and_names_every_fix(tmp_path: Path) -> None:
    """An empty seed folder and a robot setting fail validation too, so the hint names both."""
    stubs = dict(_STUBS)
    stubs["simsentry"] = stubs["simsentry"].replace("validate) exit 0", "validate) exit 1")
    env = _script_env(tmp_path, [_gate_failure()], 1, stubs)

    done = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    output = done.stdout + done.stderr
    assert "Seed validation failed (exit code 1)" in output
    assert (
        "Fix the seed file, SCENARIO_PATH or robot setting that the messages above report, "
        "then run the job again." in output
    )


def test_a_validate_that_stops_before_the_seeds_names_no_seed_fix(tmp_path: Path) -> None:
    """Exit 2 is a refusal before any seed is read, such as a simsentry-pro of another release."""
    stubs = dict(_STUBS)
    stubs["simsentry"] = stubs["simsentry"].replace("validate) exit 0", "validate) exit 2")
    env = _script_env(tmp_path, [_gate_failure()], 1, stubs)

    done = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    output = done.stdout + done.stderr
    assert "simsentry validate stopped before it read the seeds." in output
    assert "Fix your scenario YAML files" not in output


def test_a_validate_killed_by_a_signal_gets_neither_hint(tmp_path: Path) -> None:
    stubs = dict(_STUBS)
    stubs["simsentry"] = stubs["simsentry"].replace("validate) exit 0", "validate) exit 143")
    env = _script_env(tmp_path, [_gate_failure()], 1, stubs)

    done = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    output = done.stdout + done.stderr
    assert "Seed validation failed (exit code 143)" in output
    assert "stopped before it read the seeds" not in output
    assert "Fix your scenario YAML files" not in output


def test_an_interrupted_run_says_so_and_counts_what_ran(tmp_path: Path) -> None:
    done = _run_script(tmp_path, [_gate_failure(), _interrupted()], rc=130)

    assert done.returncode == 130
    assert "Result: INTERRUPTED  (exit 130)" in done.stdout
    assert (
        "1 failed a gate, 0 ended because the run refused the robot or found it too wide for the seed, 0 timed out, 1 errored with no robot verdict"
        in done.stdout
    )


def test_a_sigterm_to_the_script_reaches_simsentry(tmp_path: Path) -> None:
    """A canceled job signals the script; bash alone would leave the run going."""
    stubs = dict(_STUBS)
    stubs["simsentry"] = (
        "#!/bin/sh\n"
        'case "$1" in\n'
        '    version) echo "SimSentry v0.1.0" ;;\n'
        "    validate) exit 0 ;;\n"
        "    run)\n"
        '        trap \'echo TERM > "$REPORT_DIR/signal"; '
        'cp "$FIXTURE_XML" "$REPORT_DIR/simsentry_results.xml"; exit 130\' TERM\n'
        '        touch "$REPORT_DIR/started"\n'
        "        while :; do sleep 0.1; done ;;\n"
        "esac\n"
    )
    env = _script_env(tmp_path, [_interrupted()], 130, stubs)
    out = tmp_path / "out"
    proc = subprocess.Popen(
        ["bash", str(_SCRIPT)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 30
        while not (out / "started").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (out / "started").exists()
        proc.send_signal(signal.SIGTERM)
        stdout, _ = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate()

    assert (out / "signal").read_text() == "TERM\n"
    assert proc.returncode == 130
    assert "Result: INTERRUPTED  (exit 130)" in stdout


def test_a_passing_run_prints_no_counts(tmp_path: Path) -> None:
    passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", duration_s=60.0)
    done = _run_script(tmp_path, [passed], rc=0)

    assert done.returncode == 0
    assert "Result: ALL PASSED  (exit 0)" in done.stdout
    assert "failed a gate" not in done.stdout


_SOURCE_CHECKOUT = Path("/workspace/src/simsentry/cli.py")


def _release() -> str:
    pyproject = (_SCRIPT.parents[1] / "src" / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'^version = "([^"]+)"$', pyproject, re.MULTILINE).group(1)


def _run_with_logged_pip(
    tmp_path: Path,
    installed: str | None = None,
    custom_image: bool = False,
    failed_installs: int = 0,
    script: Path = _SCRIPT,
    **env: str,
) -> tuple[subprocess.CompletedProcess, str]:
    """Run the script with a pip that logs each call and fails its first *failed_installs*."""
    pip_log = tmp_path / "pip.log"
    count = tmp_path / "install_count"
    show = f'echo "Version: {installed}"; exit 0' if installed else "exit 1"
    pip = (
        "#!/bin/sh\n"
        f'echo "PIP_CONSTRAINT=[$PIP_CONSTRAINT] PIP_USER=[$PIP_USER] $*" >> "{pip_log}"\n'
        f'case " $* " in *" show "*) {show} ;; esac\n'
        f'echo . >> "{count}"\n'
        f'if [ "$(wc -l < "{count}")" -le {failed_installs} ]; then\n'
        '    echo "ERROR: No matching distribution found" >&2\n'
        "    exit 1\n"
        "fi\n"
        "exit 0\n"
    )
    stubs = {**_STUBS, "pip": pip}
    passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", duration_s=60.0)
    script_env = _script_env(tmp_path, [passed], 0, stubs)
    if custom_image:
        (tmp_path / "venv" / "bin" / "pip").rename(tmp_path / "stubs" / "pip")
        (tmp_path / "bin" / "simsentry-install").unlink()
    script_env.pop("SIMSENTRY_VERSION", None)
    script_env.pop("PIP_CONSTRAINT", None)
    script_env.pop("PIP_USER", None)
    script_env.update(env)
    proc = subprocess.run(
        ["bash", str(script)], env=script_env, capture_output=True, text=True, timeout=60
    )
    return proc, pip_log.read_text(encoding="utf-8") if pip_log.exists() else ""


def _install_call(tmp_path: Path, version: str) -> str:
    return (
        f"PIP_CONSTRAINT=[] PIP_USER=[] --python {tmp_path / 'venv' / 'bin' / 'python3'} "
        f"install --no-user --quiet -c {tmp_path / 'constraints.txt'} simsentry=={version}\n"
    )


def _script_with_source_checkout(tmp_path: Path) -> Path:
    """Return a copy of the script whose source checkout path holds a SimSentry checkout."""
    source = tmp_path / "source"
    (source / "simsentry").mkdir(parents=True)
    (source / "simsentry" / "cli.py").write_text("", encoding="utf-8")
    script = tmp_path / "run-ci.sh"
    script.write_text(
        _SCRIPT.read_text(encoding="utf-8").replace("/workspace/src", str(source)),
        encoding="utf-8",
    )
    return script


def _show_call(tmp_path: Path) -> str:
    return (
        f"PIP_CONSTRAINT=[] PIP_USER=[] --python {tmp_path / 'venv' / 'bin' / 'python3'} "
        "show simsentry\n"
    )


_needs_release_install = pytest.mark.skipif(
    _SOURCE_CHECKOUT.is_file(), reason="a source checkout takes the editable install"
)


@_needs_release_install
def test_the_install_takes_the_scripts_release_even_with_simsentry_on_path(
    tmp_path: Path,
) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path)

    assert proc.returncode == 0
    assert pip_calls == _show_call(tmp_path) + _install_call(tmp_path, _release())


@_needs_release_install
def test_the_install_takes_the_release_the_job_names(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, SIMSENTRY_VERSION="0.2.0")

    assert proc.returncode == 0
    assert pip_calls == _show_call(tmp_path) + _install_call(tmp_path, "0.2.0")


@_needs_release_install
def test_a_fresh_install_says_pip_installed_it_and_names_no_index(tmp_path: Path) -> None:
    proc, _ = _run_with_logged_pip(tmp_path)

    assert f"Installing SimSentry {_release()} with pip" in proc.stdout
    assert f"SimSentry {_release()} installed" in proc.stdout
    assert "already installed" not in proc.stdout
    assert "PyPI" not in proc.stdout


@_needs_release_install
def test_an_install_that_finds_the_release_says_it_was_already_installed(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, installed=_release())

    assert proc.returncode == 0
    assert f"SimSentry {_release()} is already installed" in proc.stdout
    assert "Installing SimSentry" not in proc.stdout
    assert "PyPI" not in proc.stdout
    assert pip_calls.endswith(_install_call(tmp_path, _release()))


@_needs_release_install
def test_another_installed_release_is_replaced_by_the_one_the_job_names(tmp_path: Path) -> None:
    proc, _ = _run_with_logged_pip(tmp_path, installed="0.0.9")

    assert f"Installing SimSentry {_release()} with pip" in proc.stdout


@_needs_release_install
def test_a_constraint_file_the_job_sets_stays_out_of_the_install(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, PIP_CONSTRAINT="/workspace/job-pins.txt")

    assert proc.returncode == 0
    assert pip_calls.endswith(_install_call(tmp_path, _release()))


@_needs_release_install
def test_a_user_install_the_job_sets_stays_out_of_the_install(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, PIP_USER="1")

    assert proc.returncode == 0
    assert pip_calls.endswith(_install_call(tmp_path, _release()))


@_needs_release_install
def test_a_custom_image_without_the_installer_installs_with_the_pip_on_path(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(
        tmp_path, custom_image=True, PIP_CONSTRAINT="/opt/image-pins.txt"
    )

    assert proc.returncode == 0
    assert f"No simsentry-install at {tmp_path / 'bin' / 'simsentry-install'}" in proc.stdout
    assert pip_calls == (
        "PIP_CONSTRAINT=[/opt/image-pins.txt] PIP_USER=[] show simsentry\n"
        f"PIP_CONSTRAINT=[/opt/image-pins.txt] PIP_USER=[] install --quiet simsentry=={_release()}\n"
    )


def _install_calls(pip_calls: str) -> list[str]:
    return [line for line in pip_calls.splitlines() if " install " in line]


def _assert_install_failure(proc: subprocess.CompletedProcess) -> None:
    assert proc.returncode == 3
    assert "ERROR: No matching distribution found" in proc.stdout + proc.stderr
    assert "SimSentry did not install, so no scenario ran." in proc.stderr
    assert "Phase 1" not in proc.stdout


@_needs_release_install
@pytest.mark.parametrize("custom_image", [False, True], ids=["image", "custom_image"])
def test_a_failed_release_install_exits_3(tmp_path: Path, custom_image: bool) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, custom_image=custom_image, failed_installs=1)

    _assert_install_failure(proc)
    assert len(_install_calls(pip_calls)) == 1


@pytest.mark.parametrize("custom_image", [False, True], ids=["image", "custom_image"])
def test_a_failed_editable_install_exits_3_after_its_retry(
    tmp_path: Path, custom_image: bool
) -> None:
    proc, pip_calls = _run_with_logged_pip(
        tmp_path,
        custom_image=custom_image,
        failed_installs=2,
        script=_script_with_source_checkout(tmp_path),
    )

    _assert_install_failure(proc)
    first, retry = _install_calls(pip_calls)
    assert "--no-deps" in first
    assert "--no-deps" not in retry


@pytest.mark.parametrize("custom_image", [False, True], ids=["image", "custom_image"])
def test_an_editable_install_that_passes_on_its_retry_goes_on(
    tmp_path: Path, custom_image: bool
) -> None:
    proc, pip_calls = _run_with_logged_pip(
        tmp_path,
        custom_image=custom_image,
        failed_installs=1,
        script=_script_with_source_checkout(tmp_path),
    )

    assert proc.returncode == 0
    assert "SimSentry installed (editable)" in proc.stdout
    assert len(_install_calls(pip_calls)) == 2


def test_the_editable_lines_pass_the_pins_as_a_build_constraint(tmp_path: Path) -> None:
    proc, pip_calls = _run_with_logged_pip(tmp_path, script=_script_with_source_checkout(tmp_path))

    pins = tmp_path / "constraints.txt"
    assert proc.returncode == 0
    assert _install_calls(pip_calls) == [
        f"PIP_CONSTRAINT=[] PIP_USER=[] --python {tmp_path / 'venv' / 'bin' / 'python3'} "
        f"install --no-user --quiet -c {pins} "
        f"--build-constraint {pins} --no-deps -e {tmp_path / 'source'}"
    ]


def _with_simsentry(tmp_path: Path, old: str, new: str, **env: str) -> subprocess.CompletedProcess:
    stubs = dict(_STUBS)
    stubs["simsentry"] = stubs["simsentry"].replace(old, new)
    script_env = _script_env(tmp_path, [_gate_failure()], int(env.pop("rc", "1")), stubs)
    script_env.update(env)
    return subprocess.run(
        ["bash", str(_SCRIPT)], env=script_env, capture_output=True, text=True, timeout=60
    )


_VERSION_LINE = 'version) echo "SimSentry v${SIMSENTRY_VERSION:-0.1.0}" ;;'
_WRITES_THE_REPORT = 'cp "$FIXTURE_XML" "$REPORT_DIR/simsentry_results.xml"; '
_WRITES_A_BUNDLE = 'mkdir -p "$REPORT_DIR/replays/wh_nav_bas_004"; '


@_needs_release_install
def test_an_install_that_leaves_no_simsentry_to_run_exits_3(tmp_path: Path) -> None:
    done = _with_simsentry(tmp_path, _VERSION_LINE, "version) exit 127 ;;")

    assert done.returncode == 3
    assert "pip finished, but simsentry does not run from PATH." in done.stderr


@_needs_release_install
def test_an_install_that_leaves_another_release_on_path_exits_3(tmp_path: Path) -> None:
    done = _with_simsentry(tmp_path, _VERSION_LINE, 'version) echo "SimSentry v0.0.9" ;;')

    assert done.returncode == 3
    assert "simsentry reports 'SimSentry v0.0.9', not 0.1.0." in done.stderr


@_needs_release_install
def test_a_pro_release_of_the_same_number_does_not_stand_in_for_simsentry(tmp_path: Path) -> None:
    done = _with_simsentry(
        tmp_path, _VERSION_LINE, 'version) echo "SimSentry v0.0.9, simsentry-pro v0.1.0" ;;'
    )

    assert done.returncode == 3


@_needs_release_install
@pytest.mark.parametrize("suffix", ["rc1", "1", ".1"])
def test_an_install_that_leaves_a_longer_release_number_exits_3(
    tmp_path: Path, suffix: str
) -> None:
    reported = f"SimSentry v{_release()}{suffix}"
    done = _with_simsentry(tmp_path, _VERSION_LINE, f'version) echo "{reported}" ;;')

    assert done.returncode == 3
    assert f"simsentry reports '{reported}', not {_release()}." in done.stderr


@_needs_release_install
def test_a_pro_release_beside_the_named_release_passes_the_check(tmp_path: Path) -> None:
    done = _with_simsentry(
        tmp_path,
        _VERSION_LINE,
        f'version) echo "SimSentry v{_release()}, simsentry-pro v{_release()}" ;;',
    )

    assert done.returncode == 1
    assert "Result: NOT ALL PASSED  (exit 1)" in done.stdout


@_needs_release_install
def test_the_install_check_reads_a_version_with_color_codes(tmp_path: Path) -> None:
    """Rich colors the version text when a job sets FORCE_COLOR."""
    done = _with_simsentry(
        tmp_path, _VERSION_LINE, r"version) printf 'SimSentry v0.\033[1;36m1.0\033[0m\n' ;;"
    )

    assert done.returncode == 1
    assert "Result: NOT ALL PASSED  (exit 1)" in done.stdout


def test_a_run_that_stops_with_no_report_has_no_verdict(tmp_path: Path) -> None:
    done = _with_simsentry(tmp_path, _WRITES_THE_REPORT, "")

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    assert "NOT ALL PASSED" not in done.stdout


def test_a_report_with_no_non_pass_is_no_verdict_for_exit_1(tmp_path: Path) -> None:
    passed = ScenarioResult(seed_id="wh_nav_bas_001", status="passed", duration_s=60.0)
    stubs = dict(_STUBS)
    env = _script_env(tmp_path, [passed], 1, stubs)

    done = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout


def test_a_usage_error_from_the_run_has_no_verdict(tmp_path: Path) -> None:
    """Click exits 2 on a value it refuses, such as a TIMEOUT_S that is not a number."""
    done = _with_simsentry(tmp_path, _WRITES_THE_REPORT, "", rc="2")

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout


def _earlier_jobs_bundle(out: Path, seed_id: str) -> None:
    bundle = out / "replays" / seed_id
    bundle.mkdir(parents=True)
    (bundle / "result.json").write_text("{}", encoding="utf-8")
    (out / "replays" / "suite_run.json").write_text("{}", encoding="utf-8")


def test_a_report_from_an_earlier_job_is_not_this_runs(tmp_path: Path) -> None:
    out = tmp_path / "out"
    _earlier_jobs_bundle(out, "wh_nav_bas_004")
    generate_junit_xml([_gate_failure()], output_path=out / "simsentry_results.xml")
    (out / "summary.md").write_text("1 failed a gate", encoding="utf-8")
    (out / "simsentry_results.json").write_text("{}", encoding="utf-8")
    (out / "report.html").write_text("<html>", encoding="utf-8")

    done = _with_simsentry(tmp_path, _WRITES_THE_REPORT, "")

    assert done.returncode == 2
    assert "wh_nav_bas_004" not in done.stdout + done.stderr
    assert "1 failed a gate" not in done.stdout
    assert "Replay bundles" not in done.stdout
    assert list(out.iterdir()) == []


def test_the_bundles_an_earlier_job_left_are_not_this_runs(tmp_path: Path) -> None:
    """A CI that archives the replay folder from a kept workspace takes only this run's bundles."""
    out = tmp_path / "out"
    _earlier_jobs_bundle(out, "wh_nav_bas_009")

    done = _with_simsentry(tmp_path, _WRITES_THE_REPORT, _WRITES_THE_REPORT + _WRITES_A_BUNDLE)

    assert done.returncode == 1
    # BSD wc pads its count with spaces.
    assert re.search(r"Replay bundles: +1 \(in ", done.stdout)
    assert sorted(path.name for path in (out / "replays").iterdir()) == ["wh_nav_bas_004"]


def test_a_report_folder_that_cannot_be_written_stops_before_the_install(tmp_path: Path) -> None:
    blocked = tmp_path / "a_file"
    blocked.write_text("", encoding="utf-8")

    done = _with_simsentry(tmp_path, "", "", REPORT_DIR=str(blocked / "out"))

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    assert f"The report directory is not writable: {blocked / 'out'}" in done.stderr
    assert "Installing SimSentry" not in done.stdout


def test_a_stop_no_line_of_the_script_names_exits_2(tmp_path: Path) -> None:
    """Under set -u a VERBOSE that is not a number stops the script with exit 1 and no message of its own."""
    done = _with_simsentry(tmp_path, "", "", VERBOSE="true")

    assert done.returncode == 2
    assert "The job stopped before a verdict." in done.stderr
    assert "Result: NO VERDICT  (exit 2)" in done.stdout


def _stop_in_the_summary(tmp_path: Path, code: int) -> subprocess.CompletedProcess:
    """Run with a report that lists a gate failure and a find that exits *code* in the summary."""
    stubs = {**_STUBS, "find": f"#!/bin/sh\nexit {code}\n"}
    stubs["simsentry"] = stubs["simsentry"].replace(
        _WRITES_THE_REPORT, _WRITES_THE_REPORT + _WRITES_A_BUNDLE
    )
    env = _script_env(tmp_path, [_gate_failure()], 1, stubs)
    return subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, timeout=60
    )


@pytest.mark.parametrize("code", [1, 2, 126, 127])
def test_a_stop_before_the_verdict_line_exits_2_even_with_a_failing_report(
    tmp_path: Path, code: int
) -> None:
    done = _stop_in_the_summary(tmp_path, code)

    assert done.returncode == 2
    assert "Result: NO VERDICT  (exit 2)" in done.stdout
    assert "NOT ALL PASSED" not in done.stdout


def test_a_command_killed_by_a_signal_before_the_verdict_keeps_its_code(tmp_path: Path) -> None:
    done = _stop_in_the_summary(tmp_path, 143)

    assert done.returncode == 143
    assert "NO VERDICT" not in done.stdout
    assert "NOT ALL PASSED" not in done.stdout


@pytest.mark.parametrize("report_format", ["json", "html", "all"])
def test_a_non_pass_under_another_report_format_still_exits_1(
    tmp_path: Path, report_format: str
) -> None:
    done = _with_simsentry(tmp_path, "", "", REPORT_FORMAT=report_format)

    assert done.returncode == 1
    assert "1 failed a gate" in done.stdout


def test_a_killed_run_keeps_its_code(tmp_path: Path) -> None:
    done = _with_simsentry(tmp_path, _WRITES_THE_REPORT, "", rc="137")

    assert done.returncode == 137
    assert "Result: UNEXPECTED ERROR  (exit 137)" in done.stdout
