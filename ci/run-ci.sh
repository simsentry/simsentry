#!/usr/bin/env bash
# SimSentry CI Runner
# Entry point for any CI that can run a Linux Docker job.
#
# Runs INSIDE the SimSentry CI Docker container where ROS 2 Humble, Gazebo
# Classic, Nav2, and TurtleBot3 are already installed.
#
# Usage:
#   ci/run-ci.sh                             # defaults: the seeds in /workspace/scenarios/seeds, JUnit output
#   SCENARIO_PATH=starter ci/run-ci.sh       # run the bundled 18-seed starter pack
#   SCENARIO_PATH=limits ci/run-ci.sh        # run the speed-limit suite (fails by design on a robot that does not cap its own speed)
#   SCENARIO_PATH=pro ci/run-ci.sh           # run the Pro suite (simsentry-pro must be installed)
#   SCENARIO_PATH=pro-limits ci/run-ci.sh    # run the Pro speed-limit suite (fails by design, like limits)
#   TAGS=zone_compliance ci/run-ci.sh        # filter by tag
#   SCENARIO_PATH=/workspace/my_seeds ci/run-ci.sh
#   SIMSENTRY_CONFIG=/workspace/simsentry.yaml ci/run-ci.sh  # your own robot and Nav2 parameters
#   VERBOSE=2 STRICT_VALIDATE=false ci/run-ci.sh
#   SIMSENTRY_VERSION=<version> ci/run-ci.sh # install that simsentry release (default: this script's release)
#
# Exit codes:
#   0: all scenarios passed
#   1: this run's report lists a scenario that did not pass; its JUnit type names the cause
#   2: no verdict: a check before the run, a command of this script, simsentry validate or
#      simsentry run stopped the job, or the run left no report that lists a scenario that
#      did not pass
#   3: SimSentry did not install, so no scenario ran
#   130: interrupted (the job was canceled). The reports list every selected scenario, and the
#        ones that did not finish as Interrupted errors
#   any other code: a signal killed the job or a command in it, or simsentry run could not start
set -euo pipefail

# --- Configuration: environment variables with sane defaults ---
SCENARIO_PATH="${SCENARIO_PATH:-/workspace/scenarios/seeds}"  # a seed directory or a built-in suite name
REPORT_DIR="${REPORT_DIR:-/workspace/output}"
REPORT_FORMAT="${REPORT_FORMAT:-junit}"
TAGS="${TAGS:-}"
TIMEOUT_S="${TIMEOUT_S:-}"
STRICT_VALIDATE="${STRICT_VALIDATE:-true}"
VERBOSE="${VERBOSE:-1}"
SIMSENTRY_CONFIG="${SIMSENTRY_CONFIG:-}"
SIMSENTRY_VERSION="${SIMSENTRY_VERSION:-0.1.0}"  # the simsentry release this script ships with
SIMSENTRY_VENV="${SIMSENTRY_VENV:-/opt/simsentry/venv}"  # SimSentry's own Python environment in the CI image
# The ROS setup script sets this to 0 when unset. Loopback keeps the job's ROS traffic in its container.
export ROS_LOCALHOST_ONLY=1

# Built-in suite names resolve inside the installed packages, so they are not
# directories on disk and the preflight path check skips them. "starter" is
# the bundled 18-seed starter pack. "limits" is the speed-limit suite, which
# fails by design on a robot that does not cap its own speed, as does the
# Pro sibling "pro-limits". "pro" and "pro-limits" need simsentry-pro
# installed.
_BUILTIN_SUITES="starter limits pro pro-limits"
is_builtin_suite() {
    local name="$1" s
    for s in $_BUILTIN_SUITES; do
        [[ "$name" == "$s" ]] && return 0
    done
    return 1
}

# --- Internal state ---
_XVFB_PID=""
_XVFB_STARTED_BY_US=false
_SIM_EXIT_CODE=0
_STAGE=setup
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Color support: disabled when stdout is not a terminal ---
if [[ -t 1 ]]; then
    _BOLD="\033[1m"
    _DIM="\033[2m"
    _RED="\033[31m"
    _GREEN="\033[32m"
    _YELLOW="\033[33m"
    _CYAN="\033[36m"
    _RESET="\033[0m"
else
    _BOLD="" _DIM="" _RED="" _GREEN="" _YELLOW="" _CYAN="" _RESET=""
fi

# --- Logging helpers ---
_ts() { date "+%H:%M:%S"; }

log_info()  { echo -e "${_DIM}[$(_ts)]${_RESET} ${_CYAN}▸${_RESET} $*"; }
log_ok()    { echo -e "${_DIM}[$(_ts)]${_RESET} ${_GREEN}✓${_RESET} $*"; }
log_warn()  { echo -e "${_DIM}[$(_ts)]${_RESET} ${_YELLOW}⚠${_RESET} $*" >&2; }
log_error() { echo -e "${_DIM}[$(_ts)]${_RESET} ${_RED}✗${_RESET} $*" >&2; }
log_phase() { echo -e "\n${_BOLD}${_CYAN}═══ $* ═══${_RESET}"; }

# --- Cleanup: always runs on EXIT (success, failure, or signal) ---
cleanup() {
    local ec=$?
    echo ""
    log_info "Cleaning up..."

    # Kill Xvfb if we started it
    if [[ "$_XVFB_STARTED_BY_US" == "true" ]] && [[ -n "$_XVFB_PID" ]]; then
        if kill -0 "$_XVFB_PID" 2>/dev/null; then
            log_info "Stopping Xvfb (PID $_XVFB_PID)"
            kill "$_XVFB_PID" 2>/dev/null || true
            wait "$_XVFB_PID" 2>/dev/null || true
        fi
    fi

    # Kill orphan gzserver processes (Gazebo can leave them running)
    if pgrep -x gzserver >/dev/null 2>&1; then
        log_warn "Killing orphan gzserver processes"
        pkill -9 -x gzserver 2>/dev/null || true
    fi

    # Also clean up any gzclient left behind
    if pgrep -x gzclient >/dev/null 2>&1; then
        pkill -9 -x gzclient 2>/dev/null || true
    fi

    # Kill any ros2 launch process left running
    if pgrep -f "ros2 launch" >/dev/null 2>&1; then
        log_warn "Killing orphan ros2 launch processes"
        pkill -9 -f "ros2 launch" 2>/dev/null || true
    fi

    log_info "Cleanup complete."

    # Exit 1 means a report that lists a non-pass, and only main's last line gives it.
    if [[ "$_STAGE" == install && $ec -gt 0 && $ec -lt 128 ]]; then
        log_error "SimSentry did not install, so no scenario ran. The message above reports the cause."
        exit 3
    fi
    if [[ "$_STAGE" != verdict && $ec -gt 0 && $ec -lt 128 ]]; then
        log_error "The job stopped before a verdict. The message above reports the cause."
        echo -e "  ${_BOLD}${_RED}Result: NO VERDICT${_RESET}  (exit 2)"
        exit 2
    fi
}
trap cleanup EXIT

# --- Pre-flight checks ---
preflight() {
    local fail=false

    # A kept workspace must not show an earlier job's report or bundles as this job's.
    if ! mkdir -p "$REPORT_DIR" || [[ ! -w "$REPORT_DIR" ]]; then
        log_error "The report directory is not writable: ${REPORT_DIR}"
        fail=true
    else
        rm -f "${REPORT_DIR}/simsentry_results.xml" "${REPORT_DIR}/summary.md" \
            "${REPORT_DIR}/simsentry_results.json" "${REPORT_DIR}/report.html"
        rm -rf "${REPORT_DIR}/replays"
    fi

    if ! is_builtin_suite "$SCENARIO_PATH" && [[ ! -d "$SCENARIO_PATH" ]]; then
        log_error "Scenario path does not exist: ${SCENARIO_PATH}"
        fail=true
    fi

    # ROS 2 must be sourced
    if ! command -v ros2 &>/dev/null; then
        log_error "ros2 not found on PATH. The container entrypoint must source the ROS 2 setup script."
        fail=true
    fi

    if [[ "$fail" == "true" ]]; then
        log_error "Pre-flight checks failed. Aborting."
        exit 2
    fi
}

# --- Xvfb management ---
ensure_display() {
    # If DISPLAY is set and an X server is responding, nothing to do
    if [[ -n "${DISPLAY:-}" ]]; then
        if xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; then
            log_ok "X server already running on ${DISPLAY}"
            return 0
        fi
    fi

    # Start Xvfb on a free display
    local display_num=99
    while [[ -e "/tmp/.X${display_num}-lock" ]]; do
        display_num=$((display_num + 1))
        if [[ $display_num -gt 199 ]]; then
            log_error "Could not find a free display number for Xvfb"
            exit 2
        fi
    done

    log_info "Starting Xvfb on :${display_num}"
    Xvfb ":${display_num}" -screen 0 1280x1024x24 -ac +extension GLX +render -noreset &
    _XVFB_PID=$!
    _XVFB_STARTED_BY_US=true
    export DISPLAY=":${display_num}"

    # Wait for Xvfb to be ready (up to 10 seconds)
    local attempts=0
    while ! xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; do
        sleep 0.5
        attempts=$((attempts + 1))
        if [[ $attempts -ge 20 ]]; then
            log_error "Xvfb failed to start within 10 seconds"
            exit 2
        fi
    done

    log_ok "Xvfb ready on ${DISPLAY} (PID ${_XVFB_PID})"
}

# --- Discover simsentry.yaml config file ---
# Uses SIMSENTRY_CONFIG if set, otherwise auto-discovers in /workspace.
_CONFIG_FILE=""

discover_config() {
    if [[ -n "$SIMSENTRY_CONFIG" ]]; then
        if [[ ! -f "$SIMSENTRY_CONFIG" ]]; then
            log_error "SIMSENTRY_CONFIG points to a file that does not exist: ${SIMSENTRY_CONFIG}"
            exit 2
        fi
        _CONFIG_FILE="$SIMSENTRY_CONFIG"
        log_ok "Using config from SIMSENTRY_CONFIG: ${_CONFIG_FILE}"
        return
    fi

    # Auto-discover in /workspace
    for candidate in /workspace/simsentry.yaml /workspace/simsentry.yml; do
        if [[ -f "$candidate" ]]; then
            _CONFIG_FILE="$candidate"
            log_ok "Auto-discovered config: ${_CONFIG_FILE}"
            return
        fi
    done

    log_info "SIMSENTRY_CONFIG is empty and /workspace has no simsentry.yaml or simsentry.yml, so the script passes no --config"
}

# --- Install SimSentry ---
install_simsentry() {
    local installer="${SIMSENTRY_VENV%/*}/bin/simsentry-install"
    local constraints="${SIMSENTRY_VENV%/*}/constraints.txt"
    # --python keeps a pip config file's python setting from pointing the check at another interpreter.
    local pip=("${SIMSENTRY_VENV}/bin/pip" --python "${SIMSENTRY_VENV}/bin/python3")
    local in_env=true
    if [[ ! -x "$installer" ]]; then
        pip=(pip)
        in_env=false
        log_info "No simsentry-install at ${installer}: installing with the pip on PATH"
    fi
    # cli.py marks a SimSentry checkout, which wins so a CI run of the SimSentry repo tests its own code.
    if [[ -f /workspace/src/simsentry/cli.py ]]; then
        log_info "Installing SimSentry from source at /workspace/src"
        if $in_env; then
            # pip gives -c only to the install, so the editable build needs the pins as its build constraint.
            if ! "$installer" --build-constraint "$constraints" --no-deps -e /workspace/src 2>&1; then
                log_warn "simsentry-install --no-deps failed, retrying with full deps..."
                "$installer" --build-constraint "$constraints" -e /workspace/src 2>&1
            fi
        elif ! pip install -e /workspace/src --quiet --no-deps 2>&1; then
            log_warn "pip install --no-deps failed, retrying with full deps..."
            pip install -e /workspace/src --quiet 2>&1
        fi
        check_installed
        log_ok "SimSentry installed (editable)"
    else
        local installed
        installed="$("${pip[@]}" show simsentry 2>/dev/null | sed -n 's/^Version: //p')" || true
        if [[ "$installed" == "$SIMSENTRY_VERSION" ]]; then
            log_info "SimSentry ${SIMSENTRY_VERSION} is already installed"
        else
            log_info "Installing SimSentry ${SIMSENTRY_VERSION} with pip"
        fi
        if $in_env; then
            "$installer" "simsentry==${SIMSENTRY_VERSION}"
        else
            pip install --quiet "simsentry==${SIMSENTRY_VERSION}"
        fi
        check_installed "$SIMSENTRY_VERSION"
        log_ok "SimSentry ${SIMSENTRY_VERSION} installed"
    fi
}

# pip exits 0 on a setting that puts SimSentry somewhere else, so read what the job will run.
check_installed() {
    local want="${1:-}" running release
    # FORCE_COLOR puts color codes inside the version text.
    running="$(simsentry version 2>/dev/null | sed -E $'s/\x1b\\[[0-9;]*m//g')" || running=""
    if [[ -z "$running" ]]; then
        log_error "pip finished, but simsentry does not run from PATH."
        exit 3
    fi
    release="${running#SimSentry v}"
    release="${release%%,*}"
    if [[ "$running" != "SimSentry v"* || ( -n "$want" && "$release" != "$want" ) ]]; then
        log_error "pip finished, but simsentry reports '${running}', not ${want}."
        exit 3
    fi
}

# --- Build CLI flags from environment variables ---
build_verbose_flags() {
    local v_flags=""
    local v_count="${VERBOSE}"
    if [[ "$v_count" -ge 1 ]]; then
        v_flags="-"
        for ((i = 0; i < v_count && i < 3; i++)); do
            v_flags+="v"
        done
    fi
    echo "$v_flags"
}

# --- Phase 1: validate ---
phase_validate() {
    log_phase "Phase 1: Validate Seeds"

    local cmd=(simsentry validate --suite "$SCENARIO_PATH")

    if [[ -n "$_CONFIG_FILE" ]]; then
        cmd+=(--config "$_CONFIG_FILE")
    fi

    if [[ "${STRICT_VALIDATE}" == "true" ]]; then
        cmd+=(--strict)
        log_info "Strict validation enabled (SDF + map generation checks)"
    fi

    local v_flags
    v_flags="$(build_verbose_flags)"
    if [[ -n "$v_flags" ]]; then
        cmd+=("$v_flags")
    fi

    log_info "Running: ${cmd[*]}"
    echo ""

    local val_exit=0
    "${cmd[@]}" || val_exit=$?

    if [[ $val_exit -ne 0 ]]; then
        log_error "Seed validation failed (exit code ${val_exit})"
        echo ""
        if [[ $val_exit -eq 1 ]]; then
            log_error "Fix the seed file, SCENARIO_PATH or robot setting that the messages above report, then run the job again."
            log_error "See: simsentry validate --suite ${SCENARIO_PATH} --strict -vv"
        elif [[ $val_exit -eq 2 ]]; then
            log_error "simsentry validate stopped before it read the seeds. Its message above reports the cause."
        fi
        exit 2
    fi

    log_ok "All seeds validated successfully"
}

# --- Phase 2: simulate ---
phase_simulate() {
    log_phase "Phase 2: Run Simulations"

    local cmd=(
        simsentry run
        --suite "$SCENARIO_PATH"
        --report "$REPORT_DIR"
        --format "$REPORT_FORMAT"
        --headless  # The flag wins over headless: false in a simsentry.yaml.
    )

    # Optional: project config
    if [[ -n "$_CONFIG_FILE" ]]; then
        cmd+=(--config "$_CONFIG_FILE")
    fi

    # Optional: tag filter
    if [[ -n "$TAGS" ]]; then
        cmd+=(--tags "$TAGS")
        log_info "Tag filter: ${TAGS}"
    fi

    # Optional: timeout override
    if [[ -n "$TIMEOUT_S" ]]; then
        cmd+=(--timeout "$TIMEOUT_S")
        log_info "Timeout override: ${TIMEOUT_S}s per scenario"
    fi

    # Verbosity
    local v_flags
    v_flags="$(build_verbose_flags)"
    if [[ -n "$v_flags" ]]; then
        cmd+=("$v_flags")
    fi

    log_info "Running: ${cmd[*]}"
    echo ""

    # bash does not pass a signal on to a command it waits for, so a canceled
    # job's SIGINT or SIGTERM would never reach `simsentry run`, which would
    # keep running with every process it started. Run it in the background and
    # send the signal on. It then stops what it started and writes its reports.
    "${cmd[@]}" &
    local sim_pid=$!
    trap 'kill -TERM "$sim_pid" 2>/dev/null' INT TERM
    local sim_rc=0
    wait "$sim_pid" || sim_rc=$?
    # A trapped signal ends the wait early; wait again for the run's own exit.
    while kill -0 "$sim_pid" 2>/dev/null; do
        sim_rc=0
        wait "$sim_pid" || sim_rc=$?
    done
    trap - INT TERM
    _SIM_EXIT_CODE=$sim_rc

    echo ""
    if [[ $_SIM_EXIT_CODE -eq 0 ]]; then
        log_ok "All scenarios passed"
    else
        log_info "simsentry run exited with code ${_SIM_EXIT_CODE}."
    fi
}

# --- Outcome counts from the JUnit report ---
# The JUnit writer escapes quotes, newlines and "<" inside messages, so each
# opening tag is one line and no message text can match these patterns.
count_outcomes() {
    local file="$1" gate robot timeout error
    gate="$(grep -c '<failure [^>]*type="GateFailed"' "$file" 2>/dev/null)" || gate=0
    robot="$(grep -cE '<error [^>]*type="(RobotRefused|RobotOutOfEnvelope)"' "$file" 2>/dev/null)" || robot=0
    # A setup timeout is an <error> in JUnit, but result.json and summary.md
    # count it as a timeout, and so does this line.
    timeout="$(grep -cE '<(failure [^>]*type="Timeout"|error [^>]*type="SetupTimeout")' "$file" 2>/dev/null)" || timeout=0
    error="$(grep -cE '<error [^>]*type="(InfrastructureError|ConfigError|GateInconclusive|Interrupted)"' "$file" 2>/dev/null)" || error=0
    echo "${gate} failed a gate, ${robot} ended because the run refused the robot or found it too wide for the seed, ${timeout} timed out, ${error} errored with no robot verdict"
}

# --- Phase 3: report summary ---
phase_report() {
    log_phase "Phase 3: Report Summary"

    # Every report format writes the JUnit report, at this path.
    local junit_file="${REPORT_DIR}/simsentry_results.xml"
    if [[ -f "$junit_file" ]]; then
        log_ok "JUnit report: ${junit_file}"
        local file_size
        file_size="$(wc -c < "$junit_file" 2>/dev/null || echo "?")"
        log_info "  Size: ${file_size} bytes"
    else
        log_warn "No JUnit XML found in ${REPORT_DIR}"
    fi

    # simsentry run also exits 1 on stops that reach no scenario.
    if [[ $_SIM_EXIT_CODE -eq 1 ]] && ! grep -qE '<(failure|error) ' "$junit_file" 2>/dev/null; then
        _SIM_EXIT_CODE=2
    fi

    # The markdown run summary holds the headline verdict, a table of failed
    # gates, and replay commands. It is ready to paste into a PR or MR
    # comment.
    if [[ -f "${REPORT_DIR}/summary.md" ]]; then
        log_ok "Run summary: ${REPORT_DIR}/summary.md"
    fi

    local replay_dir="${REPORT_DIR}/replays"
    if [[ -d "$replay_dir" ]]; then
        local bundle_count
        bundle_count="$(find "$replay_dir" -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)"
        log_info "Replay bundles: ${bundle_count} (in ${replay_dir})"
    fi

    # List the failing seeds recorded in the JUnit XML
    if [[ -f "$junit_file" ]]; then
        local failures
        failures="$(grep -c '<failure' "$junit_file" 2>/dev/null)" || failures=0
        local errors
        errors="$(grep -c '<error' "$junit_file" 2>/dev/null)" || errors=0

        if [[ "$failures" -gt 0 || "$errors" -gt 0 ]]; then
            echo ""
            log_error "Seeds that did not pass:"
            # Print the name attribute of each test case that failed or errored.
            # The match needs the space before name=, because classname= also ends in it.
            grep -B1 '<failure\|<error' "$junit_file" 2>/dev/null \
                | grep '<testcase ' \
                | sed -E 's/.*<testcase[^>]*[[:space:]]name="([^"]+)".*/  ✗ \1/' \
                | while IFS= read -r line; do
                    echo -e "  ${_RED}${line}${_RESET}"
                done
        fi
    fi

    # Final exit code summary
    echo ""
    echo -e "${_DIM}─────────────────────────────────────────────${_RESET}"
    case $_SIM_EXIT_CODE in
        0)
            echo -e "  ${_BOLD}${_GREEN}Result: ALL PASSED${_RESET}  (exit 0)"
            ;;
        1)
            echo -e "  ${_BOLD}${_RED}Result: NOT ALL PASSED${_RESET}  (exit 1)"
            echo -e "  $(count_outcomes "$junit_file")"
            ;;
        2)
            echo -e "  ${_BOLD}${_RED}Result: NO VERDICT${_RESET}  (exit 2)"
            echo -e "  simsentry run stopped before any scenario had a result. Its message above reports the cause."
            ;;
        130)
            echo -e "  ${_BOLD}${_RED}Result: INTERRUPTED${_RESET}  (exit 130)"
            if [[ -f "$junit_file" ]]; then
                echo -e "  $(count_outcomes "$junit_file")"
            fi
            ;;
        *)
            echo -e "  ${_BOLD}${_RED}Result: UNEXPECTED ERROR${_RESET}  (exit ${_SIM_EXIT_CODE})"
            ;;
    esac
    echo -e "${_DIM}─────────────────────────────────────────────${_RESET}"
}

# --- Startup banner ---
print_banner() {
    # Read the version from the installed package, or fall back
    local version
    version="$(simsentry version 2>/dev/null || echo "unknown")"

    echo ""
    echo -e "${_BOLD}${_CYAN}╔═══════════════════════════════════════════════╗${_RESET}"
    echo -e "${_BOLD}${_CYAN}║           SimSentry CI Runner                 ║${_RESET}"
    echo -e "${_BOLD}${_CYAN}╚═══════════════════════════════════════════════╝${_RESET}"
    echo ""
    echo -e "  ${_DIM}Version       :${_RESET} ${version}"
    echo -e "  ${_DIM}Config        :${_RESET} ${_CONFIG_FILE:-"(no --config)"}"
    echo -e "  ${_DIM}Scenario path :${_RESET} ${SCENARIO_PATH}"
    echo -e "  ${_DIM}Report dir    :${_RESET} ${REPORT_DIR}"
    echo -e "  ${_DIM}Report format :${_RESET} ${REPORT_FORMAT}"
    echo -e "  ${_DIM}Tags          :${_RESET} ${TAGS:-"(all)"}"
    echo -e "  ${_DIM}Timeout       :${_RESET} ${TIMEOUT_S:-"(seed-defined)"}"
    echo -e "  ${_DIM}Strict        :${_RESET} ${STRICT_VALIDATE}"
    echo -e "  ${_DIM}Verbosity     :${_RESET} ${VERBOSE}"
    echo -e "  ${_DIM}ROS distro    :${_RESET} ${ROS_DISTRO:-"unknown"}"
    echo ""
}

# --- Main ---
main() {
    preflight
    discover_config
    ensure_display
    _STAGE=install
    install_simsentry
    _STAGE=setup
    print_banner
    phase_validate
    phase_simulate
    phase_report

    _STAGE=verdict
    exit "$_SIM_EXIT_CODE"
}

main "$@"
