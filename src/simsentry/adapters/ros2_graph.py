# SPDX-License-Identifier: MIT
"""``ros2`` CLI calls that read the ROS graph with a node of their own.

A ``ros2`` call that queries the ros2 daemon depends on a process the run
does not own. A call that passes :data:`NO_DAEMON_FLAG` makes its own node
and reads the graph that node discovered, which takes the call
:data:`DISCOVERY_SPIN_S` to be sure of.

Pure stdlib; no ``rclpy``.
"""

from __future__ import annotations

import logging
import re
import signal
import subprocess
from collections.abc import Mapping

from simsentry.adapters.process_group import run_command, subprocess_environment

logger = logging.getLogger(__name__)

NO_DAEMON_FLAG: str = "--no-daemon"

# Fast DDS announces a participant every 3 s and its endpoints with a 1 s
# heartbeat. A new participant whose prompt reply is lost hears the next
# announcement, so a shorter read misses a live publisher. The last second
# is for a loaded host.
DISCOVERY_SPIN_S: float = 5.0
GRAPH_QUERY_TIMEOUT_S: float = 20.0
# An interrupted lifecycle service call exited within 0.5 s on both distros.
CALL_INTERRUPT_GRACE_S: float = 3.0

# With no QoS flag the echo applies publisher_qos_flags's rule after its own spin time.
_OWN_DISCOVERY_FLAGS: tuple[str, ...] = ("--spin-time", str(DISCOVERY_SPIN_S))

_ENDPOINT_TYPE_RE = re.compile(r"^Endpoint type:\s*(\S+)\s*$")
_RELIABILITY_RE = re.compile(r"^\s*Reliability:\s*(\S+)\s*$")
_DURABILITY_RE = re.compile(r"^\s*Durability:\s*(\S+)\s*$")


def publisher_qos_flags(topic_info: str) -> tuple[str, ...]:
    """Return the ``ros2 topic echo`` QoS flags that match the publishers ``ros2 topic info -v`` listed.

    The flags follow the rule the echo verb applies to the publishers it
    sees: reliable when every publisher is, transient local when every
    publisher is, and best effort and volatile when there is none.

    Args:
        topic_info: The verbose output of ``ros2 topic info`` for one topic.

    Returns:
        ``--qos-reliability`` and ``--qos-durability`` with their values.
    """
    publishers: list[dict[str, str]] = []
    endpoint: dict[str, str] | None = None
    for line in topic_info.splitlines():
        endpoint_type = _ENDPOINT_TYPE_RE.match(line)
        if endpoint_type:
            endpoint = {} if endpoint_type.group(1) == "PUBLISHER" else None
            if endpoint is not None:
                publishers.append(endpoint)
            continue
        if endpoint is None:
            continue
        reliability = _RELIABILITY_RE.match(line)
        if reliability:
            endpoint["reliability"] = reliability.group(1)
        durability = _DURABILITY_RE.match(line)
        if durability:
            endpoint["durability"] = durability.group(1)
    reliable = bool(publishers) and all(p.get("reliability") == "RELIABLE" for p in publishers)
    latched = bool(publishers) and all(p.get("durability") == "TRANSIENT_LOCAL" for p in publishers)
    return (
        "--qos-reliability",
        "reliable" if reliable else "best_effort",
        "--qos-durability",
        "transient_local" if latched else "volatile",
    )


def stop_ros2_call(proc: subprocess.Popen) -> None:
    """End a ``ros2`` call that still runs: SIGINT, then SIGKILL after a grace.

    Args:
        proc: The call, which may already have exited.
    """
    # No SIGTERM step, because a ros2 call that waits on a service catches it.
    proc.send_signal(signal.SIGINT)
    try:
        proc.communicate(timeout=CALL_INTERRUPT_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
    except BaseException:
        proc.kill()
        raise


class PublisherQosLookup:
    """Read one topic's publishers from the graph, for the QoS a reader of the topic subscribes with.

    Args:
        topic: The topic to look up.
        env: The environment the lookup runs in, which sets the ROS domain.
            ``None`` inherits this process's.
    """

    def __init__(self, topic: str, env: Mapping[str, str] | None = None) -> None:
        self._topic = topic
        self._env = subprocess_environment(env)
        self._proc: subprocess.Popen | None = None
        self._flags: tuple[str, ...] | None = None

    def start(self) -> None:
        """Start the lookup, unless it already ran. A lookup that cannot start leaves the QoS to the echo, after the same spin."""
        if self._proc is not None or self._flags is not None:
            return
        cmd = [
            "ros2",
            "topic",
            "info",
            "-v",
            NO_DAEMON_FLAG,
            "--spin-time",
            str(DISCOVERY_SPIN_S),
            self._topic,
        ]
        try:
            self._proc = subprocess.Popen(
                run_command(cmd, self._env),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                env=self._env,
            )
        except OSError as exc:
            logger.warning("Could not look up the publishers of %s: %s", self._topic, exc)
            self._flags = _OWN_DISCOVERY_FLAGS

    def echo_flags(self) -> tuple[str, ...]:
        """Return the QoS flags for an echo of the topic, waiting for the lookup to end.

        Returns:
            The flags :func:`publisher_qos_flags` gives. When the lookup did
            not answer within :data:`GRAPH_QUERY_TIMEOUT_S`, ``--spin-time``
            with :data:`DISCOVERY_SPIN_S`, so the echo picks its QoS itself
            after the same spin.
        """
        self.start()
        if self._flags is not None:
            return self._flags
        proc, self._proc = self._proc, None
        try:
            output, _ = proc.communicate(timeout=GRAPH_QUERY_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            stop_ros2_call(proc)
            output = None
        if output is None or proc.returncode != 0:
            logger.warning(
                "Could not look up the publishers of %s, so its subscriber selects its QoS itself "
                "after a %.0f s spin",
                self._topic,
                DISCOVERY_SPIN_S,
            )
            self._flags = _OWN_DISCOVERY_FLAGS
        else:
            self._flags = publisher_qos_flags(output)
            logger.info("Subscribers to %s use %s", self._topic, " ".join(self._flags))
        return self._flags

    def close(self) -> None:
        """End a lookup that is still running."""
        proc, self._proc = self._proc, None
        if proc is not None:
            stop_ros2_call(proc)
