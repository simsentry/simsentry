# SPDX-License-Identifier: MIT
"""Tests for ``ros2`` CLI calls that read the ROS graph with a node of their own."""

from __future__ import annotations

import logging
import signal
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from simsentry.adapters.ros2_graph import (
    CALL_INTERRUPT_GRACE_S,
    DISCOVERY_SPIN_S,
    GRAPH_QUERY_TIMEOUT_S,
    PublisherQosLookup,
    publisher_qos_flags,
    stop_ros2_call,
)

_MOD = "simsentry.adapters.ros2_graph"
_OWN_DISCOVERY = ("--spin-time", str(DISCOVERY_SPIN_S))


def _endpoint(kind: str, reliability: str, durability: str, node: str = "gazebo") -> str:
    return (
        f"Node name: {node}\n"
        "Node namespace: /\n"
        "Topic type: nav_msgs/msg/Odometry\n"
        f"Endpoint type: {kind}\n"
        "GID: 01.0f.5b.1c.2d.00.6b.f1.01.00.00.00.00.00.3c.03.00.00.00.00.00.00.00.00\n"
        "QoS profile:\n"
        f"  Reliability: {reliability}\n"
        f"  Durability: {durability}\n"
        "  Lifespan: 9223372036854775807 nanoseconds\n"
        "  Deadline: 9223372036854775807 nanoseconds\n"
        "  Liveliness: AUTOMATIC\n"
        "  Liveliness lease duration: 9223372036854775807 nanoseconds\n"
    )


def _topic_info(publishers: list[str], subscriptions: list[str] | None = None) -> str:
    subscriptions = subscriptions or []
    return (
        "Type: nav_msgs/msg/Odometry\n\n"
        f"Publisher count: {len(publishers)}\n\n"
        + "\n".join(publishers)
        + f"\nSubscription count: {len(subscriptions)}\n\n"
        + "\n".join(subscriptions)
    )


def _flags(reliability: str, durability: str) -> tuple[str, ...]:
    return ("--qos-reliability", reliability, "--qos-durability", durability)


class TestPublisherQosFlags:
    """The flags follow the rule the echo verb applies to the publishers it sees."""

    def test_one_reliable_volatile_publisher(self) -> None:
        info = _topic_info([_endpoint("PUBLISHER", "RELIABLE", "VOLATILE")])
        assert publisher_qos_flags(info) == _flags("reliable", "volatile")

    def test_one_best_effort_publisher(self) -> None:
        info = _topic_info([_endpoint("PUBLISHER", "BEST_EFFORT", "VOLATILE")])
        assert publisher_qos_flags(info) == _flags("best_effort", "volatile")

    def test_a_latched_publisher(self) -> None:
        info = _topic_info([_endpoint("PUBLISHER", "RELIABLE", "TRANSIENT_LOCAL")])
        assert publisher_qos_flags(info) == _flags("reliable", "transient_local")

    def test_mixed_publishers_take_the_qos_every_one_serves(self) -> None:
        info = _topic_info(
            [
                _endpoint("PUBLISHER", "RELIABLE", "TRANSIENT_LOCAL"),
                _endpoint("PUBLISHER", "BEST_EFFORT", "VOLATILE", node="relay"),
            ]
        )
        assert publisher_qos_flags(info) == _flags("best_effort", "volatile")

    def test_a_subscription_does_not_count(self) -> None:
        info = _topic_info(
            [_endpoint("PUBLISHER", "RELIABLE", "VOLATILE")],
            [_endpoint("SUBSCRIPTION", "BEST_EFFORT", "VOLATILE", node="reader")],
        )
        assert publisher_qos_flags(info) == _flags("reliable", "volatile")

    @pytest.mark.parametrize("info", ["", _topic_info([])])
    def test_no_publisher_is_the_echo_verbs_default(self, info: str) -> None:
        assert publisher_qos_flags(info) == _flags("best_effort", "volatile")


class TestPublisherQosLookup:
    def _lookup_process(self, output: str, returncode: int = 0) -> MagicMock:
        return MagicMock(returncode=returncode, **{"communicate.return_value": (output, None)})

    @patch(f"{_MOD}.subprocess.Popen")
    def test_the_lookup_reads_the_graph_with_its_own_node(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = self._lookup_process(
            _topic_info([_endpoint("PUBLISHER", "RELIABLE", "VOLATILE")])
        )
        lookup = PublisherQosLookup("/odom", {"ROS_DOMAIN_ID": "52", "PATH": "/opt/ros/bin"})

        assert lookup.echo_flags() == _flags("reliable", "volatile")

        assert mock_popen.call_args.args[0] == [
            "ros2",
            "topic",
            "info",
            "-v",
            "--no-daemon",
            "--spin-time",
            str(DISCOVERY_SPIN_S),
            "/odom",
        ]
        assert mock_popen.call_args.kwargs["env"]["ROS_DOMAIN_ID"] == "52"
        assert "start_new_session" not in mock_popen.call_args.kwargs

    @patch(f"{_MOD}.subprocess.Popen")
    def test_one_lookup_serves_every_ask(self, mock_popen: MagicMock) -> None:
        mock_popen.return_value = self._lookup_process(
            _topic_info([_endpoint("PUBLISHER", "RELIABLE", "VOLATILE")])
        )
        lookup = PublisherQosLookup("/odom")

        lookup.start()
        lookup.start()
        assert lookup.echo_flags() == lookup.echo_flags()

        mock_popen.assert_called_once()
        mock_popen.return_value.communicate.assert_called_once_with(timeout=GRAPH_QUERY_TIMEOUT_S)

    @patch(f"{_MOD}.subprocess.Popen")
    def test_a_lookup_that_does_not_end_leaves_the_echo_the_same_discovery(
        self, mock_popen: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = MagicMock()
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd="ros2", timeout=GRAPH_QUERY_TIMEOUT_S),
            ("", None),
        ]
        mock_popen.return_value = proc
        lookup = PublisherQosLookup("/scan")

        with caplog.at_level(logging.WARNING, logger=_MOD):
            assert lookup.echo_flags() == _OWN_DISCOVERY

        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.kill.assert_not_called()
        assert "Could not look up the publishers of /scan, so" in caplog.text
        assert "selects its QoS itself after a 5 s spin" in caplog.text

    @patch(f"{_MOD}.subprocess.Popen")
    def test_a_lookup_that_exits_with_an_error_leaves_the_echo_the_same_discovery(
        self, mock_popen: MagicMock
    ) -> None:
        mock_popen.return_value = self._lookup_process("", returncode=1)

        assert PublisherQosLookup("/scan").echo_flags() == _OWN_DISCOVERY

    @patch(f"{_MOD}.subprocess.Popen", side_effect=FileNotFoundError("ros2"))
    def test_a_lookup_that_cannot_start_leaves_the_echo_the_same_discovery(
        self, _mock_popen: MagicMock
    ) -> None:
        assert PublisherQosLookup("/scan").echo_flags() == _OWN_DISCOVERY

    @patch(f"{_MOD}.subprocess.Popen")
    def test_close_interrupts_a_running_lookup(self, mock_popen: MagicMock) -> None:
        lookup = PublisherQosLookup("/odom")
        lookup.start()

        lookup.close()
        lookup.close()

        mock_popen.return_value.send_signal.assert_called_once_with(signal.SIGINT)
        mock_popen.return_value.kill.assert_not_called()


class TestStopRos2Call:
    def test_a_call_that_ends_on_sigint_is_not_killed(self) -> None:
        proc = MagicMock(**{"communicate.return_value": ("", None)})

        stop_ros2_call(proc)

        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.communicate.assert_called_once_with(timeout=CALL_INTERRUPT_GRACE_S)
        proc.kill.assert_not_called()

    def test_a_call_that_outlives_its_grace_is_killed(self) -> None:
        proc = MagicMock()
        proc.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd="ros2", timeout=CALL_INTERRUPT_GRACE_S),
            ("", None),
        ]

        stop_ros2_call(proc)

        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.kill.assert_called_once_with()

    def test_an_interrupt_during_the_grace_still_kills_the_call(self) -> None:
        proc = MagicMock(**{"communicate.side_effect": KeyboardInterrupt()})

        with pytest.raises(KeyboardInterrupt):
            stop_ros2_call(proc)

        proc.kill.assert_called_once_with()
