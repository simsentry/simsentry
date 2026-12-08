# SPDX-License-Identifier: MIT
"""Tests for simsentry.dds_profile: the Fast DDS profile of every launched process.

Covers:
- The shipped profile parses, declares the writer profile named "service"
  with the response window, and one default participant profile whose
  send buffer pool may grow. It sets nothing else.
- A user's file keeps every byte and gains only what it lacks: the pool in
  its last default participant profile (or a new one), the window in its
  "service" writer profile (or a new one, copied from the default writer
  profile when there is one). A smaller window or a pool kept from growing
  is raised. A file with both settings is used as it is.
- The default participant profile is the one Fast DDS takes: the last
  marked is_default_profile whose profile_name no earlier profile holds. A
  participant profile with a setting twice is refused, as Fast DDS refuses it.
- Under ROS_LOCALHOST_ONLY=1, each UDPv4 or UDPv6 transport the default
  participant profile names gets the loopback address as its only
  whitelist entry, every other whitelist is replaced, and its <interfaces>
  is taken out. A builtinTransports value that adds UDP is taken out, SHM
  and NONE stay, and any other text is refused. TCP and shared memory
  transports, and a transport the profile does not name, stay as written.
- The file is read as tinyxml2 reads it: a DOCTYPE line, an unknown entity,
  a capitalized boolean and a byte outside UTF-8 load. A file Fast DDS
  cannot load, or one with no profiles element, is refused with the
  variable and the file named.
- apply_dds_profile_env points the env at the shipped file, a user's file
  that holds both settings, or a copy of the user's file, and a second call
  changes nothing.
- gzserver's copy raises listenSocketBufferSize to half a 5 MiB segment
  while the built-in transports are on, and under ROS_LOCALHOST_ONLY=1
  holds the two transports rmw_fastrtps would add, with that segment, the
  variable then removed from gzserver's env. A file with its own transports
  keeps them, its UDP ones on the loopback address under the variable.
- With a receive buffer, the copy gives each UDPv4 or UDPv6 transport the
  default participant profile names that receiveBufferSize, raising the
  last one when it is smaller, and a built-in UDPv4 or UDPv6 mode that
  listenSocketBufferSize. Values are read as Fast DDS 2.14 reads them, past
  a comment and with each ${NAME} resolved from the env. TCP, shared
  memory and unnamed transports, built-in modes with shared memory and a
  sockets_size, get none.
"""

from __future__ import annotations

import difflib
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from simsentry.dds_profile import (
    DDS_PROFILE_ENV,
    FAST_DDS_RMW,
    GZSERVER_SEGMENT_BYTES,
    ISAAC_RECEIVE_BUFFER_BYTES,
    LOCALHOST_ONLY_ENV,
    LOCALHOST_SETTING,
    POOL_SETTING,
    RMW_ASSERT_ENV,
    RMW_ENV,
    RMW_LOAD_CHECK,
    SEGMENT_SETTING,
    SERVICE_RESPONSE_WINDOW_S,
    SHELL_RMW_ENV,
    WINDOW_SETTING,
    DdsProfileError,
    apply_dds_profile_env,
    apply_gzserver_dds_profile_env,
    check_fast_dds_loads,
    find_shm_fallback,
    merge_dds_profile,
    merge_gzserver_dds_profile,
    merge_receive_buffer_dds_profile,
    profile_path,
    replaced_rmw_text,
)

_NS = {"dds": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
_FIXTURES = Path(__file__).parent / "fixtures" / "dds_profiles"


def _fixture(name: str) -> bytes:
    return (_FIXTURES / name).read_bytes()


def _profiles(data: bytes) -> ET.Element:
    """Return the profiles element Fast DDS would extract, parsed with the namespace stripped."""
    body = data[data.index(b"<profiles") :]
    body = body[: body.index(b"</profiles>") + len(b"</profiles>")]
    root = ET.fromstring(body.decode("utf-8"))
    for element in root.iter():
        element.tag = element.tag.split("}")[-1]
    return root


def _default_participant(profiles: ET.Element) -> ET.Element:
    defaults = [p for p in profiles.findall("participant") if p.get("is_default_profile") == "true"]
    return defaults[-1]


def _pool_grows(data: bytes) -> bool:
    dynamic = _default_participant(_profiles(data)).find("rtps/allocation/send_buffers/dynamic")
    return dynamic is not None and dynamic.text == "true"


def _window_s(data: bytes) -> float:
    writers = [
        w
        for w in list(_profiles(data))
        if w.tag in ("data_writer", "publisher") and w.get("profile_name") == "service"
    ]
    blocking = writers[0].find("qos/reliability/max_blocking_time")
    return int(blocking.find("sec").text) + int(blocking.find("nanosec").text) / 1e9


def _changes(original: bytes, merged: bytes) -> list[str]:
    matcher = difflib.SequenceMatcher(None, original, merged, autojunk=False)
    return [op for op, *_ in matcher.get_opcodes() if op != "equal"]


def _loopback(transport_id: str, address: str = "127.0.0.1") -> str:
    return f"{address} as the only interface address of its transport {transport_id}"


def _whitelist(data: bytes, transport_id: str) -> list[str | None]:
    """Return every address Fast DDS adds to the whitelist of the first descriptor of *transport_id*."""
    descriptors = _profiles(data).findall("transport_descriptors/transport_descriptor")
    descriptor = next(d for d in descriptors if d.findtext("transport_id") == transport_id)
    return [a.text for a in descriptor.findall("interfaceWhiteList/address")]


def _builtin_phrase(values: str) -> str:
    return (
        f"the transports rmw_fastrtps uses under {LOCALHOST_ONLY_ENV}=1 in place of the file's "
        f"<builtinTransports> {values}"
    )


class TestProfileFile:
    """The shipped XML says what rmw_fastrtps needs it to say."""

    def test_profile_ships_and_parses(self):
        assert profile_path().is_file()
        ET.parse(profile_path())

    def test_declares_the_service_writer_profile(self):
        root = ET.parse(profile_path()).getroot()
        writers = root.findall(".//dds:data_writer", _NS)
        assert [w.get("profile_name") for w in writers] == ["service"]

    def test_window_matches_the_constant(self):
        root = ET.parse(profile_path()).getroot()
        blocking = root.find(".//dds:max_blocking_time", _NS)
        sec = int(blocking.find("dds:sec", _NS).text)
        nanosec = int(blocking.find("dds:nanosec", _NS).text)
        assert sec + nanosec / 1e9 == SERVICE_RESPONSE_WINDOW_S

    def test_send_buffers_may_grow_in_the_default_participant_profile(self):
        root = ET.parse(profile_path()).getroot()
        participants = root.findall(".//dds:participant", _NS)
        assert [p.get("is_default_profile") for p in participants] == ["true"]
        dynamic = participants[0].find("dds:rtps/dds:allocation/dds:send_buffers/dds:dynamic", _NS)
        assert dynamic is not None and dynamic.text == "true"

    def test_sets_no_transport_or_history_policy(self):
        text = profile_path().read_text(encoding="utf-8")
        for policy in ("transport_descriptor", "<userTransports", "<history", "<durability"):
            assert policy not in text
        root = ET.parse(profile_path()).getroot()
        rtps = root.find(".//dds:participant/dds:rtps", _NS)
        assert [child.tag.split("}")[1] for child in rtps] == ["allocation"]

    def test_shipped_file_holds_both_settings(self):
        path = profile_path()
        merge = merge_dds_profile(path.read_bytes(), path.name, False)
        assert merge.added == []
        assert merge.data == path.read_bytes()


class TestMergeAddsOnlyWhatIsMissing:
    """Every byte of the user's file stays, and the two settings are added where they lack."""

    @pytest.mark.parametrize(
        "name",
        [
            "nvidia_isaac_sim.xml",
            "bare_profiles_no_namespace.xml",
            "several_participants.xml",
            "empty_elements.xml",
            "allocation_inline.xml",
            "crlf.xml",
            "dds_two_profiles.xml",
            "doctype.xml",
            "latin1_comment.xml",
        ],
    )
    def test_adds_both_settings_by_insertion_only(self, name: str):
        original = _fixture(name)
        merge = merge_dds_profile(original, name, False)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING]
        assert set(_changes(original, merge.data)) == {"insert"}
        assert _pool_grows(merge.data)
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S

    @pytest.mark.parametrize(
        "name",
        [
            "nvidia_isaac_sim.xml",
            "bare_profiles_no_namespace.xml",
            "publisher_service_100ms.xml",
            "several_participants.xml",
            "preallocated_only_infinite_window.xml",
            "empty_elements.xml",
            "allocation_inline.xml",
            "crlf.xml",
            "dds_two_profiles.xml",
            "doctype.xml",
            "entity_passthrough.xml",
            "capitalized_booleans.xml",
            "latin1_comment.xml",
            "default_writer.xml",
        ],
    )
    def test_merging_the_merged_file_changes_nothing(self, name: str):
        merged = merge_dds_profile(_fixture(name), name, False).data
        again = merge_dds_profile(merged, name, False)
        assert again.added == []
        assert again.data == merged

    def test_nvidia_file_keeps_its_license_transport_and_participant(self):
        original = _fixture("nvidia_isaac_sim.xml")
        merged = merge_dds_profile(original, "nvidia", False).data
        assert merged.startswith(original[: original.index(b"<participant")])
        participant = _default_participant(_profiles(merged))
        assert participant.get("profile_name") == "udp_transport_profile"
        assert participant.find("rtps/useBuiltinTransports").text == "false"
        assert participant.find("rtps/userTransports/transport_id").text == "UdpTransport"

    def test_the_last_default_participant_gets_the_pool(self):
        merged = merge_dds_profile(_fixture("several_participants.xml"), "several", False).data
        profiles = _profiles(merged)
        assert [p.get("profile_name") for p in profiles.findall("participant")] == [
            "first",
            "site_default",
            "last",
        ]
        allocation = _default_participant(profiles).find("rtps/allocation")
        assert [child.tag for child in allocation] == [
            "total_participants",
            "max_partitions",
            "send_buffers",
        ]
        assert profiles.find("participant[@profile_name='last']/rtps/allocation") is None

    def test_a_file_with_no_default_participant_gets_one(self):
        original = b'<profiles><participant profile_name="other"><rtps/></participant></profiles>'
        merged = merge_dds_profile(original, "none", False).data
        participant = _default_participant(_profiles(merged))
        assert participant.get("profile_name") == "simsentry_run"
        assert _pool_grows(merged)

    def test_only_the_first_profiles_element_under_dds_is_edited(self):
        merged = merge_dds_profile(_fixture("dds_two_profiles.xml"), "two", False).data
        first, second = merged.split(b"</profiles>")[:2]
        assert b"<dynamic>true</dynamic>" in first
        assert b'profile_name="service"' in first
        assert b"<dynamic>" not in second
        assert b"service" not in second

    def test_a_pool_kept_from_growing_and_a_short_window_are_raised(self):
        original = _fixture("publisher_service_100ms.xml")
        merge = merge_dds_profile(original, "publisher", False)
        assert merge.added == [
            f"{POOL_SETTING} (the file set <dynamic> to false)",
            f"{WINDOW_SETTING} (the file set 0.1 s)",
        ]
        assert _pool_grows(merge.data)
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S
        profiles = _profiles(merge.data)
        send_buffers = _default_participant(profiles).find("rtps/allocation/send_buffers")
        assert send_buffers.find("preallocated_number").text == "8"
        assert profiles.find("publisher[@profile_name='service']") is not None
        assert b"<!-- The site's discovery server. -->" in merge.data
        assert b"<discoveryProtocol>CLIENT</discoveryProtocol>" in merge.data

    def test_a_preallocated_pool_keeps_its_size_and_an_infinite_window_is_kept(self):
        original = _fixture("preallocated_only_infinite_window.xml")
        merge = merge_dds_profile(original, "preallocated", False)
        assert merge.added == [POOL_SETTING]
        assert set(_changes(original, merge.data)) == {"insert"}
        send_buffers = _default_participant(_profiles(merge.data)).find(
            "rtps/allocation/send_buffers"
        )
        assert [child.tag for child in send_buffers] == ["preallocated_number", "dynamic"]
        assert b"<sec>DURATION_INFINITY</sec>" in merge.data

    def test_a_file_with_both_settings_is_unchanged(self):
        for name in ("both_settings.xml", "window_text_infinity.xml", "default_writer_window.xml"):
            original = _fixture(name)
            merge = merge_dds_profile(original, name, False)
            assert merge.added == []
            assert merge.data == original

    def test_empty_element_tags_are_opened(self):
        merged = merge_dds_profile(_fixture("empty_elements.xml"), "empty", False).data
        assert b"<rtps/>" not in merged
        assert b'<data_writer profile_name="service" />' not in merged
        assert b'<data_writer profile_name="service">' in merged

    @pytest.mark.parametrize(
        "original",
        [
            b"<dds>\n  <profiles/>\n</dds>\n",
            b"<dds><profiles/><log><use_default>false</use_default></log></dds>",
        ],
    )
    def test_an_empty_profiles_element_is_opened_once(self, original: bytes):
        merge = merge_dds_profile(original, "empty", False)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING]
        assert merge.data.count(b"</profiles>") == 1
        assert _pool_grows(merge.data)
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S
        assert merge_dds_profile(merge.data, "copy", False).added == []
        assert original.endswith(merge.data[merge.data.index(b"</profiles>") + 11 :])

    def test_crlf_line_ends_are_kept(self):
        merged = merge_dds_profile(_fixture("crlf.xml"), "crlf", False).data
        assert b"\r\n" in merged
        assert merged.count(b"\n") == merged.count(b"\r\n")

    def test_a_default_writer_profile_is_copied_into_the_service_profile(self):
        original = _fixture("default_writer.xml")
        merge = merge_dds_profile(original, "writer", False)
        assert merge.added == [
            f"{WINDOW_SETTING} (in a service profile copied from the default writer profile "
            "site_writer)"
        ]
        assert set(_changes(original, merge.data)) == {"insert"}
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S
        profiles = _profiles(merge.data)
        default = profiles.find("data_writer[@profile_name='site_writer']")
        service = profiles.find("data_writer[@profile_name='service']")
        assert service.get("is_default_profile") is None
        assert [e.tag for e in service.iter()] == [e.tag for e in default.iter()]
        assert service.find("historyMemoryPolicy").text == "PREALLOCATED_WITH_REALLOC"
        assert service.find("qos/publishMode/kind").text == "ASYNCHRONOUS"
        assert default.find("qos/reliability/max_blocking_time/nanosec").text == "100000000"

    def test_a_default_writer_without_qos_is_copied_and_given_the_window(self):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true"><rtps>'
            b"<allocation><send_buffers><dynamic>true</dynamic></send_buffers></allocation>"
            b'</rtps></participant><publisher profile_name="w" is_default_profile="true">'
            b"<historyMemoryPolicy>DYNAMIC</historyMemoryPolicy></publisher></profiles>"
        )
        merged = merge_dds_profile(original, "writer", False).data
        service = _profiles(merged).find("publisher[@profile_name='service']")
        assert service.find("historyMemoryPolicy").text == "DYNAMIC"
        assert _window_s(merged) == SERVICE_RESPONSE_WINDOW_S

    def test_an_empty_default_writer_gets_the_plain_service_profile(self):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true"><rtps>'
            b"<allocation><send_buffers><dynamic>true</dynamic></send_buffers></allocation>"
            b'</rtps></participant><data_writer profile_name="w" is_default_profile="true"/>'
            b"</profiles>"
        )
        merge = merge_dds_profile(original, "writer", False)
        assert merge.added == [WINDOW_SETTING]
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S


class TestMergeReadsWhatFastDdsReads:
    """The file is read as tinyxml2 reads it, so a file Fast DDS loads is never refused."""

    @pytest.mark.parametrize(
        "name",
        ["doctype.xml", "entity_passthrough.xml", "latin1_comment.xml", "capitalized_booleans.xml"],
    )
    def test_a_file_fast_dds_loads_is_merged(self, name: str):
        merge = merge_dds_profile(_fixture(name), name, False)
        assert WINDOW_SETTING in merge.added

    def test_an_unknown_entity_is_kept_as_written(self):
        original = _fixture("entity_passthrough.xml")
        merged = merge_dds_profile(original, "entity", False).data
        assert set(_changes(original, merged)) == {"insert"}
        assert b"<name>R&D cell&nbsp;3</name>" in merged

    @pytest.mark.parametrize(
        ("text", "grows"),
        [(b"True", True), (b"TRUE", True), (b"1", True), (b" 0x1 ", True), (b"FALSE", False)],
    )
    def test_booleans_are_read_as_tinyxml2_reads_them(self, text: bytes, grows: bool):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true"><rtps>'
            b"<allocation><send_buffers><dynamic>"
            + text
            + b"</dynamic></send_buffers></allocation></rtps></participant></profiles>"
        )
        merge = merge_dds_profile(original, "pool.xml", False)
        assert (merge.added[0] == WINDOW_SETTING) is grows

    def test_a_raised_capitalized_false_is_named(self):
        merge = merge_dds_profile(_fixture("capitalized_booleans.xml"), "capitalized", False)
        assert merge.added[0] == f"{POOL_SETTING} (the file set <dynamic> to False)"
        assert b"<useBuiltinTransports>TRUE</useBuiltinTransports>" in merge.data


class TestMergeRefusesWhatFastDdsCannotLoad:
    """The error names the variable, the file, and what to do."""

    @pytest.mark.parametrize(
        ("name", "reason"),
        [
            ("no_profiles.xml", "contains no <profiles> element"),
            ("participant_under_dds.xml", "contains no <profiles> element"),
            ("not_xml.txt", "Fast DDS cannot parse as a profile file (line 1: text runs"),
        ],
    )
    def test_a_file_that_configures_nothing(self, name: str, reason: str):
        with pytest.raises(DdsProfileError) as info:
            merge_dds_profile(_fixture(name), f"/etc/{name}", False)
        message = str(info.value)
        assert message.startswith(f"{DDS_PROFILE_ENV} points to /etc/{name}, which {reason}")
        assert "Unset the variable" in message

    @pytest.mark.parametrize(
        ("data", "reason"),
        [
            (b"<profiles><participant></profiles>", "</profiles> closes <participant>"),
            (b"<profiles><participant>", "<participant> is not closed"),
            (b'<profiles><participant a="1" a="2"/></profiles>', "sets the attribute a twice"),
            (b"<profiles><participant a=1/></profiles>", "is not quoted"),
            (b"<profiles><!-- open </profiles>", "the comment is not closed"),
            (b"<!-- a --><?xml version='1.0'?><profiles/>", "declaration follows other content"),
            (b"  \n ", "the file is empty"),
        ],
    )
    def test_a_file_that_is_not_well_formed(self, data: bytes, reason: str):
        with pytest.raises(DdsProfileError, match="cannot parse as a profile file") as info:
            merge_dds_profile(data, "broken.xml", False)
        assert reason in str(info.value)

    def test_a_boolean_on_its_own_line_is_not_read(self):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true">'
            b"<rtps><allocation><send_buffers><dynamic>\n  true\n</dynamic></send_buffers>"
            b"</allocation></rtps></participant></profiles>"
        )
        with pytest.raises(DdsProfileError, match="cannot parse as a boolean"):
            merge_dds_profile(original, "pool.xml", False)

    def test_a_window_fast_dds_cannot_read(self):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true">'
            b"<rtps><allocation><send_buffers><dynamic>true</dynamic></send_buffers>"
            b"</allocation></rtps></participant>"
            b'<data_writer profile_name="service"><qos><reliability>'
            b"<max_blocking_time><sec>soon</sec></max_blocking_time>"
            b"</reliability></qos></data_writer></profiles>"
        )
        with pytest.raises(DdsProfileError, match="cannot parse as a duration"):
            merge_dds_profile(original, "window.xml", False)

    def test_a_pool_flag_fast_dds_cannot_read(self):
        original = (
            b'<profiles><participant profile_name="p" is_default_profile="true">'
            b"<rtps><allocation><send_buffers><dynamic>yes</dynamic></send_buffers>"
            b"</allocation></rtps></participant></profiles>"
        )
        with pytest.raises(DdsProfileError, match="cannot parse as a boolean"):
            merge_dds_profile(original, "pool.xml", False)


class TestMergeUnderLocalhostOnly:
    """Under ROS_LOCALHOST_ONLY=1 each UDP transport of the file stays on the loopback interface."""

    @staticmethod
    def _site(descriptors: bytes, named: bytes, builtins: bytes = b"false") -> bytes:
        return _localhost_profile(
            b"<userTransports>"
            + named
            + b"</userTransports><useBuiltinTransports>"
            + builtins
            + b"</useBuiltinTransports>",
            before=b"<transport_descriptors>" + descriptors + b"</transport_descriptors>",
        )

    @staticmethod
    def _descriptor(transport_id: bytes, kind: bytes, inner: bytes = b"") -> bytes:
        return (
            b"<transport_descriptor><transport_id>"
            + transport_id
            + b"</transport_id><type>"
            + kind
            + b"</type>"
            + inner
            + b"</transport_descriptor>"
        )

    @pytest.mark.parametrize("builtins", [b"false", b"true"])
    @pytest.mark.parametrize(("kind", "address"), [(b"UDPv4", "127.0.0.1"), (b"UDPv6", "::1")])
    def test_a_udp_transport_gets_the_loopback_address(
        self, builtins: bytes, kind: bytes, address: str
    ):
        original = self._site(
            self._descriptor(b"site_udp", kind, b"<sendBufferSize>4194304</sendBufferSize>"),
            b"<transport_id>site_udp</transport_id>",
            builtins,
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_loopback("site_udp", address)]
        assert set(_changes(original, merge.data)) == {"insert"}
        assert _whitelist(merge.data, "site_udp") == [address]
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)

    def test_without_the_variable_the_file_is_unchanged(self):
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4"), b"<transport_id>site_udp</transport_id>"
        )
        merge = merge_dds_profile(original, "site", False)
        assert (merge.added, merge.data) == ([], original)

    def test_every_whitelist_of_other_addresses_is_replaced(self):
        """Fast DDS adds up the addresses of every whitelist element, so none may keep another address."""
        whitelists = (
            b"<interfaceWhiteList><address>10.0.0.5</address></interfaceWhiteList>"
            b"<maxMessageSize>65000</maxMessageSize>"
            b"<interfaceWhiteList><address>127.0.0.1</address>"
            b"<address>192.168.1.4</address></interfaceWhiteList>"
        )
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4", whitelists),
            b"<transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [
            f"{_loopback('site_udp')} (the file's <interfaceWhiteList> held 10.0.0.5, "
            "127.0.0.1, 192.168.1.4)"
        ]
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1", "127.0.0.1"]
        assert b"<maxMessageSize>65000</maxMessageSize>" in merge.data
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)

    def test_an_empty_whitelist_is_replaced(self):
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4", b"<interfaceWhiteList/>"),
            b"<transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [
            f"{_loopback('site_udp')} (the file's <interfaceWhiteList> held no address)"
        ]
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]

    def test_a_loopback_whitelist_is_kept(self):
        original = self._site(
            self._descriptor(
                b"site_udp",
                b"UDPv4",
                b"<interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>",
            ),
            b"<transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert (merge.added, merge.data) == ([], original)

    def test_tcp_shared_memory_and_unnamed_transports_stay_as_written(self):
        original = self._site(
            self._descriptor(b"site_tcp", b"TCPv4")
            + self._descriptor(b"site_shm", b"SHM")
            + self._descriptor(b"spare_udp", b"UDPv4"),
            b"<transport_id>site_tcp</transport_id><transport_id>site_shm</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert (merge.added, merge.data) == ([], original)

    def test_only_the_descriptor_fast_dds_reads_is_edited(self):
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4") + self._descriptor(b"site_udp", b"UDPv4"),
            b"<transport_id>site_udp</transport_id><transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_loopback("site_udp")]
        assert merge.data.count(b"<interfaceWhiteList>") == 1
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]

    def test_only_the_last_default_participant_is_read(self):
        other = (
            b'<participant profile_name="other"><rtps><userTransports>'
            b"<transport_id>other_udp</transport_id></userTransports></rtps></participant>"
        )
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4") + self._descriptor(b"other_udp", b"UDPv4"),
            b"<transport_id>site_udp</transport_id>",
        )
        original = original.replace(b"<participant ", other + b"<participant ", 1)
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_loopback("site_udp")]
        assert _whitelist(merge.data, "other_udp") == []

    def test_the_shipped_profile_is_unchanged(self):
        original = profile_path().read_bytes()
        merge = merge_dds_profile(original, "shipped", True)
        assert (merge.added, merge.data) == ([], original)

    def test_a_crlf_file_keeps_its_line_ends(self):
        original = _fixture("both_settings.xml").replace(b"\n", b"\r\n")
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_loopback("site_udp")]
        assert b"\n" not in merge.data.replace(b"\r\n", b"")
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]

    @pytest.mark.parametrize(("kind", "address"), [(b"UDPv4", "127.0.0.1"), (b"UDPv6", "::1")])
    def test_an_interfaces_element_gives_way_to_a_loopback_whitelist(
        self, kind: bytes, address: str
    ):
        """Fast DDS 2.14 reads an allowlist in <interfaces> before any whitelist, and 2.6 refuses the element."""
        interfaces = (
            b'<interfaces><allowlist><interface name="eth0"/></allowlist>'
            b'<blocklist><interface name="docker0"/></blocklist></interfaces>'
        )
        original = self._site(
            self._descriptor(b"site_udp", kind, interfaces),
            b"<transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [
            f"{_loopback('site_udp', address)} (the file's <interfaces> named eth0, docker0)"
        ]
        assert b"<interfaces" not in merge.data
        assert _whitelist(merge.data, "site_udp") == [address]
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)

    def test_a_whitelist_and_an_interfaces_element_are_both_replaced(self):
        inner = (
            b"<interfaceWhiteList><address>10.0.0.5</address></interfaceWhiteList>"
            b'<interfaces><allowlist><interface name="eth0"/></allowlist></interfaces>'
        )
        original = self._site(
            self._descriptor(b"site_udp", b"UDPv4", inner), b"<transport_id>site_udp</transport_id>"
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [
            f"{_loopback('site_udp')} (the file's <interfaceWhiteList> held 10.0.0.5 and its "
            "<interfaces> named eth0)"
        ]
        assert b"<interfaces" not in merge.data
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)

    @pytest.mark.parametrize(
        ("interfaces", "named"),
        [
            (b"<interfaces/>", "no interface"),
            (
                b'<interfaces><blocklist><interface name="docker0"/></blocklist></interfaces>',
                "docker0",
            ),
            (
                b'<interfaces><allowlist><interface name="127.0.0.1"/></allowlist></interfaces>',
                "127.0.0.1",
            ),
        ],
    )
    def test_every_interfaces_element_is_taken_out(self, interfaces: bytes, named: str):
        original = self._site(
            self._descriptor(
                b"site_udp",
                b"UDPv4",
                b"<interfaceWhiteList><address>127.0.0.1</address></interfaceWhiteList>"
                + interfaces,
            ),
            b"<transport_id>site_udp</transport_id>",
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [
            f"{_loopback('site_udp')} (the file's <interfaceWhiteList> held 127.0.0.1 and its "
            f"<interfaces> named {named})"
        ]
        assert b"<interfaces" not in merge.data
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]

    def test_the_line_of_an_interfaces_element_goes_with_it(self):
        lines = [
            b"  <transport_descriptors>",
            b"    <transport_descriptor>",
            b"      <transport_id>site_udp</transport_id>",
            b"      <type>UDPv4</type>",
            b'      <interfaces><allowlist><interface name="eth0"/></allowlist></interfaces>',
            b"    </transport_descriptor>",
            b"  </transport_descriptors>",
        ]
        original = _localhost_profile(
            b"<userTransports><transport_id>site_udp</transport_id></userTransports>",
            before=b"\n" + b"\n".join(lines) + b"\n",
        )
        merge = merge_dds_profile(original, "site", True)
        assert b"      <type>UDPv4</type>\n      <interfaceWhiteList>" in merge.data
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]

    @pytest.mark.parametrize(
        "value", [b"DEFAULT", b"DEFAULTv6", b"UDPv4", b"UDPv6", b"LARGE_DATA", b"LARGE_DATAv6"]
    )
    def test_a_builtin_transports_value_that_adds_udp_is_taken_out(self, value: bytes):
        """Fast DDS adds a UDP transport on every interface for the value as it parses the file."""
        element = b"<builtinTransports>" + value + b"</builtinTransports>"
        original = _localhost_profile(element)
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_builtin_phrase(value.decode())]
        assert merge.data == original.replace(element, b"")
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)

    @pytest.mark.parametrize("value", [b"SHM", b"NONE"])
    def test_a_builtin_transports_value_that_adds_no_udp_stays(self, value: bytes):
        original = _localhost_profile(b"<builtinTransports>" + value + b"</builtinTransports>")
        merge = merge_dds_profile(original, "site", True)
        assert (merge.added, merge.data) == ([], original)

    @pytest.mark.parametrize(
        ("element", "held"),
        [
            (b"<builtinTransports>large_data</builtinTransports>", "'large_data'"),
            (b"<builtinTransports> DEFAULT</builtinTransports>", "' DEFAULT'"),
            (b"<builtinTransports>${MODE}</builtinTransports>", "'${MODE}'"),
            (b"<builtinTransports/>", "no text"),
        ],
    )
    def test_under_the_variable_a_builtin_transports_value_fast_dds_cannot_read_is_refused(
        self, element: bytes, held: str
    ):
        """Fast DDS 2.6 compares the value as written and refuses the file for any other text."""
        with pytest.raises(DdsProfileError, match="it accepts only NONE, DEFAULT") as info:
            merge_dds_profile(_localhost_profile(element), "site.xml", True)
        assert f"<builtinTransports> contains {held}." in str(info.value)

    def test_without_the_variable_an_unread_builtin_transports_value_stays(self):
        """Fast DDS 2.14 expands a ${VAR} in the value before it compares it."""
        original = _localhost_profile(b"<builtinTransports>${MODE}</builtinTransports>")
        merge = merge_dds_profile(original, "site", False)
        assert (merge.added, merge.data) == ([], original)

    def test_without_the_variable_builtin_transports_stay(self):
        original = _localhost_profile(b"<builtinTransports>LARGE_DATA</builtinTransports>")
        merge = merge_dds_profile(original, "site", False)
        assert (merge.added, merge.data) == ([], original)

    @pytest.mark.parametrize(
        "rtps",
        [
            b"<builtinTransports>DEFAULT</builtinTransports><builtinTransports>SHM</builtinTransports>",
            b"<useBuiltinTransports>false</useBuiltinTransports>"
            b"<useBuiltinTransports>true</useBuiltinTransports>",
        ],
    )
    def test_a_setting_twice_in_rtps_is_refused(self, rtps: bytes):
        """Fast DDS refuses a file with any tag twice in a participant's <rtps>."""
        with pytest.raises(DdsProfileError, match="twice in <rtps>") as info:
            merge_dds_profile(_localhost_profile(rtps), "site.xml", False)
        assert "participant profile p sets <" in str(info.value)

    def test_a_participant_with_two_rtps_is_refused(self):
        original = _localhost_profile(b"").replace(b"</rtps>", b"</rtps><rtps/>", 1)
        with pytest.raises(DdsProfileError, match="participant profile p sets <rtps> twice, and"):
            merge_dds_profile(original, "site.xml", False)

    def test_a_setting_twice_in_another_participant_is_refused(self):
        other = (
            b"<participant><rtps><userTransports><transport_id>a</transport_id></userTransports>"
            b"<userTransports><transport_id>a</transport_id></userTransports></rtps></participant>"
        )
        with pytest.raises(DdsProfileError, match="with no profile_name sets <userTransports>"):
            merge_dds_profile(_localhost_profile(b"", after=other), "site.xml", True)

    @pytest.mark.parametrize(
        "skipped",
        [
            b'<participant is_default_profile="true"><rtps/></participant>',
            b'<participant profile_name="" is_default_profile="true"><rtps/></participant>',
            b'<participant profile_name="p" is_default_profile="true"><rtps/></participant>',
        ],
    )
    def test_a_default_profile_fast_dds_skips_is_not_edited(self, skipped: bytes):
        """Fast DDS skips a profile with no profile_name, or with one an earlier profile holds."""
        original = _localhost_profile(
            b"<builtinTransports>DEFAULT</builtinTransports>", after=skipped
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [_builtin_phrase("DEFAULT")]
        assert merge.data == original.replace(
            b"<builtinTransports>DEFAULT</builtinTransports>", b""
        )

    def test_a_file_whose_only_default_profile_fast_dds_skips_gets_one(self):
        original = (
            b'<profiles><participant is_default_profile="true"><rtps>'
            b"<builtinTransports>DEFAULT</builtinTransports></rtps></participant></profiles>"
        )
        merge = merge_dds_profile(original, "site", True)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING]
        assert _pool_grows(merge.data)
        assert b"<builtinTransports>DEFAULT</builtinTransports>" in merge.data

    @pytest.mark.parametrize("newline", [b"\n", b"\r\n"])
    def test_the_line_of_a_builtin_transports_goes_with_it(self, newline: bytes):
        lines = [
            b"<profiles>",
            b'  <participant profile_name="p" is_default_profile="true">',
            b"    <rtps>",
            b"      <builtinTransports>LARGE_DATA</builtinTransports>",
            b"    </rtps>",
            b"  </participant>",
            b'  <data_writer profile_name="service"><qos><reliability><max_blocking_time>'
            b"<sec>3</sec></max_blocking_time></reliability></qos></data_writer>",
            b"</profiles>",
            b"",
        ]
        merge = merge_dds_profile(newline.join(lines), "site", True)
        assert merge.added == [POOL_SETTING, _builtin_phrase("LARGE_DATA")]
        assert newline.join([b"    <rtps>", b"      <allocation>"]) in merge.data
        assert b"builtinTransports" not in merge.data
        assert _pool_grows(merge.data)
        again = merge_dds_profile(merge.data, "copy", True)
        assert (again.added, again.data) == ([], merge.data)


class TestApplyDdsProfileEnv:
    """The env var reaches every ROS 2 subprocess with both settings in force."""

    def test_sets_the_env_var_to_the_shipped_profile(self):
        env: dict[str, str] = {}
        resolution = apply_dds_profile_env(env)
        assert resolution.source == "shipped"
        assert env[DDS_PROFILE_ENV] == str(profile_path()) == resolution.path

    def test_is_idempotent_on_the_shipped_profile(self):
        env: dict[str, str] = {}
        apply_dds_profile_env(env)
        assert apply_dds_profile_env(env).source == "shipped"
        assert env[DDS_PROFILE_ENV] == str(profile_path())

    def test_keeps_a_user_file_that_holds_both_settings(self, tmp_path: Path, caplog):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with caplog.at_level("INFO"):
            resolution = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert resolution.source == "user"
        assert resolution.added == []
        assert env[DDS_PROFILE_ENV] == str(user_file)
        assert not (tmp_path / "copies").exists()
        assert caplog.text == ""

    def test_launches_a_copy_of_a_user_file_that_lacks_the_settings(self, tmp_path: Path, caplog):
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("nvidia_isaac_sim.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with caplog.at_level("INFO"):
            resolution = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        copy = tmp_path / "copies" / "fastdds_profile.xml"
        assert resolution.source == "copy"
        assert resolution.path == str(copy) == env[DDS_PROFILE_ENV]
        assert resolution.added == [POOL_SETTING, WINDOW_SETTING]
        assert copy.read_bytes() == merge_dds_profile(user_file.read_bytes(), "x", False).data
        assert user_file.read_bytes() == _fixture("nvidia_isaac_sim.xml")
        assert f"{DDS_PROFILE_ENV} points to {user_file}" in caplog.text
        assert f"a copy, {copy}, that adds {POOL_SETTING} and {WINDOW_SETTING}" in caplog.text
        assert "Everything else in the file is kept" in caplog.text

    def test_a_second_call_keeps_the_copy(self, tmp_path: Path):
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("nvidia_isaac_sim.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        first = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        second = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert second.source == "user"
        assert env[DDS_PROFILE_ENV] == first.path

    def test_says_what_it_raised(self, tmp_path: Path, caplog):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("publisher_service_100ms.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with caplog.at_level("INFO"):
            apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert "(the file set <dynamic> to false)" in caplog.text
        assert "(the file set 0.1 s)" in caplog.text

    def test_a_udp_file_under_localhost_only_gets_a_copy(self, tmp_path: Path, caplog):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        env = {DDS_PROFILE_ENV: str(user_file), LOCALHOST_ONLY_ENV: "1"}
        with caplog.at_level("INFO"):
            resolution = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        copy = tmp_path / "copies" / "fastdds_profile.xml"
        assert (resolution.source, resolution.path) == ("copy", str(copy))
        assert resolution.added == [_loopback("site_udp")]
        assert env[DDS_PROFILE_ENV] == str(copy)
        assert env[LOCALHOST_ONLY_ENV] == "1"
        assert _whitelist(copy.read_bytes(), "site_udp") == ["127.0.0.1"]
        assert f"that adds {_loopback('site_udp')}." in caplog.text
        assert apply_dds_profile_env(env, copy_dir=tmp_path / "copies").source == "user"
        assert env[DDS_PROFILE_ENV] == str(copy)

    @pytest.mark.parametrize("value", ["0", "true", "1 "])
    def test_only_the_value_1_keeps_udp_on_loopback(self, tmp_path: Path, value: str):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        env = {DDS_PROFILE_ENV: str(user_file), LOCALHOST_ONLY_ENV: value}
        assert apply_dds_profile_env(env, copy_dir=tmp_path / "copies").source == "user"
        assert env[DDS_PROFILE_ENV] == str(user_file)

    def test_a_missing_file_is_refused(self, tmp_path: Path):
        missing = tmp_path / "gone.xml"
        env = {DDS_PROFILE_ENV: str(missing)}
        with pytest.raises(DdsProfileError) as info:
            apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        message = str(info.value)
        assert message.startswith(f"{DDS_PROFILE_ENV} points to {missing}, which cannot be read")
        assert "No such file" in message
        assert env[DDS_PROFILE_ENV] == str(missing)

    def test_a_file_fast_dds_cannot_load_is_refused(self, tmp_path: Path):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("no_profiles.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with pytest.raises(DdsProfileError, match="contains no <profiles> element"):
            apply_dds_profile_env(env, copy_dir=tmp_path / "copies")

    def test_a_relative_path_is_read_from_the_working_directory(self, tmp_path: Path, monkeypatch):
        (tmp_path / "fastdds.xml").write_bytes(_fixture("bare_profiles_no_namespace.xml"))
        monkeypatch.chdir(tmp_path)
        env = {DDS_PROFILE_ENV: "fastdds.xml"}
        resolution = apply_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert resolution.source == "copy"
        assert Path(env[DDS_PROFILE_ENV]).is_absolute()

    def test_defaults_to_os_environ_and_a_folder_of_this_process(self, tmp_path: Path, monkeypatch):
        import os

        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("nvidia_isaac_sim.xml"))
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        resolution = apply_dds_profile_env()
        copy = Path(os.environ[DDS_PROFILE_ENV])
        assert resolution.source == "copy"
        assert copy.is_file()
        assert copy.parent.name.startswith("simsentry_dds_")
        monkeypatch.setenv(DDS_PROFILE_ENV, str(user_file))
        assert Path(apply_dds_profile_env().path).parent == copy.parent


class TestPinFastDds:
    """Every ROS 2 process of the run loads Fast DDS, whatever the shell set."""

    def test_sets_fast_dds_when_the_shell_names_no_rmw(self):
        env: dict[str, str] = {RMW_ENV: ""}
        resolution = apply_dds_profile_env(env)
        assert env[RMW_ENV] == FAST_DDS_RMW
        assert resolution.replaced_rmw is None
        assert SHELL_RMW_ENV not in env

    def test_keeps_fast_dds_with_nothing_replaced(self):
        env = {RMW_ENV: FAST_DDS_RMW}
        assert apply_dds_profile_env(env).replaced_rmw is None
        assert env == {RMW_ENV: FAST_DDS_RMW, DDS_PROFILE_ENV: str(profile_path())}

    def test_replaces_another_rmw_and_keeps_its_name(self):
        env = {RMW_ENV: "rmw_cyclonedds_cpp"}
        resolution = apply_dds_profile_env(env)
        assert env[RMW_ENV] == FAST_DDS_RMW
        assert env[SHELL_RMW_ENV] == "rmw_cyclonedds_cpp" == resolution.replaced_rmw

    def test_a_child_process_still_names_the_replaced_rmw(self):
        env = {RMW_ENV: "rmw_connextdds"}
        apply_dds_profile_env(env)
        child = dict(env)
        assert apply_dds_profile_env(child).replaced_rmw == "rmw_connextdds"
        assert child == env

    def test_refuses_an_assert_that_names_another_rmw(self):
        env = {RMW_ASSERT_ENV: "rmw_cyclonedds_cpp", RMW_ENV: "rmw_cyclonedds_cpp"}
        with pytest.raises(DdsProfileError, match=f"^{RMW_ASSERT_ENV} is rmw_cyclonedds_cpp\\. "):
            apply_dds_profile_env(env)
        assert env == {RMW_ASSERT_ENV: "rmw_cyclonedds_cpp", RMW_ENV: "rmw_cyclonedds_cpp"}

    def test_accepts_an_assert_that_names_fast_dds(self):
        env = {RMW_ASSERT_ENV: FAST_DDS_RMW}
        apply_dds_profile_env(env)
        assert env[RMW_ENV] == FAST_DDS_RMW

    def test_the_text_names_both_rmws(self):
        text = replaced_rmw_text("rmw_cyclonedds_cpp")
        assert text.startswith(f"{RMW_ENV} was rmw_cyclonedds_cpp. ")
        assert FAST_DDS_RMW in text


# rcl's lines from a dev image with librmw_fastrtps_cpp.so moved away, and the
# format rcl 5.3.13 prints when a single-RMW build loads another RMW.
_NOT_INSTALLED = (
    "[ERROR] [1793023263.595637085] [rcl]: Error getting RMW implementation identifier / RMW "
    "implementation not installed (expected identifier of 'rmw_fastrtps_cpp'), with error "
    "message 'failed to load shared library 'librmw_fastrtps_cpp.so' due to dlopen error: "
    "librmw_fastrtps_cpp.so: cannot open shared object file: No such file or directory, at "
    "./src/shared_library.c:99, at ./src/functions.cpp:65', exiting with 1., at "
    "./src/rcl/rmw_implementation_identifier_check.c:139\n"
)
_OTHER_BUILD = (
    "[ERROR] [1793023263.5] [rcl]: Expected RMW implementation identifier of 'rmw_fastrtps_cpp' "
    "but instead found 'rmw_cyclonedds_cpp', exiting with 102.\n"
)


class TestCheckFastDdsLoads:
    """A host whose rcl cannot load Fast DDS stops before the run starts any process."""

    def _ros2(self, monkeypatch, returncode=0, stderr="", raises=None) -> list:
        calls: list = []

        def _run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            if raises is not None:
                raise raises
            return subprocess.CompletedProcess(cmd, returncode, stdout="", stderr=stderr)

        monkeypatch.setattr("simsentry.dds_profile.subprocess.run", _run)
        return calls

    def test_passes_when_rcl_loads_fast_dds(self, monkeypatch):
        calls = self._ros2(monkeypatch)
        check_fast_dds_loads({RMW_ENV: FAST_DDS_RMW})
        [(cmd, kwargs)] = calls
        assert cmd == list(RMW_LOAD_CHECK)
        assert kwargs["env"] == {RMW_ENV: FAST_DDS_RMW}

    def test_refuses_a_host_without_fast_dds(self, monkeypatch):
        self._ros2(monkeypatch, returncode=1, stderr=_NOT_INSTALLED)
        with pytest.raises(DdsProfileError) as refused:
            check_fast_dds_loads({RMW_ENV: FAST_DDS_RMW, "ROS_DISTRO": "humble"})
        text = str(refused.value)
        assert "not installed (expected identifier of 'rmw_fastrtps_cpp')" in text
        assert "No such file or directory, at ./src/shared_library.c:99" in text
        assert 'exiting with 1." Install ros-humble-rmw-fastrtps-cpp.' in text

    def test_refuses_a_build_with_another_single_rmw(self, monkeypatch):
        self._ros2(monkeypatch, returncode=102, stderr=_OTHER_BUILD)
        with pytest.raises(DdsProfileError, match="instead found 'rmw_cyclonedds_cpp'") as refused:
            check_fast_dds_loads({RMW_ENV: FAST_DDS_RMW})
        assert "Install ros-<distro>-rmw-fastrtps-cpp." in str(refused.value)
        assert f"so build it with {FAST_DDS_RMW}." in str(refused.value)

    @pytest.mark.parametrize(
        "returncode,stderr,raises",
        [
            (1, "Traceback (most recent call last):\nKeyError: 'x'\n", None),
            (0, "", FileNotFoundError("ros2")),
            (0, "", subprocess.TimeoutExpired(RMW_LOAD_CHECK, 30.0)),
        ],
        ids=["another failure", "no ros2", "timeout"],
    )
    def test_leaves_any_other_failure_to_the_runs_later_checks(
        self, monkeypatch, returncode, stderr, raises
    ):
        self._ros2(monkeypatch, returncode=returncode, stderr=stderr, raises=raises)
        check_fast_dds_loads({RMW_ENV: FAST_DDS_RMW})


def _rtps(data: bytes) -> ET.Element:
    return _default_participant(_profiles(data)).find("rtps")


def _localhost_profile(rtps: bytes, before: bytes = b"", after: bytes = b"") -> bytes:
    return (
        b"<profiles>"
        + before
        + b'<participant profile_name="p" is_default_profile="true"><rtps>'
        + rtps
        + b"<allocation><send_buffers><dynamic>true</dynamic></send_buffers></allocation>"
        + b"</rtps></participant>"
        + after
        + b'<data_writer profile_name="service"><qos><reliability><max_blocking_time>'
        + b"<sec>3</sec></max_blocking_time></reliability></qos></data_writer></profiles>"
    )


class TestMergeGzserverDdsProfile:
    """gzserver's copy sizes the shared memory segment its built-in transports would make."""

    def test_the_shipped_profile_gets_half_the_segment_as_its_listen_buffer(self):
        original = profile_path().read_bytes()
        merge = merge_gzserver_dds_profile(original, "shipped", localhost_only=False)
        assert merge.added == [SEGMENT_SETTING]
        assert not merge.localhost_transports
        assert set(_changes(original, merge.data)) == {"insert"}
        rtps = _rtps(merge.data)
        assert [child.tag for child in rtps] == ["allocation", "listenSocketBufferSize"]
        assert int(rtps.find("listenSocketBufferSize").text) * 2 == GZSERVER_SEGMENT_BYTES
        assert GZSERVER_SEGMENT_BYTES == 5 * 1024 * 1024

    @pytest.mark.parametrize("localhost_only", [False, True])
    def test_merging_the_copy_again_changes_nothing(self, localhost_only: bool):
        merged = merge_gzserver_dds_profile(
            profile_path().read_bytes(), "shipped", localhost_only
        ).data
        again = merge_gzserver_dds_profile(merged, "copy", localhost_only)
        assert again.added == []
        assert again.data == merged

    def test_the_run_settings_go_in_first(self):
        original = _fixture("bare_profiles_no_namespace.xml")
        merge = merge_gzserver_dds_profile(original, "bare", localhost_only=False)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING, SEGMENT_SETTING]
        assert _pool_grows(merge.data)
        assert _window_s(merge.data) == SERVICE_RESPONSE_WINDOW_S

    def test_a_file_with_its_own_transports_keeps_them(self):
        original = _fixture("nvidia_isaac_sim.xml")
        merge = merge_gzserver_dds_profile(original, "nvidia", localhost_only=False)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING]
        assert not merge.localhost_transports
        assert merge.data == merge_dds_profile(original, "nvidia", False).data

    def test_localhost_only_adds_the_localhost_transports_to_a_udp_only_file(self):
        """rmw_fastrtps adds its two transports under the variable whatever the file sets, and the file's own stays on loopback."""
        original = merge_dds_profile(_fixture("nvidia_isaac_sim.xml"), "nvidia", False).data
        merge = merge_gzserver_dds_profile(original, "nvidia", localhost_only=True)
        assert merge.added == [_loopback("UdpTransport"), LOCALHOST_SETTING]
        assert merge.localhost_transports
        assert set(_changes(original, merge.data)) == {"insert"}
        assert _whitelist(merge.data, "UdpTransport") == ["127.0.0.1"]
        rtps = _rtps(merge.data)
        assert [t.text for t in rtps.findall("userTransports/transport_id")] == [
            "UdpTransport",
            "simsentry_gzserver_udp",
            "simsentry_gzserver_shm",
        ]
        assert [b.text for b in rtps.findall("useBuiltinTransports")] == ["false"]
        again = merge_gzserver_dds_profile(merge.data, "copy", localhost_only=True)
        assert (again.added, again.data, again.localhost_transports) == ([], merge.data, True)

    def test_a_builtin_transports_file_under_localhost_only_gets_the_localhost_transports(self):
        original = _localhost_profile(b"<builtinTransports>LARGE_DATA</builtinTransports>")
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=True)
        assert merge.added == [_builtin_phrase("LARGE_DATA"), LOCALHOST_SETTING]
        assert merge.localhost_transports
        rtps = _rtps(merge.data)
        assert rtps.find("builtinTransports") is None
        assert [t.text for t in rtps.findall("userTransports/transport_id")] == [
            "simsentry_gzserver_udp",
            "simsentry_gzserver_shm",
        ]
        assert [b.text for b in rtps.findall("useBuiltinTransports")] == ["false"]
        again = merge_gzserver_dds_profile(merge.data, "copy", localhost_only=True)
        assert (again.added, again.data, again.localhost_transports) == ([], merge.data, True)

    def test_a_smaller_listen_buffer_is_raised_and_named(self):
        original = _localhost_profile(b"<listenSocketBufferSize>1000000</listenSocketBufferSize>")
        merge = merge_gzserver_dds_profile(original, "listen", localhost_only=False)
        assert merge.added == [
            f"{SEGMENT_SETTING} (the file set <listenSocketBufferSize> to 1000000)"
        ]
        assert _rtps(merge.data).findtext("listenSocketBufferSize") == "2621440"
        assert merge.data.count(b"<listenSocketBufferSize>") == 1

    @pytest.mark.parametrize(
        "setting",
        [
            b"<sendSocketBufferSize>2621440</sendSocketBufferSize>",
            b"<listenSocketBufferSize>0x400000</listenSocketBufferSize>",
            b"<useBuiltinTransports>0</useBuiltinTransports>",
        ],
    )
    def test_a_file_whose_segment_is_already_large_or_unused_is_kept(self, setting: bytes):
        original = _localhost_profile(setting)
        merge = merge_gzserver_dds_profile(original, "kept", localhost_only=False)
        assert merge.added == []
        assert merge.data == original

    def test_a_buffer_size_fast_dds_cannot_read_is_refused(self):
        original = _localhost_profile(b"<sendSocketBufferSize>big</sendSocketBufferSize>")
        with pytest.raises(DdsProfileError, match="cannot parse as a number") as info:
            merge_gzserver_dds_profile(original, "send.xml", localhost_only=False)
        assert "<sendSocketBufferSize> contains 'big'" in str(info.value)

    def test_localhost_only_gets_the_transports_rmw_would_add_with_the_larger_segment(self):
        original = profile_path().read_bytes()
        merge = merge_gzserver_dds_profile(original, "shipped", localhost_only=True)
        assert merge.added == [LOCALHOST_SETTING]
        assert merge.localhost_transports
        assert set(_changes(original, merge.data)) == {"insert"}
        profiles = _profiles(merge.data)
        assert [child.tag for child in profiles][:2] == ["transport_descriptors", "participant"]
        udp, shm = profiles.findall("transport_descriptors/transport_descriptor")
        assert udp.findtext("type") == "UDPv4"
        assert [a.text for a in udp.findall("interfaceWhiteList/address")] == ["127.0.0.1"]
        assert shm.findtext("type") == "SHM"
        assert int(shm.findtext("segment_size")) == GZSERVER_SEGMENT_BYTES
        rtps = _rtps(merge.data)
        assert [t.text for t in rtps.findall("userTransports/transport_id")] == [
            udp.findtext("transport_id"),
            shm.findtext("transport_id"),
        ]
        assert rtps.findtext("useBuiltinTransports") == "false"
        assert rtps.find("listenSocketBufferSize") is None

    def test_localhost_only_appends_to_the_user_transports_and_turns_the_builtins_off(self):
        site = (
            b"<transport_descriptors><transport_descriptor><transport_id>site_tcp</transport_id>"
            b"<type>TCPv4</type></transport_descriptor></transport_descriptors>"
        )
        original = _localhost_profile(
            b"<userTransports><transport_id>site_tcp</transport_id></userTransports>"
            b"<useBuiltinTransports>true</useBuiltinTransports>",
            after=site,
        )
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=True)
        profiles = _profiles(merge.data)
        assert [child.tag for child in profiles] == [
            "transport_descriptors",
            "participant",
            "transport_descriptors",
            "data_writer",
        ]
        rtps = _rtps(merge.data)
        assert [t.text for t in rtps.findall("userTransports/transport_id")] == [
            "site_tcp",
            "simsentry_gzserver_udp",
            "simsentry_gzserver_shm",
        ]
        assert [b.text for b in rtps.findall("useBuiltinTransports")] == ["false"]

    def test_localhost_only_adds_to_descriptors_that_come_before_the_participant(self):
        site = (
            b"<transport_descriptors><transport_descriptor><transport_id>site_tcp</transport_id>"
            b"<type>TCPv4</type></transport_descriptor></transport_descriptors>"
        )
        merge = merge_gzserver_dds_profile(_localhost_profile(b"", before=site), "site", True)
        profiles = _profiles(merge.data)
        assert [child.tag for child in profiles] == [
            "transport_descriptors",
            "participant",
            "data_writer",
        ]
        assert [
            d.findtext("transport_id")
            for d in profiles.findall("transport_descriptors/transport_descriptor")
        ] == ["site_tcp", "simsentry_gzserver_udp", "simsentry_gzserver_shm"]

    @staticmethod
    def _site_shm(segment: bytes = b"", builtins: bytes = b"false") -> bytes:
        site = (
            b"<transport_descriptors><transport_descriptor><transport_id>site_udp</transport_id>"
            b"<type>UDPv4</type></transport_descriptor><transport_descriptor>"
            b"<transport_id>site_shm</transport_id><type>SHM</type>"
            + segment
            + b"</transport_descriptor><transport_descriptor><transport_id>spare_shm</transport_id>"
            b"<type>SHM</type></transport_descriptor></transport_descriptors>"
        )
        return _localhost_profile(
            b"<userTransports><transport_id>site_shm</transport_id>"
            b"<transport_id>site_udp</transport_id></userTransports>"
            b"<useBuiltinTransports>" + builtins + b"</useBuiltinTransports>",
            before=site,
        )

    @staticmethod
    def _segments(data: bytes) -> dict[str, str | None]:
        return {
            d.findtext("transport_id"): d.findtext("segment_size")
            for d in _profiles(data).findall("transport_descriptors/transport_descriptor")
        }

    def test_an_own_shared_memory_transport_gets_the_segment(self):
        original = self._site_shm()
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=False)
        assert merge.added == [f"{SEGMENT_SETTING} for its transport site_shm"]
        assert set(_changes(original, merge.data)) == {"insert"}
        assert self._segments(merge.data) == {
            "site_udp": None,
            "site_shm": str(GZSERVER_SEGMENT_BYTES),
            "spare_shm": None,
        }
        assert [t.text for t in _rtps(merge.data).findall("userTransports/transport_id")] == [
            "site_shm",
            "site_udp",
        ]

    def test_a_smaller_own_segment_is_raised_and_named(self):
        original = self._site_shm(b"<segment_size>524288</segment_size>")
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=False)
        assert merge.added == [
            f"{SEGMENT_SETTING} for its transport site_shm (the file set <segment_size> to 524288)"
        ]
        assert self._segments(merge.data)["site_shm"] == str(GZSERVER_SEGMENT_BYTES)
        assert merge.data.count(b"<segment_size>") == 1

    def test_the_last_segment_size_is_the_one_fast_dds_keeps(self):
        original = self._site_shm(
            b"<segment_size>8388608</segment_size><segment_size>0</segment_size>"
        )
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=False)
        assert merge.added == [
            f"{SEGMENT_SETTING} for its transport site_shm (the file set <segment_size> to 0)"
        ]
        assert merge.data.count(f"<segment_size>{GZSERVER_SEGMENT_BYTES}<".encode()) == 1

    def test_a_large_own_segment_is_kept(self):
        original = self._site_shm(b"<segment_size>8388608</segment_size>")
        merge = merge_gzserver_dds_profile(original, "site", localhost_only=False)
        assert merge.added == []
        assert merge.data == original

    def test_an_own_segment_beside_the_builtins_gets_both(self):
        merge = merge_gzserver_dds_profile(self._site_shm(builtins=b"true"), "site", False)
        assert merge.added == [f"{SEGMENT_SETTING} for its transport site_shm", SEGMENT_SETTING]
        assert self._segments(merge.data)["site_shm"] == str(GZSERVER_SEGMENT_BYTES)
        assert _rtps(merge.data).findtext("listenSocketBufferSize") == "2621440"

    def test_an_own_segment_with_localhost_only_gets_both(self):
        merge = merge_gzserver_dds_profile(self._site_shm(builtins=b"true"), "site", True)
        assert merge.added == [
            _loopback("site_udp"),
            f"{SEGMENT_SETTING} for its transport site_shm",
            LOCALHOST_SETTING,
        ]
        assert merge.localhost_transports
        assert _whitelist(merge.data, "site_udp") == ["127.0.0.1"]
        assert self._segments(merge.data)["site_shm"] == str(GZSERVER_SEGMENT_BYTES)

    @pytest.mark.parametrize("localhost_only", [False, True])
    def test_merging_an_own_segment_copy_again_changes_nothing(self, localhost_only: bool):
        merged = merge_gzserver_dds_profile(
            self._site_shm(builtins=b"true"), "site", localhost_only
        ).data
        again = merge_gzserver_dds_profile(merged, "copy", localhost_only)
        assert again.added == []
        assert again.data == merged

    def test_a_segment_size_fast_dds_cannot_read_is_refused(self):
        original = self._site_shm(b"<segment_size>big</segment_size>")
        with pytest.raises(DdsProfileError, match="<segment_size> contains 'big'"):
            merge_gzserver_dds_profile(original, "site.xml", localhost_only=False)


class TestApplyGzserverDdsProfileEnv:
    """gzserver's env names its copy, and loses ROS_LOCALHOST_ONLY only when the copy holds the localhost transports."""

    def test_the_shipped_profile_gets_a_copy(self, tmp_path: Path):
        env: dict[str, str] = {}
        resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path)
        copy = tmp_path / "gzserver_fastdds_profile.xml"
        assert resolution.source == "copy"
        assert resolution.path == str(copy) == env[DDS_PROFILE_ENV]
        assert resolution.added == [SEGMENT_SETTING]
        assert (
            copy.read_bytes()
            == merge_gzserver_dds_profile(
                profile_path().read_bytes(), "shipped", localhost_only=False
            ).data
        )

    def test_the_run_copy_is_kept_and_gzserver_gets_its_own(self, tmp_path: Path):
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("bare_profiles_no_namespace.xml"))
        run_env = {DDS_PROFILE_ENV: str(user_file)}
        run = apply_dds_profile_env(run_env, copy_dir=tmp_path / "copies")
        gzserver_env = dict(run_env)
        gzserver = apply_gzserver_dds_profile_env(gzserver_env, copy_dir=tmp_path / "copies")
        assert run_env[DDS_PROFILE_ENV] == run.path
        assert gzserver_env[DDS_PROFILE_ENV] == gzserver.path != run.path
        assert gzserver.added == [SEGMENT_SETTING]

    def test_localhost_only_is_removed_with_the_localhost_transports(self, tmp_path: Path, caplog):
        env = {LOCALHOST_ONLY_ENV: "1"}
        with caplog.at_level("INFO"):
            resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path)
        assert LOCALHOST_ONLY_ENV not in env
        assert resolution.added == [LOCALHOST_SETTING]
        assert b"<address>127.0.0.1</address>" in Path(env[DDS_PROFILE_ENV]).read_bytes()
        assert f"and starts without {LOCALHOST_ONLY_ENV}" in caplog.text

    @pytest.mark.parametrize("value", ["0", "true", "1 "])
    def test_only_the_value_1_turns_localhost_only_on(self, tmp_path: Path, value: str):
        env = {LOCALHOST_ONLY_ENV: value}
        resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path)
        assert env[LOCALHOST_ONLY_ENV] == value
        assert resolution.added == [SEGMENT_SETTING]

    def test_a_file_with_its_own_transports_is_used_as_it_is(self, tmp_path: Path, caplog):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with caplog.at_level("INFO"):
            resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert resolution.source == "user"
        assert env == {DDS_PROFILE_ENV: str(user_file)}
        assert not (tmp_path / "copies").exists()
        assert caplog.text == ""

    def test_a_udp_only_file_under_localhost_only_gets_a_copy(self, tmp_path: Path):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        env = {DDS_PROFILE_ENV: str(user_file), LOCALHOST_ONLY_ENV: "1"}
        resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert resolution.added == [_loopback("site_udp"), LOCALHOST_SETTING]
        copy = tmp_path / "copies" / "gzserver_fastdds_profile.xml"
        assert env == {DDS_PROFILE_ENV: str(copy)}
        assert _whitelist(copy.read_bytes(), "site_udp") == ["127.0.0.1"]

    def test_the_run_copy_under_localhost_only_reaches_gzserver_unchanged_on_udp(
        self, tmp_path: Path
    ):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(_fixture("both_settings.xml"))
        run_env = {DDS_PROFILE_ENV: str(user_file), LOCALHOST_ONLY_ENV: "1"}
        apply_dds_profile_env(run_env, copy_dir=tmp_path / "copies")
        gzserver_env = dict(run_env)
        gzserver = apply_gzserver_dds_profile_env(gzserver_env, copy_dir=tmp_path / "copies")
        assert gzserver.added == [LOCALHOST_SETTING]
        assert _whitelist(Path(gzserver.path).read_bytes(), "site_udp") == ["127.0.0.1"]

    def test_a_copy_that_holds_the_localhost_transports_drops_the_variable(self, tmp_path: Path):
        copy = tmp_path / "held.xml"
        copy.write_bytes(
            merge_gzserver_dds_profile(profile_path().read_bytes(), "shipped", True).data
        )
        env = {DDS_PROFILE_ENV: str(copy), LOCALHOST_ONLY_ENV: "1"}
        resolution = apply_gzserver_dds_profile_env(env, copy_dir=tmp_path / "copies")
        assert (resolution.source, resolution.path) == ("user", str(copy))
        assert env == {DDS_PROFILE_ENV: str(copy)}

    def test_a_missing_file_is_refused(self, tmp_path: Path):
        env = {DDS_PROFILE_ENV: str(tmp_path / "gone.xml")}
        with pytest.raises(DdsProfileError, match="which cannot be read"):
            apply_gzserver_dds_profile_env(env, copy_dir=tmp_path)


_BUFFER_BYTES = ISAAC_RECEIVE_BUFFER_BYTES


def _buffer(transport: str, held: int | None = None, tag: str = "receiveBufferSize") -> str:
    phrase = f"a receive buffer of {_BUFFER_BYTES} bytes for its {transport}"
    return phrase if held is None else f"{phrase} (the file set <{tag}> to {held})"


def _receive_buffers(data: bytes, transport_id: str) -> list[str | None]:
    """Return every receiveBufferSize of the first descriptor of *transport_id*."""
    descriptors = _profiles(data).findall("transport_descriptors/transport_descriptor")
    descriptor = next(d for d in descriptors if d.findtext("transport_id") == transport_id)
    return [s.text for s in descriptor.findall("receiveBufferSize")]


def _merge_buffer(data: bytes, localhost_only: bool = False, environ=None):
    return merge_receive_buffer_dds_profile(
        data, "site", localhost_only, _BUFFER_BYTES, environ or {}
    )


class TestMergeReceiveBufferDdsProfile:
    """Each UDP transport the default participant gets asks for the receive buffer."""

    _site = staticmethod(TestMergeUnderLocalhostOnly._site)
    _descriptor = staticmethod(TestMergeUnderLocalhostOnly._descriptor)

    def _one_udp(self, inner: bytes, kind: bytes = b"UDPv4") -> bytes:
        return self._site(
            self._descriptor(b"site_udp", kind, inner), b"<transport_id>site_udp</transport_id>"
        )

    @staticmethod
    def _builtin(mode: bytes, before: bytes = b"", after: bytes = b"") -> bytes:
        return _localhost_profile(
            before + b"<builtinTransports" + mode + b"</builtinTransports>" + after
        )

    def test_the_constant_is_the_buffer_every_default_host_grants_alike(self):
        assert ISAAC_RECEIVE_BUFFER_BYTES == 212_992

    def test_nvidia_file_gets_the_run_settings_and_the_buffer_by_insertion_only(self):
        original = _fixture("nvidia_isaac_sim.xml")
        merge = _merge_buffer(original)
        assert merge.added == [POOL_SETTING, WINDOW_SETTING, _buffer("transport UdpTransport")]
        assert set(_changes(original, merge.data)) == {"insert"}
        assert _receive_buffers(merge.data, "UdpTransport") == [str(_BUFFER_BYTES)]
        assert merge.data.startswith(original[: original.index(b"<profiles")])

    @pytest.mark.parametrize("localhost_only", [False, True])
    def test_merging_the_copy_again_changes_nothing(self, localhost_only: bool):
        merged = _merge_buffer(_fixture("nvidia_isaac_sim.xml"), localhost_only).data
        again = _merge_buffer(merged, localhost_only)
        assert again.added == []
        assert again.data == merged

    def test_localhost_only_keeps_the_transport_on_loopback_too(self):
        merge = _merge_buffer(_fixture("nvidia_isaac_sim.xml"), localhost_only=True)
        assert merge.added[-2:] == [_loopback("UdpTransport"), _buffer("transport UdpTransport")]
        assert _whitelist(merge.data, "UdpTransport") == ["127.0.0.1"]

    @pytest.mark.parametrize("kind", [b"UDPv4", b"UDPv6"])
    def test_a_smaller_buffer_is_raised_and_named(self, kind: bytes):
        merge = _merge_buffer(self._one_udp(b"<receiveBufferSize>65536</receiveBufferSize>", kind))
        assert merge.added == [_buffer("transport site_udp", held=65536)]
        assert _receive_buffers(merge.data, "site_udp") == [str(_BUFFER_BYTES)]

    def test_the_last_buffer_size_is_the_one_fast_dds_keeps(self):
        inner = (
            b"<receiveBufferSize>4194304</receiveBufferSize>"
            b"<receiveBufferSize>1000</receiveBufferSize>"
        )
        merge = _merge_buffer(self._one_udp(inner))
        assert merge.added == [_buffer("transport site_udp", held=1000)]
        assert _receive_buffers(merge.data, "site_udp") == ["4194304", str(_BUFFER_BYTES)]

    @pytest.mark.parametrize("held", [_BUFFER_BYTES, 4_194_304])
    def test_a_buffer_as_large_or_larger_is_kept(self, held: int):
        original = self._one_udp(f"<receiveBufferSize>{held}</receiveBufferSize>".encode())
        merge = _merge_buffer(original)
        assert (merge.added, merge.data) == ([], original)

    def test_a_value_is_read_past_a_comment_as_fast_dds_2_14_reads_it(self):
        original = self._one_udp(b"<receiveBufferSize><!-- site -->1048576</receiveBufferSize>")
        merge = _merge_buffer(original)
        assert (merge.added, merge.data) == ([], original)

    def test_an_environment_variable_in_a_value_is_resolved(self):
        original = self._one_udp(b"<receiveBufferSize>${SITE_RCVBUF}</receiveBufferSize>")
        assert _merge_buffer(original, environ={"SITE_RCVBUF": "1048576"}).added == []
        raised = _merge_buffer(original, environ={"SITE_RCVBUF": "65536"})
        assert raised.added == [_buffer("transport site_udp", held=65536)]

    def test_a_value_fast_dds_cannot_read_is_refused_with_what_it_read(self):
        original = self._one_udp(b"<receiveBufferSize>${SITE_RCVBUF}</receiveBufferSize>")
        with pytest.raises(DdsProfileError, match=r"contains '\$\{SITE_RCVBUF\}', parsed as ''"):
            _merge_buffer(original)
        with pytest.raises(DdsProfileError, match="cannot parse as a number"):
            _merge_buffer(self._one_udp(b"<receiveBufferSize>large</receiveBufferSize>"))

    def test_an_environment_variable_in_the_type_is_resolved(self):
        original = self._one_udp(b"", kind=b"${SITE_KIND}")
        merge = _merge_buffer(original, environ={"SITE_KIND": "UDPv6"})
        assert merge.added == [_buffer("transport site_udp")]

    def test_tcp_shared_memory_and_unnamed_transports_stay_as_written(self):
        original = self._site(
            self._descriptor(b"site_tcp", b"TCPv4")
            + self._descriptor(b"site_shm", b"SHM")
            + self._descriptor(b"spare_udp", b"UDPv4"),
            b"<transport_id>site_tcp</transport_id><transport_id>site_shm</transport_id>",
        )
        merge = _merge_buffer(original)
        assert (merge.added, merge.data) == ([], original)

    def test_every_named_udp_transport_gets_the_buffer(self):
        original = self._site(
            self._descriptor(b"site_v4", b"UDPv4") + self._descriptor(b"site_v6", b"UDPv6"),
            b"<transport_id>site_v4</transport_id><transport_id>site_v6</transport_id>",
        )
        merge = _merge_buffer(original)
        assert merge.added == [_buffer("transport site_v4"), _buffer("transport site_v6")]

    @pytest.mark.parametrize("mode", [b"UDPv4", b"UDPv6"])
    def test_a_built_in_udp_mode_gets_the_listen_buffer_before_it(self, mode: bytes):
        """Fast DDS builds the mode's transport as it reads the element, from the buffer read before it."""
        original = self._builtin(b">" + mode)
        merge = _merge_buffer(original)
        assert merge.added == [_buffer(f"built-in {mode.decode()} transport")]
        rtps = _rtps(merge.data)
        assert [c.tag for c in rtps][:2] == ["listenSocketBufferSize", "builtinTransports"]
        assert rtps.findtext("listenSocketBufferSize") == str(_BUFFER_BYTES)
        assert _merge_buffer(merge.data).added == []

    def test_a_smaller_listen_buffer_before_the_mode_is_raised(self):
        listen = b"<listenSocketBufferSize>65536</listenSocketBufferSize>"
        merge = _merge_buffer(self._builtin(b">UDPv4", before=listen))
        assert merge.added == [
            _buffer("built-in UDPv4 transport", held=65536, tag="listenSocketBufferSize")
        ]
        assert _rtps(merge.data).findtext("listenSocketBufferSize") == str(_BUFFER_BYTES)

    def test_a_larger_listen_buffer_before_the_mode_is_kept(self):
        listen = b"<listenSocketBufferSize>4194304</listenSocketBufferSize>"
        original = self._builtin(b">UDPv4", before=listen)
        assert _merge_buffer(original).data == original

    @pytest.mark.parametrize("held", [65536, 4_194_304])
    def test_a_listen_buffer_after_the_mode_moves_before_it(self, held: int):
        listen = f"<listenSocketBufferSize>{held}</listenSocketBufferSize>".encode()
        merge = _merge_buffer(self._builtin(b">UDPv4", after=listen))
        written = max(held, _BUFFER_BYTES)
        assert merge.added == [
            f"a receive buffer of {written} bytes for its built-in UDPv4 transport (the file set "
            f"<listenSocketBufferSize> to {held} after <builtinTransports>, too late for that "
            "transport)"
        ]
        rtps = _rtps(merge.data)
        assert [c.tag for c in rtps].count("listenSocketBufferSize") == 1
        assert [c.tag for c in rtps][:2] == ["listenSocketBufferSize", "builtinTransports"]
        assert rtps.findtext("listenSocketBufferSize") == str(written)

    @pytest.mark.parametrize(
        "mode",
        [b">DEFAULT", b">SHM", b">LARGE_DATA", b' sockets_size="64KB">UDPv4'],
    )
    def test_built_in_modes_with_shared_memory_or_their_own_size_stay(self, mode: bytes):
        original = self._builtin(mode)
        merge = _merge_buffer(original)
        assert (merge.added, merge.data) == ([], original)

    @pytest.mark.parametrize("where", ["before", "after"])
    def test_the_mode_gets_the_buffer_whatever_use_builtin_transports_says(self, where: str):
        """Fast DDS builds the mode's transport as it reads the element, and turns the other built-ins off."""
        off = {where: b"<useBuiltinTransports>false</useBuiltinTransports>"}
        merge = _merge_buffer(self._builtin(b">UDPv4", **off))
        assert merge.added == [_buffer("built-in UDPv4 transport")]

    def test_a_file_on_the_default_built_in_transports_gets_no_buffer(self):
        merge = _merge_buffer(_fixture("bare_profiles_no_namespace.xml"))
        assert merge.added == [POOL_SETTING, WINDOW_SETTING]
        assert b"BufferSize" not in merge.data


class TestApplyDdsProfileEnvWithTheReceiveBuffer:
    """With a receive buffer, a user's file gets one copy that holds it and the run's settings."""

    def test_a_users_file_gets_one_copy_with_the_buffer(self, tmp_path: Path, caplog):
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("nvidia_isaac_sim.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        with caplog.at_level("INFO"):
            resolution = apply_dds_profile_env(
                env, copy_dir=tmp_path / "copies", receive_buffer_bytes=_BUFFER_BYTES
            )
        copy = tmp_path / "copies" / "fastdds_profile.xml"
        assert resolution.source == "copy"
        assert resolution.path == str(copy) == env[DDS_PROFILE_ENV]
        assert resolution.added == [
            POOL_SETTING,
            WINDOW_SETTING,
            _buffer("transport UdpTransport"),
        ]
        assert _receive_buffers(copy.read_bytes(), "UdpTransport") == [str(_BUFFER_BYTES)]
        assert f"points to {user_file}. The run launches a copy, {copy}" in caplog.text
        assert user_file.read_bytes() == _fixture("nvidia_isaac_sim.xml")

    def test_a_second_call_keeps_the_copy(self, tmp_path: Path):
        user_file = tmp_path / "fastdds.xml"
        user_file.write_bytes(_fixture("nvidia_isaac_sim.xml"))
        env = {DDS_PROFILE_ENV: str(user_file)}
        first = apply_dds_profile_env(
            env, copy_dir=tmp_path / "copies", receive_buffer_bytes=_BUFFER_BYTES
        )
        again = apply_dds_profile_env(
            env, copy_dir=tmp_path / "again", receive_buffer_bytes=_BUFFER_BYTES
        )
        assert (again.source, again.path) == ("user", first.path)
        assert not (tmp_path / "again").exists()

    def test_the_shipped_profile_stays(self):
        env: dict[str, str] = {}
        resolution = apply_dds_profile_env(env, receive_buffer_bytes=_BUFFER_BYTES)
        assert (resolution.source, env[DDS_PROFILE_ENV]) == ("shipped", str(profile_path()))

    def test_a_value_is_resolved_from_the_env_it_changes(self, tmp_path: Path):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(
            TestMergeReceiveBufferDdsProfile()._one_udp(
                b"<receiveBufferSize>${SITE_RCVBUF}</receiveBufferSize>"
            )
        )
        env = {DDS_PROFILE_ENV: str(user_file), "SITE_RCVBUF": "1048576"}
        resolution = apply_dds_profile_env(
            env, copy_dir=tmp_path / "copies", receive_buffer_bytes=_BUFFER_BYTES
        )
        assert (resolution.source, resolution.path) == ("user", str(user_file))

    def test_a_value_fast_dds_cannot_read_names_the_users_file(self, tmp_path: Path):
        user_file = tmp_path / "site.xml"
        user_file.write_bytes(
            TestMergeReceiveBufferDdsProfile()._one_udp(
                b"<receiveBufferSize>large</receiveBufferSize>"
            )
        )
        env = {DDS_PROFILE_ENV: str(user_file)}
        with pytest.raises(
            DdsProfileError, match=f"points to {user_file}, whose <receiveBufferSize>"
        ):
            apply_dds_profile_env(
                env, copy_dir=tmp_path / "copies", receive_buffer_bytes=_BUFFER_BYTES
            )


class TestFindShmFallback:
    """A process that logged Fast DDS's segment failure names the run's error."""

    _FAILURE = (
        "2026-10-25 12:59:01.123 [RTPS_MSG_OUT Error] Failed to create segment "
        "fastrtps_6f48362e6e17d8f6: No such file or directory -> Function init\n"
    )

    def test_logs_without_the_line_are_no_error(self, tmp_path: Path):
        (tmp_path / "gzserver.log").write_text("[Msg] Loading world\n")
        assert find_shm_fallback(tmp_path, ("gzserver.log", "missing.log")) is None

    def test_one_log_with_the_line_is_named(self, tmp_path: Path):
        (tmp_path / "gzserver.log").write_text("[Msg] Loading world\n")
        (tmp_path / "contact_recorder.log").write_text(self._FAILURE)
        message = find_shm_fallback(tmp_path, ("gzserver.log", "contact_recorder.log"))
        assert message is not None
        assert message.startswith(
            'contact_recorder.log contains Fast DDS\'s "Failed to create segment"'
        )
        assert "or run fewer workers." in message

    def test_every_log_with_the_line_is_named_in_order(self, tmp_path: Path):
        for name in ("gzserver.log", "odom.log"):
            (tmp_path / name).write_text(self._FAILURE)
        message = find_shm_fallback(tmp_path, ("gzserver.log", "odom.log"))
        assert message is not None
        assert message.startswith("gzserver.log, odom.log contain Fast DDS's")
