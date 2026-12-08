# SPDX-License-Identifier: MIT
"""The Fast DDS profile every ROS 2 process of a run loads.

A run sets ``FASTRTPS_DEFAULT_PROFILES_FILE`` before any ROS 2 subprocess
starts. The shipped profile lets each process's send buffer pool grow and
gives every service response writer a 3 s ``max_blocking_time``. A profile
the user set stays in force: when it lacks a setting or sets it lower, the
run launches a copy of it that holds both. Under ``ROS_LOCALHOST_ONLY=1``
the copy also keeps each UDP transport of the file on the loopback
interface, as rmw_fastrtps on Humble keeps its own. gzserver launches a copy
that also gives its shared memory transport a 5 MiB segment. On Isaac Sim
the copy also gives each UDP transport of the file a larger receive buffer.
No other RMW reads these settings, so the run sets ``RMW_IMPLEMENTATION`` to
Fast DDS too.
"""

from __future__ import annotations

import atexit
import logging
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path
from typing import Literal, NoReturn

from pydantic import BaseModel, ConfigDict

from simsentry.adapters.process_group import run_command

logger = logging.getLogger(__name__)

DDS_PROFILE_ENV: str = "FASTRTPS_DEFAULT_PROFILES_FILE"
LOCALHOST_ONLY_ENV: str = "ROS_LOCALHOST_ONLY"
RMW_ENV: str = "RMW_IMPLEMENTATION"
RMW_ASSERT_ENV: str = "RCL_ASSERT_RMW_ID_MATCHES"
FAST_DDS_RMW: str = "rmw_fastrtps_cpp"
# A spawned worker and the Isaac child see only the run's RMW, and each
# seed's log names the one the shell set.
SHELL_RMW_ENV: str = "SIMSENTRY_SHELL_RMW_IMPLEMENTATION"

# rcl compares the RMW it loads with RMW_IMPLEMENTATION as its library loads,
# and exits with the reason when they differ or the RMW cannot load.
RMW_LOAD_CHECK: tuple[str, ...] = ("ros2", "topic", "list", "--no-daemon", "--spin-time", "0")
RMW_LOAD_CHECK_TIMEOUT_S: float = 30.0
_RCL_RMW_FAILURE = re.compile(r"\[rcl\]: (.*?RMW.*?exiting with -?\d+\.)")

# Must match the receiveBufferSize in the Pro package's Isaac Sim profile.
ISAAC_RECEIVE_BUFFER_BYTES: int = 212_992

# Must match the max_blocking_time in service_qos.xml.
SERVICE_RESPONSE_WINDOW_S: float = 3.0

# A stalled reader keeps every buffer gzserver sends it, and the 512 buffers
# of one segment held at most 4.2 MB of gzserver's messages.
GZSERVER_SEGMENT_BYTES: int = 5 * 1024 * 1024

# Fast DDS logs this at Error level when a process's segment does not fit in
# /dev/shm, and the process goes on over UDP alone.
SHM_SEGMENT_FAILURE: str = "Failed to create segment"
# A process creates its segment as it starts, so the line is near its log's top.
_SHM_FAILURE_READ_BYTES: int = 1024 * 1024

_PROFILE_NAME: str = "service_qos.xml"
_COPY_NAME: str = "fastdds_profile.xml"
_GZSERVER_COPY_NAME: str = "gzserver_fastdds_profile.xml"
_GZSERVER_UDP_ID: str = "simsentry_gzserver_udp"
_GZSERVER_SHM_ID: str = "simsentry_gzserver_shm"
_SERVICE_PROFILE_NAME: str = "service"
_ADDED_PARTICIPANT_NAME: str = "simsentry_run"
_WRITER_TAGS: tuple[str, ...] = ("data_writer", "publisher")
_INDENT_STEP: bytes = b"  "
_BOM: bytes = b"\xef\xbb\xbf"
_SPACE: bytes = b" \t\n\v\f\r"
_C_SPACE: str = "[ \t\n\v\f\r]*"
_INFINITE_DURATION = re.compile(
    _C_SPACE + "(DURATION_INFINITY|DURATION_INFINITE_SEC|DURATION_INFINITE_NSEC)" + _C_SPACE
)
_HEX_PREFIX = re.compile(_C_SPACE + "0[xX]")
_HEX_TEXT = re.compile(_C_SPACE + "0[xX]([0-9a-fA-F]+)")
_DECIMAL_TEXT = re.compile(_C_SPACE + "([+-]?[0-9]+)")
_TRUE_TEXTS: tuple[str, ...] = ("true", "True", "TRUE")
_FALSE_TEXTS: tuple[str, ...] = ("false", "False", "FALSE")
# Fast DDS 2.14 replaces each ${NAME} in a value with the environment variable.
_ENV_REFERENCE = re.compile(r"\$\{([A-Z_][A-Z0-9_]*)\}")
_ESCAPE = re.compile(r"\r\n|\n\r|\r|\n|&(?:(quot|amp|apos|lt|gt)|#x([0-9a-fA-F]+)|#([0-9]+));")
_NAMED_ENTITIES: dict[str, str] = {"quot": '"', "amp": "&", "apos": "'", "lt": "<", "gt": ">"}

POOL_SETTING: str = "a growing send buffer pool"
WINDOW_SETTING: str = f"a {SERVICE_RESPONSE_WINDOW_S:g} s service response window"
SEGMENT_SETTING: str = f"a {GZSERVER_SEGMENT_BYTES // 2**20} MiB shared memory segment"
LOCALHOST_SETTING: str = (
    f"the transports rmw_fastrtps uses under {LOCALHOST_ONLY_ENV}=1, with {SEGMENT_SETTING}"
)


def _indented(lines: list[str]) -> list[str]:
    return ["  " + line for line in lines]


_WINDOW_SEC: int = int(SERVICE_RESPONSE_WINDOW_S)
_WINDOW_NANOSEC: int = round((SERVICE_RESPONSE_WINDOW_S - _WINDOW_SEC) * 1e9)
_DYNAMIC_LINES: list[str] = ["<dynamic>true</dynamic>"]
_SEND_BUFFERS_LINES: list[str] = ["<send_buffers>", *_indented(_DYNAMIC_LINES), "</send_buffers>"]
_ALLOCATION_LINES: list[str] = ["<allocation>", *_indented(_SEND_BUFFERS_LINES), "</allocation>"]
_RTPS_LINES: list[str] = ["<rtps>", *_indented(_ALLOCATION_LINES), "</rtps>"]
_PARTICIPANT_LINES: list[str] = [
    f'<participant profile_name="{_ADDED_PARTICIPANT_NAME}" is_default_profile="true">',
    *_indented(_RTPS_LINES),
    "</participant>",
]
_MAX_BLOCKING_TIME_LINES: list[str] = [
    "<max_blocking_time>",
    f"  <sec>{_WINDOW_SEC}</sec>",
    f"  <nanosec>{_WINDOW_NANOSEC}</nanosec>",
    "</max_blocking_time>",
]
_RELIABILITY_LINES: list[str] = [
    "<reliability>",
    "  <kind>RELIABLE</kind>",
    *_indented(_MAX_BLOCKING_TIME_LINES),
    "</reliability>",
]
_QOS_LINES: list[str] = ["<qos>", *_indented(_RELIABILITY_LINES), "</qos>"]
_SERVICE_WRITER_LINES: list[str] = [
    f'<data_writer profile_name="{_SERVICE_PROFILE_NAME}">',
    *_indented(_QOS_LINES),
    "</data_writer>",
]
# Fast DDS sizes the built-in segment at twice the larger socket buffer setting.
# The send setting would also space every reliable writer's heartbeats further apart.
_LISTEN_BUFFER_LINES: list[str] = [
    f"<listenSocketBufferSize>{GZSERVER_SEGMENT_BYTES // 2}</listenSocketBufferSize>"
]
_SEGMENT_SIZE_LINES: list[str] = [f"<segment_size>{GZSERVER_SEGMENT_BYTES}</segment_size>"]
# rmw_fastrtps puts these two in place of the built-in transports under
# ROS_LOCALHOST_ONLY=1, its shared memory segment at Fast DDS's 512 KB default.
_LOCALHOST_DESCRIPTOR_LINES: list[str] = [
    "<transport_descriptor>",
    f"  <transport_id>{_GZSERVER_UDP_ID}</transport_id>",
    "  <type>UDPv4</type>",
    "  <interfaceWhiteList>",
    "    <address>127.0.0.1</address>",
    "  </interfaceWhiteList>",
    "</transport_descriptor>",
    "<transport_descriptor>",
    f"  <transport_id>{_GZSERVER_SHM_ID}</transport_id>",
    "  <type>SHM</type>",
    *_indented(_SEGMENT_SIZE_LINES),
    "</transport_descriptor>",
]
_TRANSPORT_DESCRIPTORS_LINES: list[str] = [
    "<transport_descriptors>",
    *_indented(_LOCALHOST_DESCRIPTOR_LINES),
    "</transport_descriptors>",
]
_TRANSPORT_ID_LINES: list[str] = [
    f"<transport_id>{_GZSERVER_UDP_ID}</transport_id>",
    f"<transport_id>{_GZSERVER_SHM_ID}</transport_id>",
]
_USER_TRANSPORTS_LINES: list[str] = [
    "<userTransports>",
    *_indented(_TRANSPORT_ID_LINES),
    "</userTransports>",
]
_BUILTIN_TRANSPORTS_OFF_LINES: list[str] = ["<useBuiltinTransports>false</useBuiltinTransports>"]
# Under ROS_LOCALHOST_ONLY=1 rmw_fastrtps limits only its own UDPv4 transport to 127.0.0.1.
_LOOPBACK_ADDRESSES: dict[str, str] = {"UDPv4": "127.0.0.1", "UDPv6": "::1"}
_UDP_TRANSPORT_TYPES: tuple[str, ...] = ("UDPv4", "UDPv6")
_BUILTIN_TRANSPORTS: tuple[str, ...] = (
    "NONE",
    "DEFAULT",
    "DEFAULTv6",
    "SHM",
    "UDPv4",
    "UDPv6",
    "LARGE_DATA",
    "LARGE_DATAv6",
)
# Fast DDS adds a UDP transport on every interface for each of these as it parses the participant.
_UDP_BUILTIN_TRANSPORTS: tuple[str, ...] = tuple(
    v for v in _BUILTIN_TRANSPORTS if v not in ("NONE", "SHM")
)


def _whitelist_lines(address: str) -> list[str]:
    return ["<interfaceWhiteList>", f"  <address>{address}</address>", "</interfaceWhiteList>"]


class DdsProfileError(ValueError):
    """The run's ROS 2 processes cannot load Fast DDS with the run's profile."""


class DdsProfileResolution(BaseModel):
    """The profile file a ROS 2 process of the run loads.

    Attributes:
        path: The file the environment names.
        source: ``shipped`` for SimSentry's own profile, ``user`` for a file
            the user set that already holds the settings, ``copy`` for the
            run's copy of a profile with the settings added.
        added: What the copy adds, one phrase per setting.
        replaced_rmw: The ``RMW_IMPLEMENTATION`` the shell set, when the run
            replaced it with Fast DDS.
    """

    model_config = ConfigDict(extra="forbid")

    path: str
    source: Literal["shipped", "user", "copy"]
    added: list[str]
    replaced_rmw: str | None = None


class DdsProfileMerge(BaseModel):
    """A profile file that holds the run's settings, and what was added to it.

    Attributes:
        data: The file's bytes, equal to the input when nothing was added.
        added: One phrase per setting that was added or changed.
        localhost_transports: Whether *data* holds the localhost transports
            in place of the built-in ones, so the process must start without
            ``ROS_LOCALHOST_ONLY``.
    """

    model_config = ConfigDict(extra="forbid")

    data: bytes
    added: list[str]
    localhost_transports: bool = False


class _Element(BaseModel):
    """An element of the profile file, with the byte offsets of its tags.

    Attributes:
        start: Offset of the start tag's ``<``.
        inner_start: Offset just past the start tag of an element that has an
            end tag.
        end: Offset of the end tag's ``</``, or, for an empty-element tag,
            the offset just past its ``/>``.
        empty: Whether the element is written as an empty-element tag.
        value: The first child when it is text, which tinyxml2's
            ``Query*Text`` reads.
        text: The first child other than a comment when it is text, which
            tinyxml2's ``GetText`` reads.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    attrs: dict[str, str]
    start: int
    inner_start: int = -1
    end: int = -1
    empty: bool = False
    value: str | None = None
    text: str | None = None
    children: list[_Element] = []

    def child(self, *names: str) -> _Element | None:
        return next((c for c in self.children if c.name in names), None)


def _decode(raw: bytes, entities: bool = True) -> str:
    """Return *raw* as tinyxml2 returns a value: line ends as LF, and references resolved with *entities*."""

    def replace(match: re.Match[str]) -> str:
        if not match.group(0).startswith("&"):
            return "\n"
        if not entities:
            return match.group(0)
        if match.group(1):
            return _NAMED_ENTITIES[match.group(1)]
        code = int(match.group(2), 16) if match.group(2) else int(match.group(3))
        return chr(code) if code <= 0x10FFFF else match.group(0)

    return _ESCAPE.sub(replace, raw.decode("utf-8", "surrogateescape"))


def _is_name_start(byte: int) -> bool:
    return byte >= 0x80 or 0x41 <= byte <= 0x5A or 0x61 <= byte <= 0x7A or byte in b":_"


def _is_name_byte(byte: int) -> bool:
    return _is_name_start(byte) or 0x30 <= byte <= 0x39 or byte in b".-"


class _Reader:
    """Reads a profile file the way tinyxml2 9 and 10 parse one, keeping each element's byte offsets."""

    def __init__(self, data: bytes, name: str) -> None:
        nul = data.find(b"\0")
        self._data = data
        self._size = len(data) if nul < 0 else nul
        self._name = name

    def document(self) -> _Element:
        """Return the document, an element with no name whose children are the top-level elements."""
        document = _Element(name="", attrs={}, start=0)
        offset = self._skip_space(0)
        if self._data.startswith(_BOM, offset):
            offset += len(_BOM)
        if offset >= self._size:
            self._fail(offset, "the file is empty")
        self._nodes(offset, document)
        return document

    def _fail(self, offset: int, reason: str) -> NoReturn:
        line = self._data.count(b"\n", 0, offset) + 1
        raise DdsProfileError(
            f"{DDS_PROFILE_ENV} points to {self._name}, which Fast DDS cannot parse as a profile file "
            f"(line {line}: {reason}). Every ROS 2 process of the run would run without it. "
            "Unset the variable, or point it at a Fast DDS profile file."
        )

    def _skip_space(self, offset: int) -> int:
        while offset < self._size and self._data[offset] in _SPACE:
            offset += 1
        return offset

    def _name_end(self, offset: int) -> int:
        if offset >= self._size or not _is_name_start(self._data[offset]):
            return offset
        offset += 1
        while offset < self._size and _is_name_byte(self._data[offset]):
            offset += 1
        return offset

    def _past(self, offset: int, terminator: bytes, start: int, what: str) -> int:
        found = self._data.find(terminator, offset, self._size)
        if found < 0:
            self._fail(start, f"the {what} is not closed")
        return found + len(terminator)

    def _nodes(self, offset: int, parent: _Element) -> tuple[int, int, str] | None:
        """Read the nodes under *parent* from *offset*, up to the end tag that closes them.

        Returns:
            The end tag's offset, the offset past it and its name, or None
            when the data ends first.
        """
        first = True
        before_other = True
        only_declarations = True
        while offset < self._size:
            start = offset
            offset = self._skip_space(offset)
            if offset >= self._size:
                break
            value: str | None = None
            if self._data.startswith(b"<?", offset):
                if parent.name or not only_declarations:
                    self._fail(offset, "a <? ?> declaration follows other content")
                offset = self._past(offset + 2, b"?>", offset, "<? ?> declaration")
                kind = "declaration"
            elif self._data.startswith(b"<!--", offset):
                offset = self._past(offset + 4, b"-->", offset, "comment")
                kind = "comment"
            elif self._data.startswith(b"<![CDATA[", offset):
                end = self._past(offset + 9, b"]]>", offset, "CDATA section")
                value = _decode(self._data[offset + 9 : end - 3], entities=False)
                offset, kind = end, "text"
            elif self._data.startswith(b"<!", offset):
                offset = self._past(offset + 2, b">", offset, "<! declaration")
                kind = "unknown"
            elif self._data.startswith(b"<", offset):
                element, tag_start, offset, tag = self._element(offset)
                if element is None:
                    return tag_start, offset, tag
                parent.children.append(element)
                kind = "element"
            else:
                end = self._data.find(b"<", start, self._size)
                if end < 0 or end + 1 >= self._size:
                    self._fail(start, "text runs to the end of the file")
                value = _decode(self._data[start:end])
                offset, kind = end, "text"
            if first:
                parent.value = value
                first = False
            if before_other and kind != "comment":
                parent.text = value
                before_other = False
            only_declarations = only_declarations and kind == "declaration"
        return None

    def _element(self, start: int) -> tuple[_Element | None, int, int, str]:
        """Read the tag at *start*, and the element's children when it has an end tag.

        Returns:
            The element, or None for an end tag; the tag's offset; the offset
            past the element; and the tag's name.
        """
        offset = self._skip_space(start + 1)
        closing = self._data.startswith(b"/", offset)
        if closing:
            offset += 1
        name_end = self._name_end(offset)
        if name_end == offset:
            self._fail(start, "a tag has no name")
        tag = _decode(self._data[offset:name_end], entities=False)
        attrs: dict[str, str] = {}
        offset = name_end
        while True:
            offset = self._skip_space(offset)
            if offset >= self._size:
                self._fail(start, f"the tag <{tag}> is not closed")
            if _is_name_start(self._data[offset]):
                offset = self._attribute(offset, start, tag, attrs)
            elif self._data.startswith(b">", offset):
                offset += 1
                break
            elif self._data.startswith(b"/>", offset):
                element = _Element(name=tag, attrs=attrs, start=start, end=offset + 2, empty=True)
                return element, start, offset + 2, tag
            else:
                self._fail(start, f"the tag <{tag}> is not well formed")
        if closing:
            return None, start, offset, tag
        element = _Element(name=tag, attrs=attrs, start=start, inner_start=offset)
        end_tag = self._nodes(offset, element)
        if end_tag is None:
            self._fail(start, f"<{tag}> is not closed")
        end_start, offset, end_name = end_tag
        if end_name != tag:
            self._fail(end_start, f"</{end_name}> closes <{tag}>")
        element.end = end_start
        return element, start, offset, tag

    def _attribute(self, offset: int, start: int, tag: str, attrs: dict[str, str]) -> int:
        """Read the attribute at *offset* into *attrs* and return the offset past it."""
        name_end = self._name_end(offset)
        attr = _decode(self._data[offset:name_end], entities=False)
        offset = self._skip_space(name_end)
        if not self._data.startswith(b"=", offset):
            self._fail(start, f"the attribute {attr} of <{tag}> has no value")
        offset = self._skip_space(offset + 1)
        quote = self._data[offset : offset + 1]
        if offset >= self._size or quote not in (b'"', b"'"):
            self._fail(start, f"the value of the attribute {attr} of <{tag}> is not quoted")
        end = self._data.find(quote, offset + 1, self._size)
        if end < 0:
            self._fail(start, f"the value of the attribute {attr} of <{tag}> is not closed")
        if attr in attrs:
            self._fail(start, f"<{tag}> sets the attribute {attr} twice")
        attrs[attr] = _decode(self._data[offset + 1 : end])
        return end + 1


class _Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int
    end: int
    text: bytes


def profile_path() -> Path:
    """Return the absolute path of the shipped Fast DDS profile."""
    return Path(__file__).parent / "dds_profiles" / _PROFILE_NAME


def _profiles_element(document: _Element) -> _Element | None:
    """Return the profiles element Fast DDS extracts, the first under a dds root or the first at the top."""
    dds = document.child("dds")
    if dds is not None:
        return dds.child("profiles")
    return document.child("profiles")


def _line_indent(data: bytes, offset: int) -> bytes | None:
    """Return the whitespace that opens the line *offset* is on, or None when text precedes it."""
    line_start = data.rfind(b"\n", 0, offset) + 1
    prefix = data[line_start:offset]
    return prefix if prefix.strip() == b"" else None


def _indent_step(data: bytes, parent_indent: bytes, end_offset: int) -> bytes:
    """Return the file's own indentation step, read from the line before *end_offset*."""
    line_start = data.rfind(b"\n", 0, end_offset) + 1
    previous_start = data.rfind(b"\n", 0, line_start - 1) + 1
    previous = data[previous_start : line_start - 1]
    child_indent = previous[: len(previous) - len(previous.lstrip())]
    if previous.strip() and len(child_indent) > len(parent_indent):
        return child_indent[len(parent_indent) :]
    return _INDENT_STEP


def _element_span_end(data: bytes, element: _Element) -> int:
    return element.end if element.empty else data.index(b">", element.end) + 1


def _newline(data: bytes) -> bytes:
    return b"\r\n" if b"\r\n" in data else b"\n"


def _block(lines: list[str], indent: bytes | None, step: bytes, newline: bytes) -> bytes:
    """Lay *lines* out at *indent*, their own two-space nesting widened to *step*, or on one line."""
    if indent is None:
        return "".join(line.strip() for line in lines).encode("ascii")
    laid_out = []
    for line in lines:
        depth = (len(line) - len(line.lstrip())) // 2
        laid_out.append(indent + step * depth + line.strip().encode("ascii"))
    return newline.join(laid_out)


def _opened_tag(data: bytes, element: _Element) -> bytes:
    """Return the start tag of an empty-element tag, its ``/>`` written as ``>``."""
    tag = data[element.start : element.end]
    return tag[: tag.rfind(b"/")].rstrip() + b">"


def _append_child(data: bytes, parent: _Element, lines: list[str]) -> _Edit:
    """Return the edit that puts *lines* last inside *parent*."""
    name = parent.name.encode("ascii")
    newline = _newline(data)
    if parent.empty:
        span_end = parent.end
        open_tag = _opened_tag(data, parent)
        indent = _line_indent(data, parent.start)
        if indent is None:
            return _Edit(
                start=parent.start,
                end=span_end,
                text=open_tag + _block(lines, None, _INDENT_STEP, newline) + b"</" + name + b">",
            )
        step = _indent_step(data, indent, parent.start)
        return _Edit(
            start=parent.start,
            end=span_end,
            text=open_tag
            + newline
            + _block(lines, indent + step, step, newline)
            + newline
            + indent
            + b"</"
            + name
            + b">",
        )
    indent = _line_indent(data, parent.end)
    if indent is None:
        return _append_element(data, parent, _block(lines, None, _INDENT_STEP, newline))
    step = _indent_step(data, indent, parent.end)
    return _append_element(data, parent, _block(lines, indent + step, step, newline).lstrip())


def _append_element(data: bytes, parent: _Element, element: bytes) -> _Edit:
    """Return the edit that puts *element*, already written, last inside *parent*, which has an end tag."""
    indent = _line_indent(data, parent.end)
    if indent is None:
        return _Edit(start=parent.end, end=parent.end, text=element)
    step = _indent_step(data, indent, parent.end)
    return _Edit(start=parent.end, end=parent.end, text=step + element + _newline(data) + indent)


def _replace_element(data: bytes, element: _Element, lines: list[str]) -> _Edit:
    """Return the edit that puts *lines* in place of the whole *element*."""
    span_end = _element_span_end(data, element)
    indent = _line_indent(data, element.start)
    newline = _newline(data)
    if indent is None:
        return _Edit(
            start=element.start, end=span_end, text=_block(lines, None, _INDENT_STEP, newline)
        )
    step = _indent_step(data, indent, element.start)
    return _Edit(
        start=element.start, end=span_end, text=_block(lines, indent, step, newline).lstrip()
    )


def _remove_element(data: bytes, element: _Element) -> _Edit:
    """Return the edit that takes *element* out, with its line when nothing else is on it."""
    span_end = _element_span_end(data, element)
    line_start = data.rfind(b"\n", 0, element.start) + 1
    line_end = data.find(b"\n", span_end)
    line_end = len(data) if line_end < 0 else line_end + 1
    if not data[line_start : element.start].strip() and not data[span_end:line_end].strip():
        return _Edit(start=line_start, end=line_end, text=b"")
    return _Edit(start=element.start, end=span_end, text=b"")


def _insert_before(data: bytes, element: _Element, lines: list[str]) -> _Edit:
    """Return the edit that puts *lines* just before *element*, at its indentation."""
    indent = _line_indent(data, element.start)
    newline = _newline(data)
    if indent is None:
        text = _block(lines, None, _INDENT_STEP, newline)
    else:
        step = _indent_step(data, indent, element.start)
        text = _block(lines, indent, step, newline).lstrip() + newline + indent
    return _Edit(start=element.start, end=element.start, text=text)


def _to_int(text: str) -> int | None:
    """Return the number tinyxml2's ``ToInt`` and ``ToUnsigned`` read from *text*, or None."""
    if _HEX_PREFIX.match(text):
        match = _HEX_TEXT.match(text)
        return int(match.group(1), 16) if match else None
    match = _DECIMAL_TEXT.match(text)
    return int(match.group(1)) if match else None


def _read_bool(element: _Element, name: str) -> bool:
    """Return the boolean Fast DDS reads from *element*, as tinyxml2's ``ToBool`` reads it."""
    text = element.value
    number = _to_int(text) if text is not None else None
    if number is not None:
        return number != 0
    if text in _TRUE_TEXTS:
        return True
    if text in _FALSE_TEXTS:
        return False
    held = repr(text) if text is not None else "no text"
    raise DdsProfileError(
        f"{DDS_PROFILE_ENV} points to {name}, whose <{element.name}> contains {held}, which Fast DDS "
        "cannot parse as a boolean. Fix the file, or unset the variable."
    )


def _read_unsigned(element: _Element | None, name: str) -> int:
    """Return the number tinyxml2's ``QueryUnsignedText`` reads from *element*, 0 when it is absent."""
    if element is None:
        return 0
    number = _to_int(element.value) if element.value is not None else None
    if number is None:
        held = repr(element.value) if element.value is not None else "no text"
        raise DdsProfileError(
            f"{DDS_PROFILE_ENV} points to {name}, whose <{element.name}> contains {held}, which "
            "Fast DDS cannot parse as a number. Fix the file, or unset the variable."
        )
    return number % 2**32


def _read_duration_s(element: _Element, name: str) -> float | None:
    """Return the seconds Fast DDS's ``getXMLDuration`` reads from *element*, None for an infinite one."""

    def refuse(what: str) -> NoReturn:
        raise DdsProfileError(
            f"{DDS_PROFILE_ENV} points to {name}, whose <{element.name}> {what}, which Fast DDS "
            "cannot parse as a duration. Fix the file, or unset the variable."
        )

    if element.text is not None and _INFINITE_DURATION.fullmatch(element.text):
        if element.children:
            refuse("contains DURATION_INFINITY next to <sec> or <nanosec>")
        return None
    if not element.children:
        refuse("contains neither <sec> nor <nanosec>")
    seconds = nanoseconds = 0
    for part in element.children:
        if part.name not in ("sec", "nanosec"):
            refuse(f"contains <{part.name}>")
        if part.text is None:
            refuse(f"contains a <{part.name}> with no text")
        if _INFINITE_DURATION.fullmatch(part.text):
            return None
        number = _to_int(part.value) if part.value is not None else None
        if number is None:
            refuse(f"contains <{part.name}>{part.text}</{part.name}>")
        if part.name == "sec":
            seconds = number
        else:
            nanoseconds = number % 2**32
    return seconds + nanoseconds / 1e9


def _default_participant(profiles: _Element) -> _Element | None:
    """Return the participant profile Fast DDS takes as the default, or None."""
    # Fast DDS skips a profile with no profile_name or one an earlier profile holds.
    taken: set[str] = set()
    default = None
    for participant in profiles.children:
        profile_name = participant.attrs.get("profile_name")
        if participant.name != "participant" or not profile_name or profile_name in taken:
            continue
        taken.add(profile_name)
        if participant.attrs.get("is_default_profile") == "true":
            default = participant
    return default


def _check_participants(profiles: _Element, name: str, localhost_only: bool) -> None:
    """Refuse a file whose participant profiles Fast DDS refuses for a setting the copy reads."""
    for participant in profiles.children:
        if participant.name != "participant":
            continue
        holder = participant.attrs.get("profile_name") or "with no profile_name"
        rtps = participant.child("rtps")
        groups = [(participant.children, "")]
        if rtps is not None:
            groups.append((rtps.children, " in <rtps>"))
        for settings, where in groups:
            seen: set[str] = set()
            for setting in settings:
                if setting.name in seen:
                    raise DdsProfileError(
                        f"{DDS_PROFILE_ENV} points to {name}, whose participant profile {holder} "
                        f"sets <{setting.name}> twice{where}, and Fast DDS rejects such a file. "
                        "Every ROS 2 process of the run would run without it. Fix the file, or "
                        "unset the variable."
                    )
                seen.add(setting.name)
        builtins = rtps.child("builtinTransports") if rtps is not None else None
        if localhost_only and builtins is not None and builtins.text not in _BUILTIN_TRANSPORTS:
            held = repr(builtins.text) if builtins.text is not None else "no text"
            values = ", ".join(_BUILTIN_TRANSPORTS)
            raise DdsProfileError(
                f"{DDS_PROFILE_ENV} points to {name}, whose <builtinTransports> contains {held}. Under "
                f"{LOCALHOST_ONLY_ENV}=1 the run keeps every UDP transport on loopback, and it "
                f"accepts only {values} there, as Fast DDS 2.6 does. Write one of them, or unset "
                f"{DDS_PROFILE_ENV}."
            )


def _pool_edits(data: bytes, profiles: _Element, name: str) -> tuple[list[_Edit], str | None]:
    """Return the edits that let the default participant's send buffer pool grow."""
    participant = _default_participant(profiles)
    if participant is None:
        taken = {p.attrs.get("profile_name") for p in profiles.children if p.name == "participant"}
        if _ADDED_PARTICIPANT_NAME in taken:
            raise DdsProfileError(
                f"{DDS_PROFILE_ENV} points to {name}, which has a participant profile named "
                f"{_ADDED_PARTICIPANT_NAME} and no default participant profile that Fast DDS accepts. "
                "The run cannot add its default participant profile. Mark one profile with a "
                "profile_name of its own as the default, or unset the variable."
            )
        return [_append_child(data, profiles, _PARTICIPANT_LINES)], POOL_SETTING
    rtps = participant.child("rtps")
    if rtps is None:
        return [_append_child(data, participant, _RTPS_LINES)], POOL_SETTING
    allocation = rtps.child("allocation")
    if allocation is None:
        return [_append_child(data, rtps, _ALLOCATION_LINES)], POOL_SETTING
    send_buffers = allocation.child("send_buffers")
    if send_buffers is None:
        return [_append_child(data, allocation, _SEND_BUFFERS_LINES)], POOL_SETTING
    dynamic = send_buffers.child("dynamic")
    if dynamic is None:
        return [_append_child(data, send_buffers, _DYNAMIC_LINES)], POOL_SETTING
    if _read_bool(dynamic, name):
        return [], None
    return (
        [_replace_element(data, dynamic, _DYNAMIC_LINES)],
        f"{POOL_SETTING} (the file set <dynamic> to {(dynamic.value or '').strip()})",
    )


def _writer_window_edits(
    data: bytes, writer: _Element, name: str
) -> tuple[list[_Edit], str | None]:
    """Return the edits that give *writer* the response window."""
    qos = writer.child("qos")
    if qos is None:
        return [_append_child(data, writer, _QOS_LINES)], WINDOW_SETTING
    reliability = qos.child("reliability")
    if reliability is None:
        return [_append_child(data, qos, _RELIABILITY_LINES)], WINDOW_SETTING
    blocking = reliability.child("max_blocking_time")
    if blocking is None:
        return [_append_child(data, reliability, _MAX_BLOCKING_TIME_LINES)], WINDOW_SETTING
    window_s = _read_duration_s(blocking, name)
    if window_s is None or window_s >= SERVICE_RESPONSE_WINDOW_S:
        return [], None
    return (
        [_replace_element(data, blocking, _MAX_BLOCKING_TIME_LINES)],
        f"{WINDOW_SETTING} (the file set {window_s:g} s)",
    )


def _window_edits(data: bytes, profiles: _Element, name: str) -> tuple[list[_Edit], str | None]:
    """Return the edits that give every service response writer the response window."""
    writers = [w for w in profiles.children if w.name in _WRITER_TAGS]
    service = next(
        (w for w in writers if w.attrs.get("profile_name") == _SERVICE_PROFILE_NAME), None
    )
    if service is not None:
        return _writer_window_edits(data, service, name)
    defaults = [w for w in writers if w.attrs.get("is_default_profile") == "true"]
    if not defaults or defaults[-1].empty:
        return [_append_child(data, profiles, _SERVICE_WRITER_LINES)], WINDOW_SETTING
    # A profile starts from Fast DDS's built-in writer QoS, so service copies the default writer.
    default = defaults[-1]
    edits, _ = _writer_window_edits(data, default, name)
    if not edits:
        return [], None
    inner = data[default.inner_start : default.end]
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        offset = default.inner_start
        inner = inner[: edit.start - offset] + edit.text + inner[edit.end - offset :]
    tag = default.name.encode("ascii")
    service_tag = f'<{default.name} profile_name="{_SERVICE_PROFILE_NAME}">'.encode("ascii")
    return (
        [_append_element(data, profiles, service_tag + inner + b"</" + tag + b">")],
        f"{WINDOW_SETTING} (in a service profile copied from the default writer profile "
        f"{default.attrs.get('profile_name', '')})",
    )


def _localhost_edits(
    data: bytes, profiles: _Element, participant: _Element, rtps: _Element, builtins_on: bool
) -> list[_Edit]:
    """Return the edits that put the localhost transports, with gzserver's segment, in place of the built-in ones."""
    edits = []
    # Fast DDS looks each transport id up as it parses the participant, so the descriptors go first.
    descriptors = next(
        (
            d
            for d in profiles.children
            if d.name == "transport_descriptors" and d.start < participant.start
        ),
        None,
    )
    if descriptors is None:
        edits.append(_insert_before(data, participant, _TRANSPORT_DESCRIPTORS_LINES))
    else:
        edits.append(_append_child(data, descriptors, _LOCALHOST_DESCRIPTOR_LINES))
    rtps_lines = []
    user_transports = rtps.child("userTransports")
    if user_transports is None:
        rtps_lines += _USER_TRANSPORTS_LINES
    else:
        edits.append(_append_child(data, user_transports, _TRANSPORT_ID_LINES))
    builtins = rtps.child("useBuiltinTransports")
    if builtins is None:
        rtps_lines += _BUILTIN_TRANSPORTS_OFF_LINES
    elif builtins_on:
        edits.append(_replace_element(data, builtins, _BUILTIN_TRANSPORTS_OFF_LINES))
    if rtps_lines:
        edits.append(_append_child(data, rtps, rtps_lines))
    return edits


def _named_descriptors(
    profiles: _Element, participant: _Element, rtps: _Element
) -> list[tuple[str, _Element]]:
    """Return each transport id *participant* names, with the descriptor Fast DDS reads for it."""
    user_transports = rtps.child("userTransports")
    if user_transports is None:
        return []
    # Fast DDS keeps the first descriptor of an id and looks the ids up as it parses the participant.
    descriptors: dict[str, _Element] = {}
    for group in profiles.children:
        if group.name != "transport_descriptors" or group.start > participant.start:
            continue
        for descriptor in group.children:
            transport_id = descriptor.child("transport_id")
            if (
                descriptor.name == "transport_descriptor"
                and transport_id is not None
                and transport_id.text
            ):
                descriptors.setdefault(transport_id.text, descriptor)
    named = [t.text for t in user_transports.children if t.name == "transport_id" and t.text]
    return [(i, descriptors[i]) for i in dict.fromkeys(named) if i in descriptors]


def _loopback_edits(data: bytes, profiles: _Element) -> tuple[list[_Edit], list[str]]:
    """Return the edits that keep each UDP transport of the default participant on the loopback interface, and what they add."""
    participant = _default_participant(profiles)
    rtps = participant.child("rtps") if participant is not None else None
    if participant is None or rtps is None:
        return [], []
    edits, added = [], []
    builtins = rtps.child("builtinTransports")
    if builtins is not None and builtins.text in _UDP_BUILTIN_TRANSPORTS:
        edits.append(_remove_element(data, builtins))
        added.append(
            f"the transports rmw_fastrtps uses under {LOCALHOST_ONLY_ENV}=1 in place of the "
            f"file's <builtinTransports> {builtins.text}"
        )
    for transport_id, descriptor in _named_descriptors(profiles, participant, rtps):
        kind = descriptor.child("type")
        loopback = _LOOPBACK_ADDRESSES.get(kind.text or "") if kind is not None else None
        if loopback is None:
            continue
        # Fast DDS adds up the addresses of every <interfaceWhiteList>, so each one is replaced.
        whitelists = [c for c in descriptor.children if c.name == "interfaceWhiteList"]
        held = [a for w in whitelists for a in w.children]
        # Fast DDS 2.6 refuses <interfaces>, and 2.14 reads its allowlist before any whitelist.
        interfaces = [c for c in descriptor.children if c.name == "interfaces"]
        if (
            not interfaces
            and held
            and all(a.name == "address" and a.text == loopback for a in held)
        ):
            continue
        phrase = f"{loopback} as the only interface address of its transport {transport_id}"
        edits += [_remove_element(data, e) for e in interfaces]
        details = []
        if whitelists:
            edits += [_replace_element(data, w, _whitelist_lines(loopback)) for w in whitelists]
            listed = ", ".join(a.text for a in held if a.text) or "no address"
            details.append(f"<interfaceWhiteList> held {listed}")
        else:
            edits.append(_append_child(data, descriptor, _whitelist_lines(loopback)))
        if interfaces:
            entries = [i for e in interfaces for c in e.children for i in c.children]
            named = ", ".join(i.attrs["name"] for i in entries if "name" in i.attrs)
            details.append(f"<interfaces> named {named or 'no interface'}")
        added.append(f"{phrase} (the file's {' and its '.join(details)})" if details else phrase)
    return edits, added


def _user_shm_edits(
    data: bytes, profiles: _Element, participant: _Element, rtps: _Element, name: str
) -> tuple[list[_Edit], list[str]]:
    """Return the edits that give each shared memory transport the participant names gzserver's segment, and what they add."""
    edits, added = [], []
    for transport_id, descriptor in _named_descriptors(profiles, participant, rtps):
        kind = descriptor.child("type")
        if kind is None or kind.text != "SHM":
            continue
        # Fast DDS reads every <segment_size>, so the last one holds.
        sizes = [c for c in descriptor.children if c.name == "segment_size"]
        size = _read_unsigned(sizes[-1] if sizes else None, name)
        if size >= GZSERVER_SEGMENT_BYTES:
            continue
        if not sizes:
            edits.append(_append_child(data, descriptor, _SEGMENT_SIZE_LINES))
            added.append(f"{SEGMENT_SETTING} for its transport {transport_id}")
        else:
            edits.append(_replace_element(data, sizes[-1], _SEGMENT_SIZE_LINES))
            added.append(
                f"{SEGMENT_SETTING} for its transport {transport_id} (the file set "
                f"<segment_size> to {size})"
            )
    return edits, added


def _segment_edits(
    data: bytes, profiles: _Element, name: str, localhost_only: bool
) -> tuple[list[_Edit], list[str], bool]:
    """Return the edits that give the default participant's shared memory transports gzserver's segment.

    Returns:
        The edits, one phrase per setting they add or raise, and whether
        the copy holds the localhost transports.
    """
    participant = _default_participant(profiles)
    rtps = participant.child("rtps") if participant is not None else None
    assert participant is not None and rtps is not None
    edits, added = _user_shm_edits(data, profiles, participant, rtps, name)
    builtins = rtps.child("useBuiltinTransports")
    builtins_on = builtins is None or _read_bool(builtins, name)
    if localhost_only:
        # rmw_fastrtps adds its two transports under ROS_LOCALHOST_ONLY=1 whatever the profile sets.
        user_transports = rtps.child("userTransports")
        if user_transports is not None and any(
            t.name == "transport_id" and t.text == _GZSERVER_SHM_ID
            for t in user_transports.children
        ):
            return edits, added, True
        localhost = _localhost_edits(data, profiles, participant, rtps, builtins_on)
        return [*edits, *localhost], [*added, LOCALHOST_SETTING], True
    if not builtins_on:
        return edits, added, False
    send = _read_unsigned(rtps.child("sendSocketBufferSize"), name)
    listen_element = rtps.child("listenSocketBufferSize")
    listen = _read_unsigned(listen_element, name)
    if 2 * max(send, listen) >= GZSERVER_SEGMENT_BYTES:
        return edits, added, False
    if listen_element is None:
        return (
            [*edits, _append_child(data, rtps, _LISTEN_BUFFER_LINES)],
            [*added, SEGMENT_SETTING],
            False,
        )
    raised = f"{SEGMENT_SETTING} (the file set <listenSocketBufferSize> to {listen})"
    return (
        [*edits, _replace_element(data, listen_element, _LISTEN_BUFFER_LINES)],
        [*added, raised],
        False,
    )


def merge_dds_profile(data: bytes, name: str, localhost_only: bool) -> DdsProfileMerge:
    """Return *data* with the run's two settings, added where the file lacks them.

    The file's bytes are kept. A growing send buffer pool goes into the
    participant profile Fast DDS takes as the default, or into a new default
    participant profile when there is none. A 3 s response window goes into
    the writer profile named ``service``. Without one, a ``service`` profile
    is added, copied from the last default writer profile when the file has
    one. A smaller window, or a pool the file keeps from growing, is raised.
    With *localhost_only*, each UDPv4 or UDPv6 transport that profile names
    gets the loopback address as its only interface, and each
    ``builtinTransports`` value that adds a UDP transport is taken out, so
    the transports rmw_fastrtps sets under ``ROS_LOCALHOST_ONLY=1`` apply.

    Args:
        data: The profile file's bytes.
        name: What to call the file in an error.
        localhost_only: Whether the process's environment sets
            ``ROS_LOCALHOST_ONLY`` to ``1``.

    Returns:
        The merged bytes and one phrase per setting that was added or changed.

    Raises:
        DdsProfileError: Fast DDS could not read the file, it holds no
            profiles element, a participant profile holds a setting twice,
            or a value in it cannot be read.
    """
    profiles = _profiles_element(_Reader(data, name).document())
    if profiles is not None and profiles.empty:
        # Both settings would replace the same empty-element tag, so it is opened first.
        end_tag = b"</" + profiles.name.encode("ascii") + b">"
        data = data[: profiles.start] + _opened_tag(data, profiles) + end_tag + data[profiles.end :]
        profiles = _profiles_element(_Reader(data, name).document())
    if profiles is None:
        raise DdsProfileError(
            f"{DDS_PROFILE_ENV} points to {name}, which contains no <profiles> element, so no ROS 2 "
            "process of the run would load a profile from it. Unset the variable, or point it "
            "at a Fast DDS profile file."
        )
    _check_participants(profiles, name, localhost_only)
    pool_edits, pool_added = _pool_edits(data, profiles, name)
    window_edits, window_added = _window_edits(data, profiles, name)
    loopback_edits, loopback_added = _loopback_edits(data, profiles) if localhost_only else ([], [])
    merged = data
    edits = pool_edits + window_edits + loopback_edits
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        merged = merged[: edit.start] + edit.text + merged[edit.end :]
    added = [phrase for phrase in (pool_added, window_added) if phrase]
    return DdsProfileMerge(data=merged, added=[*added, *loopback_added])


def merge_gzserver_dds_profile(data: bytes, name: str, localhost_only: bool) -> DdsProfileMerge:
    """Return *data* with the run's two settings and gzserver's 5 MiB shared memory segment.

    The two settings, and with *localhost_only* the loopback address for each
    UDP transport, go in as :func:`merge_dds_profile` adds them. When the
    default participant profile keeps Fast DDS's built-in transports, its
    ``listenSocketBufferSize`` is raised to half the segment. With
    *localhost_only*, it gets the two transports rmw_fastrtps would add, the
    shared memory one with the larger segment, whatever its built-in
    setting. Each shared memory transport of its own that the participant
    names gets the segment too.

    Args:
        data: The profile file's bytes.
        name: What to call the file in an error.
        localhost_only: Whether gzserver's environment sets
            ``ROS_LOCALHOST_ONLY`` to ``1``.

    Returns:
        The merged bytes, one phrase per setting that was added or raised,
        and whether they hold the localhost transports.

    Raises:
        DdsProfileError: Fast DDS could not read the file, it holds no
            profiles element, or a value in it cannot be read.
    """
    merge = merge_dds_profile(data, name, localhost_only)
    profiles = _profiles_element(_Reader(merge.data, name).document())
    assert profiles is not None
    edits, added, localhost = _segment_edits(merge.data, profiles, name, localhost_only)
    merged = merge.data
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        merged = merged[: edit.start] + edit.text + merged[edit.end :]
    return DdsProfileMerge(
        data=merged, added=[*merge.added, *added], localhost_transports=localhost
    )


def _fast_dds_text(element: _Element, environ: Mapping[str, str]) -> str:
    """Return the text Fast DDS 2.14 reads from *element*, tinyxml2's ``GetText`` with each ``${NAME}`` resolved."""
    if element.text is None:
        return ""
    # Fast DDS puts nothing in place of ${_} or of a variable the environment lacks.
    return _ENV_REFERENCE.sub(
        lambda match: "" if match.group(1) == "_" else environ.get(match.group(1), ""),
        element.text,
    )


def _refuse_fast_dds_value(element: _Element, name: str, read: str, what: str) -> NoReturn:
    held = repr(element.text) if element.text is not None else "no text"
    if element.text is not None and read != element.text:
        held += f", parsed as {read!r}"
    raise DdsProfileError(
        f"{DDS_PROFILE_ENV} points to {name}, whose <{element.name}> contains {held}, which Fast DDS "
        f"cannot parse as {what}. Fix the file, or unset the variable."
    )


def _read_fast_dds_unsigned(element: _Element, name: str, environ: Mapping[str, str]) -> int:
    """Return the number Fast DDS 2.14's ``getXMLUint`` reads from *element*."""
    text = _fast_dds_text(element, environ)
    number = _to_int(text) if text else None
    if number is None:
        _refuse_fast_dds_value(element, name, text, "a number")
    return number % 2**32


def _buffer_edit(
    data: bytes,
    parent: _Element,
    tag: str,
    receive_buffer_bytes: int,
    name: str,
    environ: Mapping[str, str],
) -> tuple[_Edit | None, str]:
    """Return the edit that sets *parent*'s last *tag* to *receive_buffer_bytes*, or None when it holds as much, and what the file set."""
    lines = [f"<{tag}>{receive_buffer_bytes}</{tag}>"]
    # Fast DDS reads every one of them, so the last one holds.
    sizes = [c for c in parent.children if c.name == tag]
    if not sizes:
        return _append_child(data, parent, lines), ""
    size = _read_fast_dds_unsigned(sizes[-1], name, environ)
    if size >= receive_buffer_bytes:
        return None, ""
    return _replace_element(data, sizes[-1], lines), f" (the file set <{tag}> to {size})"


def _builtin_buffer_edits(
    data: bytes, rtps: _Element, name: str, receive_buffer_bytes: int, environ: Mapping[str, str]
) -> tuple[list[_Edit], str | None]:
    """Return the edits that give a built-in UDPv4 or UDPv6 mode's transport *receive_buffer_bytes*, and what they add."""
    mode = rtps.child("builtinTransports")
    if mode is None or "sockets_size" in mode.attrs:
        return [], None
    kind = _fast_dds_text(mode, environ)
    if kind not in _UDP_TRANSPORT_TYPES:
        return [], None
    # Fast DDS builds the mode's transport as it reads <builtinTransports>, from the
    # listenSocketBufferSize read before it.
    listen = rtps.child("listenSocketBufferSize")
    size = _read_fast_dds_unsigned(listen, name, environ) if listen is not None else 0
    written = max(size, receive_buffer_bytes)
    lines = [f"<listenSocketBufferSize>{written}</listenSocketBufferSize>"]
    phrase = f"a receive buffer of {written} bytes for its built-in {kind} transport"
    if listen is None:
        return [_insert_before(data, mode, lines)], phrase
    if listen.start > mode.start:
        return (
            [_insert_before(data, mode, lines), _remove_element(data, listen)],
            f"{phrase} (the file set <listenSocketBufferSize> to {size} after "
            "<builtinTransports>, too late for that transport)",
        )
    if size >= receive_buffer_bytes:
        return [], None
    return (
        [_replace_element(data, listen, lines)],
        f"{phrase} (the file set <listenSocketBufferSize> to {size})",
    )


def _receive_buffer_edits(
    data: bytes,
    profiles: _Element,
    name: str,
    receive_buffer_bytes: int,
    environ: Mapping[str, str],
) -> tuple[list[_Edit], list[str]]:
    """Return the edits that give each UDP transport of the default participant *receive_buffer_bytes*, and what they add."""
    participant = _default_participant(profiles)
    rtps = participant.child("rtps") if participant is not None else None
    if participant is None or rtps is None:
        return [], []
    edits, added = [], []
    for transport_id, descriptor in _named_descriptors(profiles, participant, rtps):
        kind = descriptor.child("type")
        if kind is None or _fast_dds_text(kind, environ) not in _UDP_TRANSPORT_TYPES:
            continue
        edit, held = _buffer_edit(
            data, descriptor, "receiveBufferSize", receive_buffer_bytes, name, environ
        )
        if edit is not None:
            edits.append(edit)
            added.append(
                f"a receive buffer of {receive_buffer_bytes} bytes for its transport "
                f"{transport_id}{held}"
            )
    builtin_edits, builtin_added = _builtin_buffer_edits(
        data, rtps, name, receive_buffer_bytes, environ
    )
    if builtin_added is not None:
        edits += builtin_edits
        added.append(builtin_added)
    return edits, added


def merge_receive_buffer_dds_profile(
    data: bytes,
    name: str,
    localhost_only: bool,
    receive_buffer_bytes: int,
    environ: Mapping[str, str],
) -> DdsProfileMerge:
    """Return *data* with the run's two settings and a receive buffer for each UDP transport it gives the default participant.

    Args:
        data: The profile file's bytes.
        name: What to call the file in an error.
        localhost_only: Whether the process's environment sets
            ``ROS_LOCALHOST_ONLY`` to ``1``.
        receive_buffer_bytes: The receive buffer each UDPv4 or UDPv6
            transport the default participant profile names, or its
            built-in UDPv4 or UDPv6 transport, asks for, unless it asks for
            as much or more.
        environ: The environment Fast DDS resolves ``${NAME}`` in a value from.

    Returns:
        The merged bytes and one phrase per setting that was added or raised.

    Raises:
        DdsProfileError: Fast DDS could not read the file, it holds no
            profiles element, or a value in it cannot be read.
    """
    merge = merge_dds_profile(data, name, localhost_only)
    profiles = _profiles_element(_Reader(merge.data, name).document())
    assert profiles is not None
    edits, added = _receive_buffer_edits(merge.data, profiles, name, receive_buffer_bytes, environ)
    merged = merge.data
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        merged = merged[: edit.start] + edit.text + merged[edit.end :]
    return DdsProfileMerge(data=merged, added=[*merge.added, *added])


_copy_folder_path: Path | None = None


def _copy_folder() -> Path:
    """Return this process's folder for the copy, made once and removed at exit."""
    global _copy_folder_path
    if _copy_folder_path is None:
        _copy_folder_path = Path(tempfile.mkdtemp(prefix="simsentry_dds_"))
        atexit.register(shutil.rmtree, _copy_folder_path, ignore_errors=True)
    return _copy_folder_path


def _read_profile(named: str) -> bytes:
    """Return the bytes of the profile file *named*."""
    try:
        return Path(named).read_bytes()
    except OSError as exc:
        raise DdsProfileError(
            f"{DDS_PROFILE_ENV} points to {named}, which cannot be read ({exc.strerror}). Every "
            "ROS 2 process of the run would run without it. Unset the variable, or point it "
            "at a Fast DDS profile file."
        ) from exc


def replaced_rmw_text(replaced: str) -> str:
    """Return the line that names the RMW the run replaced.

    Args:
        replaced: The ``RMW_IMPLEMENTATION`` the shell set.

    Returns:
        The text for the console and the seed's log.
    """
    return (
        f"{RMW_ENV} was {replaced}. The run starts every ROS 2 process on {FAST_DDS_RMW}, "
        "because its DDS settings exist only in Fast DDS."
    )


def _pin_fast_dds(env: MutableMapping[str, str]) -> str | None:
    """Set *env*'s RMW to Fast DDS and return the other RMW the shell set, if any."""
    asserted = env.get(RMW_ASSERT_ENV)
    if asserted and asserted != FAST_DDS_RMW:
        raise DdsProfileError(
            f"{RMW_ASSERT_ENV} is {asserted}. The run starts every ROS 2 process on "
            f"{FAST_DDS_RMW}, so rcl would stop each one. Unset {RMW_ASSERT_ENV}, or set it to "
            f"{FAST_DDS_RMW}."
        )
    named = env.get(RMW_ENV)
    if named and named != FAST_DDS_RMW:
        env[SHELL_RMW_ENV] = named
    env[RMW_ENV] = FAST_DDS_RMW
    return env.get(SHELL_RMW_ENV) or None


def apply_dds_profile_env(
    env: MutableMapping[str, str] | None = None,
    copy_dir: Path | None = None,
    receive_buffer_bytes: int | None = None,
) -> DdsProfileResolution:
    """Point *env* at Fast DDS and at a profile that holds the run's two settings.

    ``RMW_IMPLEMENTATION`` is set to Fast DDS, and a value the shell set is
    kept in ``SIMSENTRY_SHELL_RMW_IMPLEMENTATION`` for the logs. With the
    profile variable unset, *env* gets the shipped profile. With a file the
    user set, that file stays in force: when it already holds the settings
    :func:`merge_dds_profile` adds under *env*'s ``ROS_LOCALHOST_ONLY``,
    nothing changes, and otherwise a copy with the settings added is written
    and *env* names the copy. Calling it again in the same or a child process
    changes nothing. Mutates *env* in place, so a later ``os.environ.copy()``
    passes the RMW and the profile to every ROS 2 subprocess.

    Args:
        env: Environment mapping to mutate. Defaults to ``os.environ``.
        copy_dir: Folder for the copy. Defaults to a folder of this process,
            removed when it exits.
        receive_buffer_bytes: The receive buffer each UDP transport of a
            file the user set asks for in the copy, as
            :func:`merge_receive_buffer_dds_profile` adds it, or ``None``
            for none.

    Returns:
        The file *env* names and where it came from.

    Raises:
        DdsProfileError: ``RCL_ASSERT_RMW_ID_MATCHES`` names another RMW, or
            the file the user set does not exist, cannot be read as a Fast DDS
            profile, holds no profiles element, or holds a value Fast DDS
            cannot read.
    """
    if env is None:
        env = os.environ
    replaced_rmw = _pin_fast_dds(env)
    shipped = str(profile_path())
    named = env.get(DDS_PROFILE_ENV)
    if not named or named == shipped:
        env[DDS_PROFILE_ENV] = shipped
        return DdsProfileResolution(
            path=shipped, source="shipped", added=[], replaced_rmw=replaced_rmw
        )
    localhost_only = env.get(LOCALHOST_ONLY_ENV) == "1"
    data = _read_profile(named)
    if receive_buffer_bytes is None:
        merge = merge_dds_profile(data, named, localhost_only)
    else:
        merge = merge_receive_buffer_dds_profile(
            data, named, localhost_only, receive_buffer_bytes, env
        )
    if not merge.added:
        logger.debug(
            "%s points to %s, which already contains the run's settings.", DDS_PROFILE_ENV, named
        )
        return DdsProfileResolution(path=named, source="user", added=[], replaced_rmw=replaced_rmw)
    folder = Path(copy_dir) if copy_dir is not None else _copy_folder()
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / _COPY_NAME
    copy.write_bytes(merge.data)
    env[DDS_PROFILE_ENV] = str(copy)
    logger.info(
        "%s points to %s. The run launches a copy, %s, that adds %s. Everything else in the file "
        "is kept.",
        DDS_PROFILE_ENV,
        named,
        copy,
        " and ".join(merge.added),
    )
    return DdsProfileResolution(
        path=str(copy), source="copy", added=merge.added, replaced_rmw=replaced_rmw
    )


def check_fast_dds_loads(env: Mapping[str, str] | None = None) -> None:
    """Start one ``ros2`` process on *env* and refuse the run when rcl cannot load Fast DDS.

    A host without Fast DDS, or a ROS 2 built from source with another single
    RMW, ends the process with rcl's reason. Any other failure is left to the
    run's later checks.

    Args:
        env: The run's environment, with ``RMW_IMPLEMENTATION`` set to Fast
            DDS. Defaults to ``os.environ``.

    Raises:
        DdsProfileError: rcl could not load Fast DDS.
    """
    env = dict(os.environ if env is None else env)
    try:
        proc = subprocess.run(
            run_command(RMW_LOAD_CHECK, env),
            env=env,
            capture_output=True,
            text=True,
            timeout=RMW_LOAD_CHECK_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.debug("Could not check that rcl loads %s: %s", FAST_DDS_RMW, exc)
        return
    if proc.returncode == 0:
        return
    found = _RCL_RMW_FAILURE.search(f"{proc.stderr}\n{proc.stdout}")
    if found is None:
        logger.debug("%s exited with code %d.", " ".join(RMW_LOAD_CHECK), proc.returncode)
        return
    distro = env.get("ROS_DISTRO") or "<distro>"
    raise DdsProfileError(
        f"The run starts every ROS 2 process on {FAST_DDS_RMW}, and this ROS 2 install cannot "
        f'load it. rcl: "{found.group(1)}" Install ros-{distro}-rmw-fastrtps-cpp. A ROS 2 '
        f"built from source with one RMW ignores {RMW_ENV}, so build it with {FAST_DDS_RMW}."
    )


def apply_gzserver_dds_profile_env(
    env: MutableMapping[str, str], copy_dir: Path | None = None
) -> DdsProfileResolution:
    """Point gzserver's *env* at a copy of the run's profile that holds its 5 MiB segment.

    The copy is the file *env* names, or the shipped profile, with
    :func:`merge_gzserver_dds_profile`'s settings added. When the copy holds
    the localhost transports, ``ROS_LOCALHOST_ONLY`` is removed from *env*,
    so rmw_fastrtps does not put its own transports in their place.

    Args:
        env: gzserver's environment, changed in place.
        copy_dir: Folder for the copy. Defaults to a folder of this process,
            removed when it exits.

    Returns:
        The file *env* names and where it came from.

    Raises:
        DdsProfileError: The file *env* names cannot be read, cannot be read
            as a Fast DDS profile, or holds no profiles element.
    """
    named = env.get(DDS_PROFILE_ENV) or str(profile_path())
    localhost_only = env.get(LOCALHOST_ONLY_ENV) == "1"
    merge = merge_gzserver_dds_profile(_read_profile(named), named, localhost_only)
    if merge.localhost_transports:
        del env[LOCALHOST_ONLY_ENV]
    if not merge.added:
        logger.debug("gzserver launches %s, which already contains the run's settings.", named)
        return DdsProfileResolution(path=named, source="user", added=[])
    folder = Path(copy_dir) if copy_dir is not None else _copy_folder()
    folder.mkdir(parents=True, exist_ok=True)
    copy = folder / _GZSERVER_COPY_NAME
    copy.write_bytes(merge.data)
    env[DDS_PROFILE_ENV] = str(copy)
    added = " and ".join(merge.added)
    if merge.localhost_transports:
        logger.info(
            "gzserver launches %s, a copy of %s that adds %s, and starts without %s.",
            copy,
            named,
            added,
            LOCALHOST_ONLY_ENV,
        )
    else:
        logger.debug("gzserver launches %s, a copy of %s that adds %s.", copy, named, added)
    return DdsProfileResolution(path=str(copy), source="copy", added=merge.added)


def find_shm_fallback(work_dir: Path, log_names: Iterable[str]) -> str | None:
    """Name the run's processes whose shared memory segment did not fit in ``/dev/shm``.

    Args:
        work_dir: The run's folder.
        log_names: The logs the run's processes write there.

    Returns:
        The run's error, or ``None`` when no log holds Fast DDS's segment failure.
    """
    found = []
    for name in log_names:
        try:
            with open(work_dir / name, "rb") as log:
                head = log.read(_SHM_FAILURE_READ_BYTES)
        except OSError:
            continue
        if SHM_SEGMENT_FAILURE.encode() in head:
            found.append(name)
    if not found:
        return None
    return (
        f"{', '.join(found)} {'contains' if len(found) == 1 else 'contain'} Fast DDS's "
        f'"{SHM_SEGMENT_FAILURE}": /dev/shm had no room for a process\'s shared memory, so it '
        f"ran over UDP. Raise the container's /dev/shm (docker run --shm-size=512m, shm_size in "
        f"Docker Compose or in a GitLab runner's config.toml), or run fewer workers."
    )
