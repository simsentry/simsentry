# SPDX-License-Identifier: MIT
"""Tests for the launch file that starts Nav2 with LaunchContext's cache of its locals locked."""

from __future__ import annotations

import ast
import importlib.util
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import simsentry
from simsentry.adapters.nav2 import NAV2_LAUNCH_FILE, NAV2_LAUNCH_LOCK_NOT_SET_MARKER

_CACHE_METHODS = ("_get_combined_locals", "_clear_combined_locals_cache")

_ALLOWED_IMPORTS = {"__future__", "threading", "pathlib", "launch", "ament_index_python"}
_PACKAGE_ROOT = Path(simsentry.__file__).parent


def _imported_modules(path: Path) -> set[str]:
    modules: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _load_launch_file() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("nav2_bringup_launch_file", NAV2_LAUNCH_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestWhatTheFileImports:
    """The file runs only inside the ros2 launch process and imports only launch and ament."""

    def test_it_imports_launch_and_ament_and_no_rclpy(self) -> None:
        top_level = {module.split(".")[0] for module in _imported_modules(NAV2_LAUNCH_FILE)}
        assert top_level <= _ALLOWED_IMPORTS, top_level - _ALLOWED_IMPORTS

    def test_no_simsentry_module_imports_it(self) -> None:
        importers = [
            str(path.relative_to(_PACKAGE_ROOT))
            for path in sorted(_PACKAGE_ROOT.rglob("*.py"))
            if any("nav2_launch" in module for module in _imported_modules(path))
        ]
        assert importers == []

    def test_its_folder_is_no_package(self) -> None:
        assert not (NAV2_LAUNCH_FILE.parent / "__init__.py").exists()


class _CacheContext:
    """A context with the two cache methods as launch 1.0.14 and 3.4.12 write them."""

    def __init__(self) -> None:
        self.globals: dict = {}
        self.cache: dict | None = None
        self.launch_configurations: dict[str, str] = {}

    def _clear_combined_locals_cache(self) -> None:
        self.cache = None

    def _get_combined_locals(self) -> dict | None:
        if self.cache is None:
            self.cache = dict(self.globals)
        return self.cache


class _Recorded:
    def __init__(self, *args: object, **kwargs: object) -> None:
        self.args = args
        self.kwargs = kwargs


@pytest.fixture
def launch_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> types.SimpleNamespace:
    """Load the launch file against stand-ins for launch and ament.

    Returns:
        The loaded module as ``module``, its LaunchContext class as
        ``context_class``, the launch logger as ``logger`` and nav2_bringup's
        stand-in share folder as ``share``.
    """

    class Context(_CacheContext):
        pass

    logger = MagicMock()
    launch = types.ModuleType("launch")
    launch.LaunchContext = Context
    launch.LaunchDescription = _Recorded
    launch.logging = types.ModuleType("launch.logging")
    launch.logging.get_logger = MagicMock(return_value=logger)
    launch.actions = types.ModuleType("launch.actions")
    launch.actions.IncludeLaunchDescription = _Recorded
    launch.actions.OpaqueFunction = _Recorded
    launch.launch_description_sources = types.ModuleType("launch.launch_description_sources")
    launch.launch_description_sources.PythonLaunchDescriptionSource = _Recorded
    ament = types.ModuleType("ament_index_python")
    ament.packages = types.ModuleType("ament_index_python.packages")
    ament.packages.get_package_share_directory = MagicMock(return_value=str(tmp_path))
    for module in (
        launch,
        launch.logging,
        launch.actions,
        launch.launch_description_sources,
        ament,
        ament.packages,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return types.SimpleNamespace(
        module=_load_launch_file(), context_class=Context, logger=logger, share=tmp_path
    )


def _finishes(target: object) -> bool:
    """Return whether *target* returns within 5 s on a thread of its own."""
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(5)
    return not thread.is_alive()


class TestLockLocalsCache:
    """With one lock, a call that clears the cache waits for a read another thread has begun."""

    @staticmethod
    def _read_with_a_clear_inside(context_class: type) -> None:
        """Make each read clear the cache on another thread between its check and its return."""

        def get_combined_locals(self: _CacheContext) -> dict | None:
            if self.cache is None:
                self.cache = dict(self.globals)
            clearer = threading.Thread(target=self._clear_combined_locals_cache, daemon=True)
            clearer.start()
            clearer.join(0.2)
            return self.cache

        context_class._get_combined_locals = get_combined_locals

    def test_without_the_lock_a_clear_inside_a_read_returns_none(
        self, launch_file: types.SimpleNamespace
    ) -> None:
        self._read_with_a_clear_inside(launch_file.context_class)

        assert launch_file.context_class()._get_combined_locals() is None

    def test_with_the_lock_the_clear_waits_for_the_read(
        self, launch_file: types.SimpleNamespace
    ) -> None:
        self._read_with_a_clear_inside(launch_file.context_class)

        assert launch_file.module.lock_locals_cache() == []

        context = launch_file.context_class()
        assert context._get_combined_locals() == {}
        assert _finishes(context._clear_combined_locals_cache)

    def test_a_read_that_clears_on_its_own_thread_does_not_wait_for_itself(
        self, launch_file: types.SimpleNamespace
    ) -> None:
        def get_combined_locals(self: _CacheContext) -> dict:
            self._clear_combined_locals_cache()
            return {}

        launch_file.context_class._get_combined_locals = get_combined_locals
        assert launch_file.module.lock_locals_cache() == []

        assert _finishes(launch_file.context_class()._get_combined_locals)

    @pytest.mark.parametrize(
        "missing",
        [["_get_combined_locals"], ["_clear_combined_locals_cache"], list(_CACHE_METHODS)],
    )
    def test_a_launch_without_a_method_is_left_as_it_is(
        self, launch_file: types.SimpleNamespace, missing: list[str]
    ) -> None:
        kept = {
            name: getattr(_CacheContext, name) for name in _CACHE_METHODS if name not in missing
        }
        launch_file.module.LaunchContext = type("Context", (), kept)

        assert launch_file.module.lock_locals_cache() == missing
        assert vars(launch_file.module.LaunchContext).items() >= kept.items()


class TestGenerateLaunchDescription:
    """The description includes nav2_bringup's bringup_launch.py with the arguments it was given."""

    def test_it_sets_the_lock_and_logs_nothing(self, launch_file: types.SimpleNamespace) -> None:
        stock_get = launch_file.context_class._get_combined_locals

        launch_file.module.generate_launch_description()

        assert launch_file.context_class._get_combined_locals is not stock_get
        launch_file.logger.warning.assert_not_called()

    @pytest.mark.parametrize(
        ("kept", "names"),
        [
            (("_clear_combined_locals_cache",), "_get_combined_locals"),
            ((), "_get_combined_locals and no _clear_combined_locals_cache"),
        ],
    )
    def test_it_names_the_missing_method_when_it_set_no_lock(
        self, launch_file: types.SimpleNamespace, kept: tuple[str, ...], names: str
    ) -> None:
        launch_file.module.LaunchContext = type(
            "Context", (), {name: getattr(_CacheContext, name) for name in kept}
        )

        launch_file.module.generate_launch_description()

        (text,) = launch_file.logger.warning.call_args.args
        assert text == (
            "SimSentry's Nav2 launch file set no lock around LaunchContext's cache of its locals, "
            "because "
            f"LaunchContext has no {names} method"
        )
        assert NAV2_LAUNCH_LOCK_NOT_SET_MARKER in text

    def test_the_include_passes_every_given_argument(
        self, launch_file: types.SimpleNamespace
    ) -> None:
        description = launch_file.module.generate_launch_description()
        ((opaque,),) = description.args
        context = launch_file.context_class()
        context.launch_configurations = {"map": "/maps/a.yaml", "slam": "False"}

        (include,) = opaque.kwargs["function"](context)

        (source,) = include.args
        assert source.args == (str(launch_file.share / "launch" / "bringup_launch.py"),)
        assert dict(include.kwargs["launch_arguments"]) == context.launch_configurations


def test_the_installed_launch_takes_the_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a host with ROS 2, the installed LaunchContext has both methods and behaves as before."""
    launch = pytest.importorskip("launch")
    pytest.importorskip("ament_index_python")
    context_class = launch.LaunchContext
    stock_get = context_class._get_combined_locals
    stock_clear = context_class._clear_combined_locals_cache
    monkeypatch.setattr(context_class, "_get_combined_locals", stock_get)
    monkeypatch.setattr(context_class, "_clear_combined_locals_cache", stock_clear)

    assert _load_launch_file().lock_locals_cache() == []

    assert context_class._get_combined_locals is not stock_get
    assert context_class._clear_combined_locals_cache is not stock_clear
    context = context_class()
    context.extend_globals({"kept": 1})
    context._push_locals()
    context.extend_locals({"event": "output"})
    assert context.locals.event == "output"
    context._pop_locals()
    assert context.locals.kept == 1
    with pytest.raises(AttributeError):
        _ = context.locals.event
