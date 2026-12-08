# SPDX-License-Identifier: MIT
"""Tests for the shared costmap-filter policy."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from simsentry.adapters.nav2 import (
    CostmapFilterActivationTimeoutError,
    CostmapFilterKind,
    CostmapFilterServerExitedError,
)
from simsentry.costmap_filters import (
    CostmapFilterActivationError,
    FilterMasks,
    ZoneFilterRecord,
    inject_filter_params,
    launch_configured_filters,
    render_filter_masks,
    serves_speed_mask,
)


def _procs(first_pid: int) -> list[MagicMock]:
    procs = [MagicMock(spec=subprocess.Popen), MagicMock(spec=subprocess.Popen)]
    for offset, proc in enumerate(procs):
        proc.pid = first_pid + offset
    return procs


class TestLaunchConfiguredFilters:
    """Keepout launches before speed, and a failure leaves nothing running."""

    def test_the_environment_reaches_every_launcher(self, tmp_path: Path) -> None:
        masks = FilterMasks(keepout=tmp_path / "k.yaml", speed=tmp_path / "s.yaml")
        env = {"ROS_DOMAIN_ID": "72"}
        seen: list[dict] = []

        def launcher(*, kind, **kwargs):
            seen.append(kwargs)
            return _procs(10)

        launch_configured_filters(masks, tmp_path, env=env, launcher=launcher)

        assert [kwargs["env"] for kwargs in seen] == [env, env]

    def test_launches_each_kind_and_returns_them_apart(self, tmp_path: Path) -> None:
        masks = FilterMasks(keepout=tmp_path / "k.yaml", speed=tmp_path / "s.yaml")
        by_kind = {CostmapFilterKind.KEEPOUT: _procs(10), CostmapFilterKind.SPEED: _procs(20)}
        seen: list[CostmapFilterKind] = []

        def launcher(*, kind, **_kwargs):
            seen.append(kind)
            return by_kind[kind]

        started = launch_configured_filters(masks, tmp_path, launcher=launcher)

        assert seen == [CostmapFilterKind.KEEPOUT, CostmapFilterKind.SPEED]
        assert started == by_kind

    def test_a_later_failure_tears_down_the_earlier_filter(self, tmp_path: Path) -> None:
        masks = FilterMasks(keepout=tmp_path / "k.yaml", speed=tmp_path / "s.yaml")
        keepout_procs = _procs(10)

        def launcher(*, kind, **_kwargs):
            if kind is CostmapFilterKind.SPEED:
                raise CostmapFilterActivationTimeoutError("did not reach 'active'")
            return keepout_procs

        with patch("simsentry.costmap_filters.kill_costmap_filter_servers") as kill:
            with pytest.raises(CostmapFilterActivationError) as caught:
                launch_configured_filters(masks, tmp_path, launcher=launcher)

        # The keepout servers that did come up must not be orphaned.
        kill.assert_called_once_with(keepout_procs)
        message = str(caught.value)
        assert "speed_filter_activation_failed" in message
        assert "seed's speed zones never reached Nav2" in message

    def test_a_server_that_died_is_not_blamed_on_host_load(self, tmp_path: Path) -> None:
        def launcher(**_kwargs):
            raise CostmapFilterServerExitedError(
                "speed filter info server (ros2 run nav2_map_server costmap_filter_info_server) "
                "died of signal SIGSEGV (exit code 245) before it was activated. Its log is "
                "speed_info_server.log in the replay bundle.\n"
                "Log tail:\n[ros2run]: Segmentation fault"
            )

        with pytest.raises(CostmapFilterActivationError) as caught:
            launch_configured_filters(
                FilterMasks(speed=tmp_path / "s.yaml"), tmp_path, launcher=launcher
            )

        assert str(caught.value) == (
            "speed_filter_activation_failed: speed filter info server (ros2 run nav2_map_server "
            "costmap_filter_info_server) died of signal SIGSEGV (exit code 245) before it was "
            "activated. Its log is speed_info_server.log in the replay bundle. The seed's speed "
            "zones never reached Nav2, so the run was not started.\n"
            "Log tail:\n[ros2run]: Segmentation fault"
        )

    def test_a_timeout_keeps_its_load_and_call_lines_after_the_zones_sentence(
        self, tmp_path: Path
    ) -> None:
        def launcher(**_kwargs):
            raise CostmapFilterActivationTimeoutError(
                "Keepout filter servers did not reach 'active' within 60 s. "
                "Still waiting on: keepout mask server (no call answered).\n"
                "Load average 31.2 on 16 CPUs when the wait ended. The servers' logs are "
                "keepout_mask_server.log and keepout_info_server.log in the replay bundle.\n"
                "Lifecycle calls, timed from the servers' launch:\n"
                "  keepout mask server configure, 6 times from +0.3 s to +50.9 s: no answer in "
                "10.0 s, stopped with SIGINT (10.2 to 10.4 s each)"
            )

        with pytest.raises(CostmapFilterActivationError) as caught:
            launch_configured_filters(
                FilterMasks(keepout=tmp_path / "k.yaml"), tmp_path, launcher=launcher
            )

        assert str(caught.value) == (
            "keepout_filter_activation_failed: Keepout filter servers did not reach 'active' "
            "within 60 s. Still waiting on: keepout mask server (no call answered). The seed's "
            "forbidden zones never reached Nav2, so the run was not started.\n"
            "Load average 31.2 on 16 CPUs when the wait ended. The servers' logs are "
            "keepout_mask_server.log and keepout_info_server.log in the replay bundle.\n"
            "Lifecycle calls, timed from the servers' launch:\n"
            "  keepout mask server configure, 6 times from +0.3 s to +50.9 s: no answer in "
            "10.0 s, stopped with SIGINT (10.2 to 10.4 s each)"
        )

    def test_a_failure_text_ending_in_a_period_keeps_one(self, tmp_path: Path) -> None:
        def launcher(**_kwargs):
            raise RuntimeError(
                "Keepout filter servers did not reach 'active' within 60s. "
                "Still waiting on: keepout mask server."
            )

        with pytest.raises(CostmapFilterActivationError) as caught:
            launch_configured_filters(
                FilterMasks(keepout=tmp_path / "k.yaml"), tmp_path, launcher=launcher
            )

        assert "Still waiting on: keepout mask server. The seed's forbidden zones" in str(
            caught.value
        )

    def test_a_run_without_filters_launches_nothing(self, tmp_path: Path) -> None:
        def launcher(**_kwargs):
            raise AssertionError("no filter should be launched")

        assert launch_configured_filters(FilterMasks(), tmp_path, launcher=launcher) == {}


class TestInjectFilterParams:
    """A failed injection errors under the same name a failed launch does."""

    @staticmethod
    def _unreadable_params(tmp_path: Path) -> Path:
        base = tmp_path / "broken.yaml"
        base.write_text("global_costmap: [unclosed\n", encoding="utf-8")
        return base

    def test_a_broken_keepout_injection_errors_by_name(self, tmp_path: Path) -> None:
        masks = FilterMasks(keepout=tmp_path / "k.yaml")

        with pytest.raises(CostmapFilterActivationError) as caught:
            inject_filter_params(masks, self._unreadable_params(tmp_path), tmp_path)

        message = str(caught.value)
        assert "keepout_filter_activation_failed" in message
        assert "seed's forbidden zones never reached Nav2" in message
        assert "the run was not started" in message

    def test_a_broken_speed_injection_errors_by_name(self, tmp_path: Path) -> None:
        masks = FilterMasks(speed=tmp_path / "s.yaml")

        with pytest.raises(CostmapFilterActivationError) as caught:
            inject_filter_params(masks, self._unreadable_params(tmp_path), tmp_path)

        assert "speed_filter_activation_failed" in str(caught.value)

    def test_both_injections_land_in_one_file(self, tmp_path: Path) -> None:
        import yaml

        base = tmp_path / "base.yaml"
        base.write_text("controller_server:\n  ros__parameters: {}\n", encoding="utf-8")
        masks = FilterMasks(keepout=tmp_path / "k.yaml", speed=tmp_path / "s.yaml")

        plan = inject_filter_params(masks, base, tmp_path)

        assert plan.masks == masks
        assert plan.params_path == tmp_path / "nav2_params_speed.yaml"
        data = yaml.safe_load(plan.params_path.read_text(encoding="utf-8"))
        global_rp = data["global_costmap"]["global_costmap"]["ros__parameters"]
        assert global_rp["keepout_filter"]["filter_info_topic"] == "/costmap_filter_info"
        assert global_rp["speed_filter"]["speed_limit_topic"] == "/speed_limit"
        assert global_rp["filters"] == [
            "keepout_filter",
            "keepout_inflation",
            "speed_update_window",
            "speed_filter",
        ]
        assert data["controller_server"]["ros__parameters"]["speed_limit_topic"] == "/speed_limit"


class TestRenderFilterMasks:
    """A rendered keepout mask marks the seed's zone cores and nothing around them."""

    def _zone_seed(self):
        from simsentry.scenarios.loader import BUILTIN_SEEDS_DIR, load_seed

        return load_seed(BUILTIN_SEEDS_DIR / "wh_nav_bas_016.yaml")

    def _marked_cells(self, mask_yaml: Path) -> int:
        import numpy as np
        import yaml

        meta = yaml.safe_load(mask_yaml.read_text(encoding="utf-8"))
        raw = (mask_yaml.parent / meta["image"]).read_bytes()
        _, dims, _, pixels = raw.split(b"\n", 3)
        width, height = (int(v) for v in dims.split())
        grid = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
        return int(np.count_nonzero(grid == 0))

    def test_the_keepout_mask_marks_the_zone_cores_alone(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._zone_seed()
        masks = render_filter_masks(seed, params_from_seed(seed), tmp_path)

        assert masks.keepout is not None
        meta = yaml.safe_load(masks.keepout.read_text(encoding="utf-8"))
        resolution = meta["resolution"]
        zone_cells = 0
        for zone in seed.layout.forbidden_zones:
            cols = round((zone.x_max - zone.x_min) / resolution)
            rows = round((zone.y_max - zone.y_min) / resolution)
            zone_cells += cols * rows
        assert zone_cells <= self._marked_cells(masks.keepout)
        assert self._marked_cells(masks.keepout) <= sum(
            (round((zone.x_max - zone.x_min) / resolution) + 2)
            * (round((zone.y_max - zone.y_min) / resolution) + 2)
            for zone in seed.layout.forbidden_zones
        )

    def _speed_zone_seed(self):
        from simsentry.scenarios.loader import BUILTIN_SEEDS_DIR, load_seed

        return load_seed(BUILTIN_SEEDS_DIR / "wh_nav_bas_009.yaml")

    def _speed_levels(self, mask_yaml: Path) -> set[int]:
        import numpy as np
        import yaml

        meta = yaml.safe_load(mask_yaml.read_text(encoding="utf-8"))
        raw = (mask_yaml.parent / meta["image"]).read_bytes()
        _, dims, _, pixels = raw.split(b"\n", 3)
        width, height = (int(v) for v in dims.split())
        grid = np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
        return set(np.unique(grid).tolist())

    def test_a_zone_whose_command_reaches_the_top_speed_is_not_drawn(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._speed_zone_seed()
        assert [zone.max_speed_mps for zone in seed.layout.speed_zones] == [0.3]
        masks = render_filter_masks(
            seed, params_from_seed(seed), tmp_path / "slow", robot_top_speed_mps=0.26
        )
        assert masks.speed is not None
        assert self._speed_levels(masks.speed) == {0}

    def test_a_mask_with_no_zone_drawn_is_still_served(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._speed_zone_seed()
        masks = render_filter_masks(
            seed, params_from_seed(seed), tmp_path / "maps", robot_top_speed_mps=0.26
        )
        base = tmp_path / "base.yaml"
        base.write_text("controller_server:\n  ros__parameters: {}\n", encoding="utf-8")
        plan = inject_filter_params(masks, base, tmp_path, seed_id=seed.id)
        assert plan.masks.speed == masks.speed
        assert plan.params_path is not None
        speed_records = [z for z in plan.zones if z.kind is CostmapFilterKind.SPEED]
        assert speed_records == [ZoneFilterRecord(kind=CostmapFilterKind.SPEED, published=True)]
        assert serves_speed_mask(plan.zones)

    def test_a_zone_a_faster_robot_can_exceed_is_drawn(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._speed_zone_seed()
        fast = render_filter_masks(
            seed, params_from_seed(seed), tmp_path / "fast", robot_top_speed_mps=0.5
        )
        unknown = render_filter_masks(seed, params_from_seed(seed), tmp_path / "unknown")
        assert self._speed_levels(fast.speed) == {0, 14}
        assert self._speed_levels(unknown.speed) == {0, 14}

    def test_the_opt_out_renders_no_keepout_mask(self, tmp_path: Path) -> None:
        from simsentry.config import NavigationConfig, ProjectConfig
        from simsentry.worlds.generator import params_from_seed

        seed = self._zone_seed()
        masks = render_filter_masks(
            seed,
            params_from_seed(seed),
            tmp_path,
            project_config=ProjectConfig(navigation=NavigationConfig(keepout_filter=False)),
        )

        assert masks.keepout is None


class TestZoneRecords:
    """Every zone kind a seed carries is recorded with whether it reached the nav stack."""

    @staticmethod
    def _base_params(
        tmp_path: Path, body: str = "controller_server:\n  ros__parameters: {}\n"
    ) -> Path:
        base = tmp_path / "base.yaml"
        base.write_text(body, encoding="utf-8")
        return base

    def test_a_served_filter_is_recorded_as_published(self, tmp_path: Path) -> None:
        masks = FilterMasks(keepout=tmp_path / "k.yaml", speed=tmp_path / "s.yaml")

        plan = inject_filter_params(masks, self._base_params(tmp_path), tmp_path)

        assert [(z.kind, z.published, z.reason) for z in plan.zones] == [
            (CostmapFilterKind.KEEPOUT, True, None),
            (CostmapFilterKind.SPEED, True, None),
        ]
        assert plan.masks.pairs() == [
            (CostmapFilterKind.KEEPOUT, masks.keepout),
            (CostmapFilterKind.SPEED, masks.speed),
        ]
        assert plan.params_path is not None

    def test_an_opt_out_is_recorded_with_its_config_key(self, tmp_path: Path) -> None:
        masks = FilterMasks(opted_out=[CostmapFilterKind.SPEED])

        plan = inject_filter_params(masks, self._base_params(tmp_path), tmp_path)

        assert plan.masks.pairs() == []
        assert [(z.kind, z.published, z.reason) for z in plan.zones] == [
            (CostmapFilterKind.SPEED, False, "navigation.speed_filter is false")
        ]

    def test_the_records_say_whether_the_speed_mask_was_served(self, tmp_path: Path) -> None:
        (tmp_path / "user").mkdir()
        user_speed = self._base_params(
            tmp_path / "user",
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [my_speed]\n"
            "      my_speed:\n        plugin: nav2_costmap_2d::SpeedFilter\n",
        )
        served = inject_filter_params(
            FilterMasks(speed=tmp_path / "s.yaml"), self._base_params(tmp_path), tmp_path
        )
        opted_out = inject_filter_params(
            FilterMasks(opted_out=[CostmapFilterKind.SPEED]), self._base_params(tmp_path), tmp_path
        )
        users = inject_filter_params(FilterMasks(speed=tmp_path / "s.yaml"), user_speed, tmp_path)
        keepout_only = inject_filter_params(
            FilterMasks(keepout=tmp_path / "k.yaml"), self._base_params(tmp_path), tmp_path
        )

        assert serves_speed_mask(served.zones)
        assert not serves_speed_mask(opted_out.zones)
        assert not serves_speed_mask(users.zones)
        assert not serves_speed_mask(keepout_only.zones)
        assert not serves_speed_mask([])

    def test_a_user_filter_is_recorded_under_the_entry_it_carries(self, tmp_path: Path) -> None:
        base = self._base_params(
            tmp_path,
            "global_costmap:\n  global_costmap:\n    ros__parameters:\n"
            "      filters: [my_keepout]\n"
            "      my_keepout:\n        plugin: nav2_costmap_2d::KeepoutFilter\n",
        )
        masks = FilterMasks(keepout=tmp_path / "k.yaml")

        plan = inject_filter_params(masks, base, tmp_path)

        assert plan.masks.keepout is None
        assert plan.params_path is None
        assert plan.zones == [
            ZoneFilterRecord(
                kind=CostmapFilterKind.KEEPOUT,
                published=False,
                reason=(
                    "the Nav2 params file configures its own keepout filter "
                    "as global_costmap.my_keepout"
                ),
            )
        ]

    def test_a_user_filter_in_a_leading_slash_block_is_left_to_the_user(
        self, tmp_path: Path
    ) -> None:
        base = self._base_params(
            tmp_path,
            "/global_costmap/global_costmap:\n  ros__parameters:\n"
            "    filters: [my_keepout]\n"
            "    my_keepout:\n      plugin: nav2_costmap_2d::KeepoutFilter\n",
        )

        plan = inject_filter_params(FilterMasks(keepout=tmp_path / "k.yaml"), base, tmp_path)

        assert plan.masks.keepout is None
        assert plan.params_path is None
        assert [(z.published, z.reason) for z in plan.zones] == [
            (
                False,
                "the Nav2 params file configures its own keepout filter "
                "as global_costmap.my_keepout",
            )
        ]

    def test_a_block_no_filters_list_names_is_replaced_by_the_seeds_filter(
        self, tmp_path: Path
    ) -> None:
        base = self._base_params(
            tmp_path,
            "local_costmap:\n  local_costmap:\n    ros__parameters:\n"
            "      keepout_filter:\n        plugin: nav2_costmap_2d::KeepoutFilter\n"
            "        filter_info_topic: /stale_filter_info\n",
        )
        masks = FilterMasks(keepout=tmp_path / "k.yaml")

        plan = inject_filter_params(masks, base, tmp_path)

        assert plan.masks.keepout == masks.keepout
        assert plan.zones == [ZoneFilterRecord(kind=CostmapFilterKind.KEEPOUT, published=True)]
        launched = yaml.safe_load(plan.params_path.read_text(encoding="utf-8"))
        local = launched["local_costmap"]["local_costmap"]["ros__parameters"]
        assert local["filters"] == ["keepout_filter", "keepout_inflation"]
        assert local["keepout_filter"]["filter_info_topic"] == "/costmap_filter_info"

    def test_records_keep_keepout_before_speed(self, tmp_path: Path) -> None:
        """An opted-out speed zone must not jump ahead of a served keepout zone."""
        masks = FilterMasks(keepout=tmp_path / "k.yaml", opted_out=[CostmapFilterKind.SPEED])

        plan = inject_filter_params(masks, self._base_params(tmp_path), tmp_path)

        assert [z.kind for z in plan.zones] == [
            CostmapFilterKind.KEEPOUT,
            CostmapFilterKind.SPEED,
        ]

    def test_a_seed_without_zones_records_nothing(self, tmp_path: Path) -> None:
        assert (
            inject_filter_params(FilterMasks(), self._base_params(tmp_path), tmp_path).zones == []
        )

    def test_an_unpublished_record_names_its_gate_and_reason(self) -> None:
        record = ZoneFilterRecord(
            kind=CostmapFilterKind.KEEPOUT,
            published=False,
            reason="navigation.keepout_filter is false",
        )

        assert record.gate_name == "forbidden_zone_entry"
        assert record.describe() == (
            "the seed's forbidden zones did not reach the nav stack "
            "(navigation.keepout_filter is false)"
        )

    def test_a_speed_record_names_the_speed_gate(self) -> None:
        record = ZoneFilterRecord(kind=CostmapFilterKind.SPEED, published=True)

        assert record.gate_name == "speed_zone_violation"


class TestRenderedOptOuts:
    """A mask the config keeps out of the nav stack is named on the masks it did not render."""

    def _seed(self, seed_id: str):
        from simsentry.scenarios.loader import BUILTIN_SEEDS_DIR, load_seed

        return load_seed(BUILTIN_SEEDS_DIR / f"{seed_id}.yaml")

    def _zone_seed(self):
        return self._seed("wh_nav_bas_016")

    def _config(self, **navigation):
        from simsentry.config import NavigationConfig, ProjectConfig

        return ProjectConfig(navigation=NavigationConfig(**navigation))

    def test_a_keepout_opt_out_is_named(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._zone_seed()

        masks = render_filter_masks(
            seed,
            params_from_seed(seed),
            tmp_path,
            project_config=self._config(keepout_filter=False),
        )

        assert masks.keepout is None
        assert masks.opted_out == [CostmapFilterKind.KEEPOUT]

    def test_a_speed_opt_out_is_named(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._seed("wh_nav_bas_012")

        masks = render_filter_masks(
            seed,
            params_from_seed(seed),
            tmp_path,
            project_config=self._config(speed_filter=False),
        )

        assert masks.speed is None
        assert masks.opted_out == [CostmapFilterKind.SPEED]

    def test_a_rendered_mask_is_not_an_opt_out(self, tmp_path: Path) -> None:
        from simsentry.worlds.generator import params_from_seed

        seed = self._zone_seed()

        masks = render_filter_masks(seed, params_from_seed(seed), tmp_path)

        assert masks.opted_out == []
