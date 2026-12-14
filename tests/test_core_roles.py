"""The four plugin roles of biological networks (core.roles)."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from neuroseq.core import roles
from neuroseq.core.devices import REGISTRY as DEVICES
from neuroseq.core.devices import BaseDeviceAdapter
from neuroseq.core.devices import DeviceRole
from neuroseq.core.devices import devices
from neuroseq.core.devices import devices_with_role
from neuroseq.core.processing import tools


def test_the_bundled_plugins_fill_their_roles() -> None:
    plugins: list[Any] = [*devices(), *tools()]
    assert {str(r) for p in plugins for r in p.roles} == set(roles.ROLES)
    for plugin in plugins:
        for role in plugin.roles:
            assert roles.conformance(plugin, role) == [], (plugin.kind, role)


def test_every_role_lists_its_members() -> None:
    for role in roles.ROLES:
        assert set(roles.REQUIRED[role]).isdisjoint(roles.OPTIONAL[role])


class _HalfStimulator(BaseDeviceAdapter):
    kind = "half"
    display_name = "Half a stimulator"
    roles = frozenset({DeviceRole.STIMULATOR})

    def check_block(self, state, request, stim):  # no write_block
        return None, None


@pytest.fixture
def half_stimulator():
    DEVICES._discover()
    DEVICES.register(_HalfStimulator())
    yield
    DEVICES._registry.pop("half", None)
    DEVICES._warned.discard(("half", "stimulator"))


def test_a_plugin_lacking_a_required_member_is_not_offered(
    half_stimulator, caplog: pytest.LogCaptureFixture
) -> None:
    assert roles.conformance(_HalfStimulator(), roles.STIMULATOR) == ["write_block"]
    with caplog.at_level(logging.WARNING):
        offered = [p.kind for p in devices_with_role(DeviceRole.STIMULATOR)]
        devices_with_role(DeviceRole.STIMULATOR)
    assert "half" not in offered and "syscon2" in offered
    warnings = [r for r in caplog.records if "cannot be a stimulator" in r.message]
    assert len(warnings) == 1 and "write_block" in warnings[0].message
