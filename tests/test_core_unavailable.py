from __future__ import annotations

from neuroseq.core.compile import BlockRequest
from neuroseq.core.network import NetworkState
from neuroseq.core.runs import RunStatus
from neuroseq.core.substrates import ArchivePayload
from neuroseq.core.unavailable import UnavailableNetwork


def _payload() -> ArchivePayload:
    return ArchivePayload(
        {"kind": "bss2", "adapter_version": "3", "schema": 1, "x": [1, 2]},
        {"state.bin": b"\x00\x01\xff"},
    )


def test_keeps_payload_and_refuses_to_run() -> None:
    payload = _payload()
    net = UnavailableNetwork(
        payload, network_id="n1", name="Chip", reason="BSS-2 software missing"
    )
    assert net.payload is payload
    assert net.payload.blobs == {"state.bin": b"\x00\x01\xff"}
    assert net.substrate == "bss2" and net.adapter_version == "3"
    assert net.state() == NetworkState.UNAVAILABLE
    assert not net.capabilities().controllable
    block = net.compile(BlockRequest((), (0.0, 1.0)))
    assert (
        not block.report.ok and block.report.errors[0].code == "substrate_unavailable"
    )
    assert net.prepare().status == RunStatus.FAILED
    assert net.submit(block).error == "BSS-2 software missing"
    assert net.describe()["reason"] == "BSS-2 software missing"
