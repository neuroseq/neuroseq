"""The helper side of the helper-process protocol (copy it next to your helper).

A substrate whose engine runs in another interpreter (a container, a
remote machine, a different Python) gives NeuroSeq a helper program. The
helper reads one JSON request per line on stdin and answers on stdout;
``HelperProcessBackend`` (helper_process.py) is the NeuroSeq side.

This module needs only the standard library (numpy for arrays): it must
run where NeuroSeq is not installed, so it never imports neuroseq. Copy it
next to your helper, or import it from there, and write the handlers::

    from helper_loop import main

    def run(arguments, progress):
        progress("Running…")
        return {"spikes": encode_array(..., "<f4")}

    if __name__ == "__main__":
        main({"run": run})

Protocol (one JSON object per line):

- the helper first sends ``{"id": null, "event": "ready", "versions": {...}}``;
- requests are ``{"id": n, "command": name, "arguments": {...}}``;
- while handling one it may send ``{"id": n, "event": "progress",
  "message": text}``;
- it answers ``{"id": n, "result": {...}}`` or ``{"id": n, "error": text}``;
- ``shutdown`` answers ``{"bye": true}`` and ends the loop; ``ping``
  answers ``{"pong": true, "protocol": PROTOCOL_VERSION}``.

Anything else the helper prints must go to stderr: ``main`` points
``sys.stdout`` there, so stray prints cannot break the protocol.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import sys
import traceback
from collections.abc import Callable
from collections.abc import Iterable
from collections.abc import Mapping
from typing import IO
from typing import Any

PROTOCOL_VERSION = 1
#: Array dtypes the protocol carries (little-endian).
ARRAY_DTYPES = frozenset({"<f4", "<f8", "<u4", "<u2", "|u1", "<i4", "<i8"})

#: handler(arguments, progress) -> result (a JSON object).
Handler = Callable[[dict[str, Any], Callable[[str], None]], Mapping[str, Any]]


def encode_array(array: Any, dtype: str) -> dict[str, Any]:
    """``array`` as base64 little-endian ``dtype`` bytes with its shape."""
    import numpy as np

    if dtype not in ARRAY_DTYPES:
        raise ValueError(f"Unsupported array dtype {dtype!r}")
    data = np.ascontiguousarray(np.asarray(array).astype(np.dtype(dtype)))
    return {
        "dtype": dtype,
        "shape": list(data.shape),
        "data": base64.b64encode(data.tobytes()).decode("ascii"),
    }


def decode_array(payload: Mapping[str, Any]) -> Any:
    """Inverse of :func:`encode_array`, checking dtype and size."""
    import numpy as np

    dtype = str(payload["dtype"])
    if dtype not in ARRAY_DTYPES:
        raise ValueError(f"Unsupported array dtype {dtype!r}")
    shape = tuple(int(n) for n in payload["shape"])
    if any(n < 0 for n in shape):
        raise ValueError("Negative array dimension")
    raw = base64.b64decode(payload["data"], validate=True)
    item = np.dtype(dtype)
    if len(raw) != int(np.prod(shape, dtype=np.int64)) * item.itemsize:
        raise ValueError("Array payload size does not match its shape")
    return np.frombuffer(raw, dtype=item).reshape(shape).copy()


def serve(
    handlers: Mapping[str, Handler],
    lines: Iterable[str],
    out: IO[str],
    *,
    versions: Mapping[str, Any] | None = None,
) -> None:
    """Answer the requests in ``lines`` with ``handlers`` until ``shutdown``
    or the end of input."""

    def emit(message: dict[str, Any]) -> None:
        out.write(json.dumps(message) + "\n")
        out.flush()

    emit(
        {
            "id": None,
            "event": "ready",
            "versions": {
                "protocol": PROTOCOL_VERSION,
                "python": platform.python_version(),
                **dict(versions or {}),
            },
        }
    )
    for line in lines:
        if not line.strip():
            continue
        request: dict[str, Any] = {}
        try:
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError("A request must be a JSON object")
            request = parsed
            request_id = request.get("id")
            command = str(request["command"])

            def progress(message: str, request_id: Any = request_id) -> None:
                emit({"id": request_id, "event": "progress", "message": str(message)})

            if command == "shutdown":
                result: Mapping[str, Any] = {"bye": True}
            elif command == "ping" and "ping" not in handlers:
                result = {"pong": True, "protocol": PROTOCOL_VERSION}
            elif command in handlers:
                result = handlers[command](request.get("arguments") or {}, progress)
            else:
                raise ValueError(f"Unknown command {command!r}")
            emit({"id": request_id, "result": dict(result)})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"id": request.get("id"), "error": f"{type(exc).__name__}: {exc}"})
        if request.get("command") == "shutdown":
            break


def main(
    handlers: Mapping[str, Handler], *, versions: Mapping[str, Any] | None = None
) -> None:  # pragma: no cover - needs real file descriptors
    """Serve on stdin/stdout; everything else printed goes to stderr."""
    protocol = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    serve(handlers, sys.stdin, protocol, versions=versions)
