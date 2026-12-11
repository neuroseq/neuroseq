"""Template role: the helper program (runs without NeuroSeq).

Started by backend.py when the config says ``backend: helper``:
``python template_helper.py <folder of helper_loop.py>``. It imports only
helper_loop (the protocol loop) and the engine, from their folders, so it
also runs in a container or on another machine where NeuroSeq is not
installed. A real helper would talk to a device or a simulator here.
"""

import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])  # helper_loop.py
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # engine.py

import engine  # noqa: E402
from helper_loop import decode_array  # noqa: E402
from helper_loop import encode_array  # noqa: E402
from helper_loop import main  # noqa: E402


def run(arguments, progress):
    progress("Simulating…")
    result = engine.simulate(
        decode_array(arguments["v"]),
        decode_array(arguments["refractory_steps"]),
        decode_array(arguments["drive_mv"]),
        arguments["params"],
    )
    return {
        "v": encode_array(result["v"], "<f8"),
        "refractory_steps": encode_array(result["refractory_steps"], "<i8"),
        "spike_neurons": encode_array(result["spike_neurons"], "<i8"),
        "spike_steps": encode_array(result["spike_steps"], "<i8"),
        "trace": encode_array(result["trace"], "<f4"),
    }


if __name__ == "__main__":
    main({"run": run}, versions={"engine": "template-lif"})
