"""A helper program for the helper-process tests (stdlib only).

Imports helper_loop the way a real helper does: from its own folder, without
neuroseq. Behaviour comes from FAKE_HELPER_MODE.
"""

import os
import sys
import time

sys.path.insert(0, sys.argv[1])
from helper_loop import main  # noqa: E402

MODE = os.environ.get("FAKE_HELPER_MODE", "ok")


def setup(arguments, progress):
    if MODE == "setup_fails":
        raise RuntimeError("no device")
    print("token was " + os.environ.get("FAKE_TOKEN", ""), file=sys.stderr)
    return {"identifier": "dev-1", "echo": arguments}


def run(arguments, progress):
    progress("working " + os.environ.get("FAKE_TOKEN", ""))
    if MODE == "crash":
        sys.stderr.write("FATAL: lost the device\n")
        sys.stderr.flush()
        os._exit(3)
    if MODE == "slow":
        time.sleep(30)
    if arguments.get("fail"):
        raise ValueError("bad block")
    return {"doubled": [2 * x for x in arguments.get("values", [])]}


main({"setup": setup, "run": run})
