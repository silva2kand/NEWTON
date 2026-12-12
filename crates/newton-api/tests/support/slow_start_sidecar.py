"""Slow-start sidecar fixture for the engine-off test.

It writes its PID and then waits. A correct engine off cancels the READY wait
and kills the process. This fixture never binds a port.
"""

import os
import time

TARGET = os.path.join(os.path.dirname(__file__), "../../../../target/test-tmp")
os.makedirs(TARGET, exist_ok=True)
with open(
    os.path.join(TARGET, "perception-slow-start.pid"), "w", encoding="utf-8"
) as handle:
    handle.write(str(os.getpid()))

time.sleep(60)
print("READY pid=0 child_pid=0 port=0 model=xtiny", flush=True)
