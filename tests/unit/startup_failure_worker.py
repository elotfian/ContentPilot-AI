"""A worker module that cannot be imported by a spawned child process.

The parent sets the variable below to its own PID. The child inherits it, sees a
different PID and exits while it is still unpickling its start arguments.
"""
import os

PARENT_VARIABLE = "STARTUP_FAILURE_PARENT_PID"

if os.environ.get(PARENT_VARIABLE, str(os.getpid())) != str(os.getpid()):
    os._exit(9)


def worker(*args):
    raise AssertionError("The child must exit before it reaches this function.")
