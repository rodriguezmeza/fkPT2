"""Run the native commands shipped with the Python distribution."""

import os
from pathlib import Path
import sys


def _run(name):
    runtime = Path(__file__).resolve().parent / "_runtime"
    executable = runtime / "bin" / name
    if not executable.is_file():
        raise SystemExit("Build the native commands with 'python -m pip install .' or 'make fkpt2py'.")
    env = os.environ.copy()
    env.setdefault("FKPT2_DATA_DIR", str(runtime / "tests" / "fkpt" / "Input"))
    env.setdefault("FKPT2_TUTOR_ROOT", str(runtime))
    env.setdefault("FKPT2_TUTOR_PYTHON", sys.executable)
    state = Path(env.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    env.setdefault("FKPT2_TUTOR_STATE_DIR", str(state / "fkpt2" / "tutor"))
    os.execve(executable, [sys.argv[0], *sys.argv[1:]], env)


def main():
    """Entry point for the fkpt2 command."""
    _run("fkpt2")


def emulate():
    """Entry point for the fkpt2-emulate command."""
    _run("fkpt2-emulate")
