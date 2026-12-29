"""Runs the native Rust engine's test CLI (desktop/); the parity tests' --rust switch calls this."""
import functools
import os
import subprocess
from pathlib import Path

DESKTOP = Path(__file__).resolve().parent.parent / "desktop"
CLI = Path(os.environ.get("CARGO_TARGET_DIR", DESKTOP / "target")) / "release" / ("nitpicky-engine-cli" + (".exe" if os.name == "nt" else ""))  # where cargo builds it; CARGO_TARGET_DIR must be absolute (cargo reads a relative one from desktop/)


@functools.cache  # once per process
def build():
    env = {**os.environ, "PATH": str(Path.home() / ".cargo" / "bin") + os.pathsep + os.environ["PATH"]}
    subprocess.run(["cargo", "build", "--release", "-p", "nitpicky-engine-cli"], cwd=DESKTOP, env=env, check=True)


def run(subcommand, *args):
    """Build the CLI, then run it; raises on a non-zero exit."""
    build()
    subprocess.run([str(CLI), subcommand, *args], check=True)
