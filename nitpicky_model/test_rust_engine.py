"""The native Rust engine's CLI builds and runs from Python (desktop/, the parity hook for the --rust tests).

uv run --no-sync python -m nitpicky_model.test_rust_engine
"""
import json
import tempfile
from pathlib import Path

from nitpicky_model import rust_engine


def test_version():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "version.json"
        rust_engine.run("version", str(out))
        assert json.loads(out.read_text(encoding="utf-8")) == {"engine": "nitpicky-engine", "version": "0.1.0"}


if __name__ == "__main__":
    test_version()
    print("ALL CHECKS PASSED")
