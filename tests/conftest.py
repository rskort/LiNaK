from __future__ import annotations

from pathlib import Path

import pytest
import sys

ROOT = Path(__file__).resolve().parents[1]
# Direct pytest invocations must also keep the development helper's bytecode
# out of the repository root. The launcher sets this before Python starts.
sys.pycache_prefix = str(ROOT / ".tmp" / "pycache")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dev import configure_environment  # noqa: E402 - repository path must be available first

configure_environment()

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def prepared_studio(monkeypatch):
    """Exercise existing CLI callback tests at their prepared-session boundary.

    Full asynchronous startup and Qt event ordering have dedicated integration
    tests. These tests replace the GUI presenter and inspect its callbacks.
    """
    import linak.cli as cli
    from copy import deepcopy

    def launch(args):
        return args.handler(deepcopy(args))

    monkeypatch.setattr(cli, "_launch_studio", launch)


@pytest.fixture(autouse=True)
def isolated_studio_preferences(monkeypatch, tmp_path):
    """Keep preferences and default analysis/export outputs in test scratch space."""
    from uuid import uuid4

    identity = uuid4().hex
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "studio" / "preferences.ini"
    monkeypatch.setenv("LINAK_STUDIO_SETTINGS_PATH", str(path))
    monkeypatch.setenv("LINAK_STUDIO_INSTANCE_NAME", "linak-test-" + identity)
    monkeypatch.setenv("LINAK_STUDIO_LOG_DIRECTORY", str(path.parent / "logs"))
