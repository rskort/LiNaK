"""Development subprocesses must share the disposable workspace directory."""

from pathlib import Path
import subprocess
import sys

from dev import ROOT, TEMP


def test_launcher_confines_subprocess_scratch_and_caches():
    code = """
import os, sys, tempfile
from pathlib import Path
root = Path(sys.argv[1]).resolve()
paths = [tempfile.gettempdir(), sys.pycache_prefix]
paths += [os.environ[key] for key in (
    'PIP_CACHE_DIR', 'UV_CACHE_DIR', 'RUFF_CACHE_DIR', 'MYPY_CACHE_DIR',
    'MPLCONFIGDIR', 'PYINSTALLER_CONFIG_DIR', 'COVERAGE_FILE')]
for path in paths:
    assert root in Path(path).resolve().parents, path
with tempfile.TemporaryDirectory() as directory:
    assert root in Path(directory).resolve().parents
"""
    subprocess.run(
        [sys.executable, str(ROOT / "dev.py"), "--script", "-c", code, str(TEMP)],
        cwd=ROOT,
        check=True,
    )


def test_pytest_files_are_in_disposable_directory(tmp_path, pytestconfig):
    assert TEMP in tmp_path.resolve().parents
    assert Path.cwd() == tmp_path
    assert pytestconfig.cache is not None
    assert TEMP in Path(pytestconfig.cache._cachedir).resolve().parents
