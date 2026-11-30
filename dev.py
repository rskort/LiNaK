"""Run development tools with disposable files confined to .tmp.

Examples: python dev.py pytest -q; python dev.py ruff check .
Run a script with: python dev.py --script packaging/windows/build.py
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TEMP = ROOT / ".tmp"


def build_distributions(args: list[str]) -> int:
    """Keep setuptools' source-archive staging tree inside .tmp as well."""
    source = ROOT
    arguments = list(args)
    consumes_value = {"-o", "--outdir", "-C", "--config-setting", "--installer"}
    skip = False
    for index, argument in enumerate(arguments):
        if skip:
            skip = False
        elif argument in consumes_value:
            skip = True
        elif not argument.startswith("-"):
            source = Path(argument).resolve()
            del arguments[index]
            break
    if not any(arg in {"-o", "--outdir"} or arg.startswith("--outdir=") for arg in arguments):
        arguments.extend(["--outdir", str(source / "dist")])

    def ignore(directory, names):
        excluded = {"__pycache__"}
        if Path(directory) == source:
            excluded.update({".git", ".tmp", "dist", "build", "data"})
            excluded.update(name for name in names if name.startswith((".venv", ".pytest")))
        return [name for name in names if name in excluded or name.endswith(".egg-info")]

    with tempfile.TemporaryDirectory(prefix="distribution-", dir=TEMP / "runtime") as directory:
        snapshot = Path(directory) / "source"
        shutil.copytree(source, snapshot, ignore=ignore)
        return subprocess.call([sys.executable, "-m", "build", str(snapshot), *arguments], cwd=ROOT)


def configure_environment() -> None:
    """Configure this process and its children; never store user data here."""
    locations = {
        "TMP": "runtime",
        "TEMP": "runtime",
        "TMPDIR": "runtime",
        "PYTHONPYCACHEPREFIX": "pycache",
        "MPLCONFIGDIR": "matplotlib",
        "PIP_CACHE_DIR": "pip",
        "UV_CACHE_DIR": "uv",
        "RUFF_CACHE_DIR": "ruff",
        "MYPY_CACHE_DIR": "mypy",
        "PYINSTALLER_CONFIG_DIR": "pyinstaller",
        "COVERAGE_FILE": "coverage/.coverage",
    }
    for variable, relative in locations.items():
        path = TEMP / relative
        (path.parent if variable == "COVERAGE_FILE" else path).mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(path)
    sys.pycache_prefix = str(TEMP / "pycache")
    tempfile.tempdir = str(TEMP / "runtime")


def main() -> int:
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 0
    configure_environment()
    if args[0] == "build":
        return build_distributions(args[1:])
    if args[0] == "--script":
        args = args[1:]
    else:
        args = ["-m", *args]
    return subprocess.call([sys.executable, *args], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
