"""Build the Windows x64 portable application and its versioned ZIP archive.

Run: python packaging/windows/build.py
Install the build tools first: pip install -e ".[desktop-build]"
"""

from __future__ import annotations

import argparse
from importlib import metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from dev import configure_environment  # noqa: E402 - allow running this script directly

configure_environment()
BUILD = ROOT / ".tmp" / "build" / "desktop"


def write_branding() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PIL import Image
    from linak import __version__
    from linak.gui.assets import application_icon

    app = QApplication.instance() or QApplication([])
    png = BUILD / "linak.png"
    if not application_icon().pixmap(256, 256).save(str(png)):
        raise RuntimeError("Could not render the LiNaK icon.")
    with Image.open(png) as source:
        source.save(BUILD / "linak.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)])
    version = tuple(int(p) for p in __version__.split(".")[:3]) + (0,)
    (BUILD / "version.txt").write_text(
        "VSVersionInfo(\n"
        f"  ffi=FixedFileInfo(filevers={version!r}, prodvers={version!r}, mask=0x3f, flags=0, OS=0x40004, fileType=1, subtype=0, date=(0, 0)),\n"
        "  kids=[StringFileInfo([StringTable('040904B0', [\n"
        "    StringStruct('CompanyName', 'LiNaK'),\n"
        "    StringStruct('FileDescription', 'LiNaK Studio'),\n"
        f"    StringStruct('FileVersion', {__version__!r}),\n"
        "    StringStruct('InternalName', 'LiNaK'),\n"
        "    StringStruct('OriginalFilename', 'LiNaK.exe'),\n"
        "    StringStruct('ProductName', 'LiNaK Studio'),\n"
        f"    StringStruct('ProductVersion', {__version__!r}),\n"
        "    StringStruct('LegalCopyright', 'R.S. Kort; Apache-2.0')\n"
        "  ])]), VarFileInfo([VarStruct('Translation', [1033, 1200])])]\n)\n",
        encoding="utf-8",
    )
    app.processEvents()


def collect_licenses() -> None:
    destination = BUILD / "licenses"
    destination.mkdir(parents=True, exist_ok=True)
    for distribution in metadata.distributions():
        name = distribution.metadata.get("Name", "unknown")
        # Include installed dependency notices, even when a hook pulls in a
        # transitive dependency not directly listed by LiNaK.
        for relative in distribution.files or ():
            if not any(
                token in relative.name.lower()
                for token in ("license", "licence", "copying", "notice")
            ):
                continue
            source = Path(distribution.locate_file(relative))
            if source.is_file():
                folder = destination / f"{name}-{distribution.version}"
                folder.mkdir(exist_ok=True)
                # Preserve subdirectories to avoid colliding third-party notices.
                parts = [part for part in relative.parts if part not in {"..", "."}]
                target = folder.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    if sys.platform != "win32" or sys.maxsize <= 2**32:
        parser.error("Build the portable application with 64-bit Python on Windows.")
    from linak import __version__

    if metadata.version("LiNaK") != __version__:
        parser.error('Install this checkout first: python -m pip install -e ".[desktop-build]"')
    BUILD.mkdir(parents=True, exist_ok=True)
    write_branding()
    collect_licenses()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--distpath",
            str(args.output.resolve()),
            "--workpath",
            str(BUILD / "pyinstaller"),
            str(Path(__file__).with_name("LiNaK.spec")),
        ],
        cwd=ROOT,
        check=True,
    )
    folder = args.output.resolve() / "LiNaK"
    shutil.copyfile(ROOT / "LICENSE", folder / "LICENSE")
    shutil.copyfile(Path(__file__).with_name("README-PORTABLE.txt"), folder / "README.txt")
    from linak import __version__

    archive = shutil.make_archive(
        str(args.output.resolve() / f"LiNaK-Studio-{__version__}-windows-x64"),
        "zip",
        root_dir=args.output.resolve(),
        base_dir="LiNaK",
    )
    print(f"Portable application: {folder / 'LiNaK.exe'}")
    print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
