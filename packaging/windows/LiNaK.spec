# Build with packaging/windows/build.py so branding and notices are prepared.
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parents[1]
branding = root / '.tmp' / 'build' / 'desktop'
datas = [(str(root / 'assets'), 'assets'), (str(branding / 'licenses'), 'licenses')]
datas += copy_metadata('LiNaK')
a = Analysis(
    [str(root / 'src' / 'linak' / 'gui' / '__main__.py')],
    pathex=[str(root / 'src')],
    binaries=[],
    datas=datas,
    hiddenimports=['linak.gui.smoke_probe'],
    hookspath=[],
    hooksconfig={'matplotlib': {'backends': ['Agg', 'QtAgg', 'PDF', 'SVG', 'PS']}},
    runtime_hooks=[],
    excludes=['PyQt5', 'PyQt6', 'PySide2', 'tkinter', '_tkinter', 'ase.gui'],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='LiNaK',
    debug=False,
    strip=False,
    upx=False,
    console=False,
    icon=str(branding / 'linak.ico'),
    version=str(branding / 'version.txt'),
)
collect = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name='LiNaK')
