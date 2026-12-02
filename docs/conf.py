"""Sphinx configuration; packaging/docs.py supplies the source checkout metadata."""

import os
from pathlib import Path
import re

project = "LiNaK"
author = "R.S. Kort"
copyright = "R.S. Kort"
root_doc = "index"
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.githubpages",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 4
exclude_patterns = ["examples/*.py", "requirements.txt"]
autodoc_typehints = "none"
autodoc_member_order = "bysource"
autodoc_inherit_docstrings = False
nitpicky = True
numfig = True
math_numfig = True
html_theme = "pydata_sphinx_theme"
html_title = "LiNaK documentation"
html_baseurl = "https://rskort.github.io/LiNaK/"
html_static_path = ["_static"]
html_css_files = ["linak.css"]
html_logo = "_static/logo_simple.svg"
html_favicon = "_static/logo_simple.svg"
html_show_sourcelink = False
html_theme_options = {
    "github_url": "https://github.com/rskort/LiNaK",
    "navigation_depth": 3,
    "show_toc_level": 2,
    "logo": {"text": "LiNaK"},
    "footer_start": ["copyright", "revision"],
    "footer_end": ["sphinx-version", "theme-version"],
}
templates_path = ["_theme"]
mathjax_path = "https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-mml-chtml.js"
mathjax3_config = {"tex": {"tags": "ams"}}

checkout = Path(os.environ["LINAK_DOCS_ROOT"])
match = re.search(r'^version\s*=\s*"([^"]+)"', (checkout / "pyproject.toml").read_text(), re.M)
release = match.group(1) if match else "unknown"
version = release
html_context = {
    "documented_version": release,
    "source_revision": os.environ.get("LINAK_DOCS_REVISION", "working-tree"),
}
