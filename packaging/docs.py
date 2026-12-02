"""Build and validate the manual without generating files in its source tree.

Usage: python dev.py --script packaging/docs.py [build|check|linkcheck]
Install the docs extra in a Python 3.12 environment first.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from html.parser import HTMLParser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dev import configure_environment  # noqa: E402


def command_tree(parser, path=()):
    """Yield canonical parsers once, retaining aliases separately."""
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            seen = set()
            for name, child in action.choices.items():
                if id(child) not in seen:
                    seen.add(id(child))
                    yield from command_tree(child, (*path, name))


def leaf_commands(parsers):
    return {
        " ".join(path)
        for path, parser in parsers
        if path and not any(isinstance(a, argparse._SubParsersAction) for a in parser._actions)
    }


def validate_coverage(parsers, manifest):
    actual = leaf_commands(parsers)
    recorded = set(manifest["commands"])
    if actual != recorded:
        raise ValueError(
            f"Documentation command coverage differs: missing={sorted(actual - recorded)}, "
            f"obsolete={sorted(recorded - actual)}"
        )
    required_analyses = {path.split()[1] for path in actual if path.startswith("compute ")}
    if set(manifest["analyses"]) != required_analyses:
        raise ValueError("Every supported analysis needs a methods page and worked example.")
    for group in ("commands", "analyses", "processes"):
        for name, pages in manifest[group].items():
            if not pages:
                raise ValueError(f"Empty documentation coverage for {group}: {name}")
            for page in pages:
                if not (ROOT / "docs" / page).is_file():
                    raise ValueError(f"Missing documentation for {name}: {page}")
    parser = parsers[0][1]
    for example in manifest["command_examples"]:
        parser.parse_args(example)
    for module, objects in manifest["api"].items():
        imported = importlib.import_module(module)
        for name in objects:
            getattr(imported, name)


def generate_reference(source, parsers, manifest):
    directory = source / "reference" / "commands"
    directory.mkdir(parents=True, exist_ok=True)
    entries = []
    for path, parser in parsers:
        slug = "-".join(path) if path else "linak"
        entries.append(f"commands/{slug}")
        title = "linak" + (" " + " ".join(path) if path else "")
        lines = [f"# `{title}`", "", "Generated from the command parser of this checkout.", ""]
        if path:
            pages = manifest["commands"].get(" ".join(path), [])
            lines += (
                ["Workflow: " + ", ".join(f"[guide](../../{p})" for p in pages), ""]
                if pages
                else []
            )
        lines += ["```text", parser.format_help().strip(), "```", "", "## Argument details", ""]
        for action in parser._actions:
            if isinstance(action, argparse._SubParsersAction) or action.help == argparse.SUPPRESS:
                continue
            names = ", ".join(action.option_strings) or action.dest
            lines += [f"### `{names}`", "", str(action.help or "See command usage."), ""]
            details = [f"Destination: `{action.dest}`."]
            if action.required:
                details.append("Required.")
            if action.nargs is not None:
                details.append(f"Argument count: `{action.nargs}`.")
            if action.choices is not None:
                details.append("Choices: " + ", ".join(f"`{v}`" for v in action.choices) + ".")
            if action.default != argparse.SUPPRESS and action.dest not in {"help", "version"}:
                details.append(f"Parser default: `{action.default!r}`.")
            lines += [" ".join(details), ""]
        (directory / f"{slug}.md").write_text("\n".join(lines), encoding="utf-8")
    cli = source / "reference" / "cli.md"
    cli.write_text(
        cli.read_text(encoding="utf-8")
        + "\n```{toctree}\n:maxdepth: 1\n\n"
        + "\n".join(entries)
        + "\n```\n",
        encoding="utf-8",
    )
    # Autodoc emits reStructuredText; keep its generated page in that parser
    # rather than parsing emitted Python-domain directives as Markdown prose.
    lines = [
        "Python API details",
        "==================",
        "",
        "Generated signatures and docstrings. See the :doc:`Python guide </reference/python>`.",
        "",
        "Input frame type",
        "----------------",
        "",
        ".. py:class:: ase.Atoms",
        "",
        "   ASE's atomic frame container, accepted by the trajectory analysis functions.",
        "   See the `ASE Atoms manual <https://docs.ase-lib.org/ase/atoms.html>`_.",
        "",
    ]
    for module, objects in manifest["api"].items():
        imported = importlib.import_module(module)
        lines += [module, "-" * len(module), ""]
        for name in objects:
            directive = "autoclass" if isinstance(getattr(imported, name), type) else "autofunction"
            lines += [f".. {directive}:: {module}.{name}", ""]
    (source / "reference" / "api").mkdir(exist_ok=True)
    (source / "reference" / "api" / "details.rst").write_text("\n".join(lines), encoding="utf-8")


def revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else "main"


def repository_links(source, commit):
    """Resolve links outside docs to the actual repository, not the staging tree."""
    pattern = re.compile(r"(?P<prefix>\]\()(?P<target>(?:\.\./)+[^)\s]+)(?P<end>\))")
    for page in source.rglob("*.md"):
        original = ROOT / "docs" / page.relative_to(source)

        def substitute(match, original=original):
            url = urlsplit(match["target"])
            target = (original.parent / unquote(url.path)).resolve()
            if target.is_relative_to(ROOT / "docs"):
                return match[0]
            if not target.is_relative_to(ROOT) or not target.exists():
                raise ValueError(f"Broken repository link in {original}: {match['target']}")
            fragment = "#" + url.fragment if url.fragment else ""
            return f"](https://github.com/rskort/LiNaK/blob/{commit}/{target.relative_to(ROOT).as_posix()}{fragment})"

        page.write_text(pattern.sub(substitute, page.read_text(encoding="utf-8")), encoding="utf-8")


class Links(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ids = set()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if "id" in values:
            self.ids.add(values["id"])
        for name in ("href", "src"):
            if values.get(name):
                self.targets.append(values[name])


def validate_html(directory, manifest=None):
    """Check real rendered destinations and anchors, including generated pages."""
    parsed = {}
    for page in directory.rglob("*.html"):
        if page.relative_to(directory).parts[0] == "_static":
            continue
        document = Links()
        document.feed(page.read_text(encoding="utf-8"))
        parsed[page.resolve()] = document
    for page, document in parsed.items():
        for target in document.targets:
            url = urlsplit(target)
            if url.scheme or url.netloc or target.startswith("#") and not url.fragment:
                continue
            destination = (page.parent / unquote(url.path)).resolve() if url.path else page
            if not destination.is_relative_to(directory.resolve()):
                raise ValueError(f"HTML link escapes the site: {page}: {target}")
            if destination.is_dir():
                destination /= "index.html"
            if not destination.exists():
                raise ValueError(f"Missing HTML destination: {page}: {target}")
            if (
                url.fragment
                and destination in parsed
                and unquote(url.fragment) not in parsed[destination].ids
            ):
                raise ValueError(f"Missing HTML anchor: {page}: {target}")
    if not (directory / "searchindex.js").is_file() or not (directory / ".nojekyll").is_file():
        raise ValueError("Search index or GitHub Pages marker is missing.")
    if manifest is not None:
        api = parsed[(directory / "reference" / "api" / "details.html").resolve()]
        for module, objects in manifest["api"].items():
            for name in objects:
                if f"{module}.{name}" not in api.ids:
                    raise ValueError(f"Python reference was not rendered: {module}.{name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("build", "check", "linkcheck"), default="build", nargs="?"
    )
    args = parser.parse_args()
    configure_environment()
    work = ROOT / ".tmp" / "docs"
    work.mkdir(parents=True, exist_ok=True)
    # Do not touch the user's Studio preferences, running instance, or logs.
    os.environ.update(
        MPLBACKEND="Agg",
        QT_QPA_PLATFORM="offscreen",
        LINAK_STUDIO_SETTINGS_PATH=str(work / "studio-settings.json"),
        LINAK_STUDIO_INSTANCE_NAME="linak-documentation-build",
        LINAK_STUDIO_LOG_DIRECTORY=str(work / "logs"),
        LINAK_DOCS_ROOT=str(ROOT),
        LINAK_DOCS_REVISION=revision(),
    )
    sys.path.insert(0, str(ROOT / "src"))
    from linak.cli import build_parser

    manifest = json.loads((ROOT / "docs" / "coverage.json").read_text(encoding="utf-8"))
    parsers = list(command_tree(build_parser()))
    validate_coverage(parsers, manifest)
    source = work / "source"
    # Only replace known disposable build directories within this checkout.
    for name in ("source", "doctrees", "html", "linkcheck", "examples"):
        target = work / name
        if not target.resolve().is_relative_to(ROOT.resolve()) or target.is_symlink():
            raise ValueError(f"Unsafe documentation build path: {target}")
        if target.exists():
            shutil.rmtree(target)
    shutil.copytree(ROOT / "docs", source, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("logo_simple.svg", "linak_gui_banner.svg"):
        shutil.copyfile(ROOT / "assets" / name, source / "_static" / name)
    generate_reference(source, parsers, manifest)
    repository_links(source, os.environ["LINAK_DOCS_REVISION"])
    example = runpy.run_path(str(ROOT / "docs" / "examples" / "worked_examples.py"))
    example["run"](
        work / "examples", source / "_static" / "examples", verify=args.command == "check"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "sphinx",
            "-b",
            "html",
            "-n",
            "-W",
            "--keep-going",
            "-d",
            str(work / "doctrees"),
            str(source),
            str(work / "html"),
        ],
        cwd=ROOT,
        check=False,
    )
    if result.returncode:
        return result.returncode
    validate_html(work / "html", manifest)
    if args.command == "linkcheck":
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "sphinx",
                "-b",
                "linkcheck",
                "-W",
                "--keep-going",
                "-d",
                str(work / "doctrees"),
                str(source),
                str(work / "linkcheck"),
            ],
            cwd=ROOT,
        )
    print(
        f"Validated {len(manifest['commands'])} commands, {len(manifest['analyses'])} analyses, "
        f"and {len(manifest['processes'])} shared processes. Website: {work / 'html' / 'index.html'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
