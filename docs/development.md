# Development and documentation publishing

## Application checks

Run development tools through the repository wrapper:

```bash
python dev.py pip install -e ".[dev]" build twine
python dev.py ruff check .
python dev.py ruff format --check .
python dev.py mypy src tests packaging/docs.py docs/conf.py docs/examples/worked_examples.py
python dev.py pytest -q
python dev.py build
python dev.py twine check dist/*
```

CI checks stable Python 3.9–3.14 on Linux, Windows, and macOS, including installed
wheel assets and source-distribution metadata. Completed release files belong
in `dist/`; caches, staging, logs, and test fixtures belong in `.tmp/`. The wrapper
also routes Python bytecode, Matplotlib, pip, mypy, and Ruff caches there.
Stop active commands before deleting `.tmp/` entirely.

## Build the manual

The documentation toolchain is pinned in the `docs` optional dependency group.
Use **Python 3.12** for it; this does not change application Python requirements.

```bash
python dev.py pip install -e ".[docs]"
python dev.py --script packaging/docs.py build
python dev.py --script packaging/docs.py check
python dev.py http.server 8000 --bind 127.0.0.1 --directory .tmp/docs/html
```

Open `http://127.0.0.1:8000/` for the preview. Use an HTTP server rather than a
`file:` URL when checking search. MathJax loads its pinned browser runtime from
jsDelivr, so equation rendering requires that resource to be reachable.

For a disposable isolated documentation environment on Windows:

```powershell
python dev.py --script -m venv --system-site-packages .tmp/docs-venv
.tmp/docs-venv/Scripts/python.exe dev.py pip install -e ".[docs]"
.tmp/docs-venv/Scripts/python.exe dev.py --script packaging/docs.py check
```

Use an ordinary isolated environment without `--system-site-packages` for a
clean dependency-resolution check. The shared-environment form reuses an
already-installed scientific stack during local documentation work.

Both builds validate coverage, stage sources, generate command/API references,
run worked calculations, produce figures, and build strict HTML. `check` also
executes CLI round trips and independent numerical assertions. Outputs live in
`.tmp/docs/`; no generated pages are written into editable `docs/`. GUI examples
use offscreen Qt and isolated settings/logs instead of personal Studio state.

`linkcheck` additionally checks external destinations and therefore requires
network access. Internal rendered destinations and anchors are checked on every
build. Temporary network or publisher rate limits should be investigated
separately from source errors.

## Authoring and accuracy

Write Markdown with MyST for directives, cross-references, and labeled LaTeX
equations. Define symbols and units before using them. Link to the relevant
implementation and primary literature, and explain the actual estimator rather
than only a continuum idealization. A method chapter must cover selection,
normalization, averaging, missing values, numerical approximations, outputs,
and limitations as well as a worked example.

Update `coverage.json` when adding commands, analyses, or shared numerical
processes. Builds reject missing/obsolete CLI coverage, missing pages, invalid
reference entrypoints, and invalid registered command examples. This catches
structural drift; a source review is still required when changing numerical
behavior. Generated options alone cannot explain scientific assumptions.

Add new examples to the checked synthetic script. Prefer independent analytic
expectations and conservation checks to assertions that restate the code.
Keep inputs small and deterministic. Do not add performance measurements or
large/private trajectories. Store source figures or example code in the repo;
generated figures and screenshots belong in `.tmp/`.

## GitHub Pages from this repository

The Documentation workflow builds on pull requests and pushes to `main`.
Pull requests upload a downloadable HTML artifact. Successful builds of `main`
upload a Pages artifact and deploy it using GitHub's official actions, with a
serialized deployment and narrowly scoped deployment permissions.

One-time repository setup:

1. Open **Settings → Pages** in `rskort/LiNaK`.
2. Set **Build and deployment → Source → GitHub Actions**.
3. Merge/push the documentation changes to `main`, or run **Documentation**
   manually on `main`.
4. Inspect the Actions deployment and the `github-pages` environment.

The expected project URL is `https://rskort.github.io/LiNaK/`. The site uses
relative asset/navigation URLs and a `.nojekyll` marker. No generated HTML,
separate repository, `gh-pages` branch, custom domain, or external hosting
service is required. See the
[official Pages workflow guide](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

The site follows `main`, not a release archive. Its footer records package
version and source commit. Review documentation together with scientific changes;
the site may describe behavior newer than a user's installed release. Pinning
the source revision remains necessary for reproducible research.

```{toctree}
:hidden:

README
```
