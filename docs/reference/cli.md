# Command-line reference

Run `linak` without a subcommand to open Studio. `linak --help` lists command
families; append `--help` to any subcommand to inspect its arguments. Global
options, such as `--log-level DEBUG`, go before the subcommand.

The website's command pages are generated from `linak.cli.build_parser`, rather
than a second hand-maintained option list. They include positional arguments,
choices, aliases in usage, and parser defaults. `None` commonly means that the
handler resolves a value from the input or saved settings: it is not necessarily
the effective scientific default. The manual and output provenance explain
those resolutions. Suppressed compatibility arguments are intentionally omitted.

Use the [workflow manual](../manual/workflows.md) to choose an analysis and the
[input guide](../manual/inputs.md) to prepare data. Paths containing spaces need
shell quotes. Examples use `bash` syntax; keep a command on one line in PowerShell
or use PowerShell's continuation syntax.

`hdf5` has the aliases `hd` and `h5`. It operates on tabular data and analysis
containers; it is distinct from the scientific `compute` commands.

The subcommand index below is added during the documentation build.
