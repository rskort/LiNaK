# Troubleshooting and interpreting diagnostics

## Establish what was actually computed

Start with `linak --version`, the exact command, input paths, and the complete
terminal message. Inspect HDF5 metadata, coordinate mode, units, effective
options, selected frames, and profile count. In Studio, open **Advanced → Logs**
from the footer message. A successful command establishes that the implemented
calculation completed, not that every physical assumption was appropriate.

| Symptom | Likely explanation and action |
| --- | --- |
| Cell/PBC error for RDF | At least one frame lacks a nonsingular fully periodic cell. Supply the actual cell during preparation. |
| Density uses a raw axis | Surface reference was unavailable or insufficiently trusted. Inspect selection and per-frame diagnostics. |
| Unexpected density magnitude | Check mass versus number, linear versus volume/distribution units, cell volume, and interface averaging. |
| RDF does not tend to one | A solid, slab, finite domain, or heterogeneous reference violates the uniform-density interpretation. |
| No water or changing water counts | Check element aliases, O–H cutoff, PBC, dissociation, and ambiguous proton-sharing states. |
| Position trajectories jump | Wrapped representatives cross the cell cut, or molecular class membership changes. Do not treat this as diffusion directly. |
| Coordination is fractional | The cutoff has a smooth taper; inspect its width and RDF-derived provenance. |
| Potential reference rejected | Inspect water support, substrate clearance, grid resolution, field/variation checks, and source-matched Fermi energy. |
| Temperature differs from CP2K | Verify velocity units, group membership, fixed/constraint DOFs, and COM removal. |
| Missing uncertainty | Too few contributing frames/blocks, unsupported view, or older files without sufficient statistics. Recompute or inspect the availability reason. |
| A spatial view is disabled | The saved result lacks required geometry or accumulators. Recompute the appropriate outputs. |
| Opening reports an old schema | Recompute from the source with the current version; opening does not migrate or delete it. |

## Long-running calculations

Convert text trajectories once and request only the required species pairs and
frame range. Dense pair calculations can require work proportional to
$N_{\rm frames}N_A N_B$; more workers can increase memory use and do not remove
the pair-count cost. Molecular selection adds per-frame classification.
Inspect the shared [execution policy](../compute-parallelism.md) and
[numerical behavior](../methods/numerics.md) before tuning threads or memory.

For RDF, no `--species` can enumerate many pairs. `--species Pt Pt` still counts
all eligible Pt–Pt pairs in every selected frame. In an elongated cell, a cutoff
search can reduce unnecessary distant-pair work, but neither a tall vacuum region
nor HDF5 input makes dense neighbor structure free to evaluate.

## Unexpected files or names

Default results go beside the source in `LiNaK_outputs`. Collision counters
preserve existing results. Multi-profile position updates merge only compatible
source/timing/geometry/reference grids. See [output conventions](../reference/output-files.md).

Repository development commands should run through `python dev.py`. Their caches,
fixtures, screenshots, logs, and reports belong under `.tmp/`, which can be
deleted when commands are stopped. Real analysis results, raw inputs, CP2K
backups, virtual environments, and release archives are separate persistent data.

## Reporting an issue

Include the version/revision, operating system/Python, minimal command, complete
error, and relevant metadata. A small synthetic reproducer is preferable to a
private trajectory. For scientific discrepancies include the expected formula,
units, cell matrix/PBC, selectors, frame weights, and an independent calculation.
Do not silently remove failed snapshots or substitute zero for missing data.
