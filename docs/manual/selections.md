# Species, frames, time, and interfaces

## Choose the physical entities

| Selector | Meaning |
| --- | --- |
| `O`, `element:O` | All oxygen atoms |
| `species:Ow` | Atoms with the stored raw label `Ow` |
| `all` | All applicable atoms/entities, with command-specific profile splitting |
| `mol:H2O` / `H2O` | Detected water molecules represented by center of mass |
| `mol:OH`, `mol:H3O` | Detected hydroxyl/hydronium entities |
| `mol:H`, `mol:O` | Free H/O under the O–H connectivity classifier |
| `atoms[0,2..4]` | A fixed zero-based atom set in supported pair selectors |

Availability differs by analysis. The generated command reference gives accepted
syntax; each method page describes selection semantics. Bare `H` and `O` remain
element selections, including atoms in molecules. Molecular recognition uses
geometry, not the atom label. `species:OH` means a stored label rather than a
detected hydroxyl. Dynamic molecular identities are reclassified each frame.

For pair analyses use repeatable `--species A B`:

```bash
linak compute rdf run.traj.h5 --species Pt O --species Pt mol:H2O
linak compute coordination run.traj.h5 --species Na mol:H2O --cutoff 3.2
```

RDF treats a reversed requested pair as the same curve. Coordination is
directional: the first selector defines tracked centers. Shared-member pairs
are excluded; a molecule is not its own neighbor through its constituent O.

## Frame and time selection

Use the supported frame-range options of each command, or convert an explicit
working segment:

```bash
linak apply convert run.xyz --input input.inp --select first:1000f -o first.traj.h5
linak apply convert run.xyz --input input.inp --select range:1000f:5000f -o production.traj.h5
```

Selection units include frames (`f`), MD steps (`step`), physical time, and
percentages where supported. Physical-time selections need resolved timing.

| Request | Resolution |
| --- | --- |
| `first:Nf`, `last:Nf` | The first/last positive integer N frames, capped at the available count |
| `first:p%`, `last:p%` | $\max(1,\lfloor Tp/100\rfloor)$ frames, for $0<p\leq100$ |
| `range:af:bf` | Zero-based frame interval $[a,b)$; `range:1000f:5000f` selects indices 1000–4999 before clipping |
| `range:a%:b%` | Floored fractional bounds with a nonempty retained interval |
| Time/step ranges | Search the resolved ordered time/step grid, including both threshold endpoints when present |

Time/step `first` and `last` requests resolve a **count** from how many grid
values are at or below the requested threshold, then take that many frames
from the corresponding end. Do not equate this with measuring a duration
backward from the final timestamp for an irregular or offset grid. Range
bounds are clipped to available frames, and the current resolver retains at
least one frame even when an out-of-range request would otherwise be empty.
Inspect the effective interval and source mapping. See the
[selection implementation](../../src/linak/conversion.py).

For a regular saved trajectory with interval $\Delta t$ in fs, a newly indexed
time axis is $t_n=n\Delta t$ and $t_n^{\rm ps}=t_n/1000$. Source MD step IDs and
absolute simulation time can carry additional information. A downsampled or
combined trajectory must retain an interval consistent with the saved sequence;
check metadata rather than multiplying the integration step by guesswork.
Potential snapshot timing is explicit and independent of coordinate-trajectory
timing. Irregular sampling must not be interpreted as a regular physical-time
series simply because points are adjacent in a file.

## Surface selection

Use `--surface-elements Pt` when Pt defines the intended substrate. Otherwise
automatic selection relies on chemistry, populations, and mobility heuristics.
Fixed atoms are excluded or included according to the analysis options; read
the stored effective selection. `--include-fixed-surface-atoms` can be needed
when fixed atoms define the desired boundary.

`--surface-layout auto|single-top|single-bottom|symmetric` describes interface
contact. `symmetric` means both sides participate; it does not prove equal
surface chemistry. `--surface-mode auto|layered|rough` selects the plane
estimator. A plane is a global reference, not a local height field.

With `--surface-distance-mode nearest-atom`, distance is instead the shortest
periodic 3D distance to an eligible substrate atom. This changes coordinate
meaning and density units; a radial distribution around an irregular atomic
surface does not have a planar cross-sectional volume. See
[nearest-atom distances](../nearest_surface_distances.md).

## Compare interfaces deliberately

Inspect positive and negative sides before averaging. Folded results use the
method's defined side normalization and averaging, not automatically a pooled
particle average. Optional [interface alignment](../interface-alignment.md)
registers negative-side lateral data with a fixed transform. It does not make
different chemical terminations physically equivalent.
