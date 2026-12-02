# Molecular classification and periodic centers

## A connectivity graph, not a force-field bond list

For each frame form a bipartite graph of oxygen and hydrogen atoms. An edge
exists when the MIC O–H separation is inside the configured cutoff (default
1.27 Å). Oxygens with one, two, or three unambiguous attached hydrogens identify
OH, H2O, or H3O. Free H/O have no classified bonds. Shared hydrogens and
overcoordinated or ambiguous oxygens are diagnosed and excluded from ordinary
molecular classes. Exact edge comparison and exceptional cases follow the
[classifier implementation](../../src/linak/analysis/water.py).

This is a geometric operational definition. It does not infer a bond order,
electronic protonation state, or reaction mechanism. Near the cutoff, thermal
motion can change membership between adjacent frames. Pair analysis has no
implicit molecule-lifetime filter.

The [water guide](../water-detection.md) details the acceptance rules and cache.
The cKDTree and ASE topology backends are implementations of the same intended
per-frame classification, not different chemical models.

## Reconstruct an entity around its anchor

For a molecular anchor at $\mathbf r_a$ and member atoms $j$, construct

```{math}
:label: molecular-com
\widetilde{\mathbf r}_j=\mathbf r_a+
\operatorname{MIC}(\mathbf r_j-\mathbf r_a),\qquad
\mathbf R=\frac{\sum_j m_j\widetilde{\mathbf r}_j}{\sum_j m_j}.
```

This is mass-weighted, not the geometric centroid. It prevents a molecule
straddling the primary-cell cut from having a center in the middle of the box.
For water, oxygen anchors two hydrogens reconstructed from O–H MIC vectors.
The complete entity mass is used in molecular mass-density histograms.

As a simple 1D example, put O at 9.8 Å and H atoms at 0.5 and 9.5 Å in a
10 Å period. The first H is reconstructed at 10.5 Å, not left at 0.5 Å.
Using nominal masses 16, 1, 1 gives
$(16(9.8)+10.5+9.5)/18\simeq9.8222$ Å. The actual code uses ASE atomic masses
and three-dimensional bond vectors.

Whole-molecule PBC wrapping then shifts all reconstructed members by the same
lattice vector so the COM has the desired periodic representative. It does not
force every member independently inside the primary cell.

## Pair eligibility

Let $S_i$ be the set of atomic members of entity $i$. For a requested center
and neighbor relation,

```{math}
:label: entity-eligibility
\chi_{ij}=\begin{cases}1&S_i\cap S_j=\varnothing,\\0&\text{otherwise.}\end{cases}
```

An atom has a singleton member set. Thus the rule excludes atomic self-pairs,
an entity paired with itself, and a water COM paired with one of its own H/O.
RDF excludes these pairs from both counts and ideal-reference denominators;
coordination excludes them from neighbor sums. Omitting denominator exclusions
would create a finite-size normalization bias.

## Identity over time

Atomic tracking requires consistent atom count/order and element assignment.
Molecular position/coordination tracking uses anchor identities. A class can
disappear when an anchor dissociates and reappear later; its missing samples
remain unavailable rather than becoming zero coordinates or zero coordination.
This does not guarantee that the same hydrogen atoms remain attached.

Automatic molecular profile enumeration can apply a minimum occurrence threshold;
an explicitly requested class follows its documented selection rules. Do not
interpret that threshold as a chemical residence-time measurement.

## Caching and precision

Topology caches store exact per-frame memberships with geometry fingerprints,
classifier settings, and completion/version information. A cache hit reuses
membership, not an old COM or orientation. Geometry is computed from the current
stored coordinates. Missing/incompatible caches can be rebuilt; a reused cache
does not freeze connectivity across a reactive trajectory.

Classification close to a geometric threshold can depend on stored float
precision. Reproducibility requires the same coordinates, cell/PBC, cutoff,
classifier version, and element mapping. Sampling uncertainty does not include
uncertainty in the chosen molecular definition.

Implementation: [molecular geometry](../../src/linak/analysis/water.py),
[topology persistence](../../src/linak/analysis/topology.py), and
[pair entities](../../src/linak/analysis/entities.py).

```{toctree}
:maxdepth: 1

../water-detection
```
