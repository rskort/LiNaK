# Scientific assumptions and known limitations

These are limitations of the documented definitions or current implementation.
They should be considered when designing a calculation, rather than repaired
by relabeling or visually normalizing a plot.

| Area | Assumption or limitation | Practical consequence |
| --- | --- | --- |
| RDF geometry | Automatic radius uses half the minimum perpendicular height, then bin rounding | Conservative for ordinary bins, not always the largest complete MIC sphere |
| RDF radius validation | Explicit radius lacks a shortest-translation bound check; an automatic bin wider than the bound can overshoot | Choose/check the radius against every cell; unsafe shells invalidate ordinary normalization |
| RDF reference | Uniform whole-cell ideal reference | A slab, crystal selection, or interface need not have a tail of one |
| Molecular classification | O–H cutoff graph and conservative ambiguity rules | Proton sharing/dissociation can change class membership; not an electronic bond definition |
| Surface plane | Global scalar Cartesian-axis reference with heuristics | No local height field or universally correct plane for steps/roughness |
| Nearest-atom distance | Minimum 3D periodic atom distance | Nonnegative coordinate distributions, not planar volumetric density |
| Interface folding | Defined equal-side means | Does not imply chemically equivalent surfaces or pooled populations |
| Registration | Fixed metric-compatible lateral transform and conservative bin remapping | Does not infer atomistic detail below the saved grid or alter molecular angle definitions |
| Potential geometry | Cartesian-Z slab, laterally skewed but decoupled Z | General tilted-normal fields are unsupported |
| Potential reference | One explicit water reservoir/window, validation and source-matched Fermi gauge | Some systems/snapshots have no accepted scalar reference under this definition |
| Temperature | Velocity DOFs are 3N or groupwise 3N−3 | General constraint/thermostat DOFs must be matched independently |
| Statistics | Finite blocks and defined observation units | A bootstrap interval does not establish independent sampling or equilibration |
| Aggregated results | Only retained moments/covariance can be transformed | Some uncertainty overlays require recomputation or remain unavailable |
| Precision | Bulk arrays can be rounded to float32 on disk | Upcasting/compression settings cannot recover discarded digits |
| Fits | Unweighted descriptive least squares | Good residual metrics do not establish a physical model or parameter confidence interval |
| Tracking | Stable atom identity/order and sampled periodic representatives | Position traces are not automatically diffusion/unwrapped displacement estimates |

Method chapters give the exact definitions and restrictions. For the tilted
example, see [cell geometry](../methods/geometry.md); for heterogeneous references,
see [RDF](../rdf.md). The documentation project records these behaviors without
changing algorithms or defaults.
