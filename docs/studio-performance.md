# Studio preview performance

Studio keeps full-resolution numerical arrays separate from the paths and
pixels drawn in its preview. These optimizations use NumPy, SciPy, Matplotlib,
and Qt on the CPU; no GPU, compiler, or additional runtime dependency is needed.

## Preview and export

- Monotonic curves use ordered extrema and endpoints per physical screen
  column. Gaps remain gaps, and zooming refines the displayed path. Custom
  transforms, step plots, and explicit marker subsampling retain full detail.
- Heatmap layers are composited into a viewport-sized RGBA image. Density
  reduction uses physical bin areas and missing-data coverage. Spatial
  orientation uses stored moments and counts, retaining separate folded
  interface means before deriving the displayed quantity.
- Colors, opacity, normalization, colormaps, colorbars, and layer order remain
  independent. Appearance changes reuse projected data and viewport reductions.
- Automatic limits use full-resolution data. Calculations, fits, integrals,
  figure exports, and numerical exports retain their full scientific resolution.
  Calling `savefig` on a preview figure also renders its original data.
- Large position catalogs keep their saved selections and scientific bin sizes.
  Opening Studio no longer changes these settings to reduce drawing work.

The shared `plot_multi_line_series` and `plot_heatmap_series` functions accept
an optional `render_context=PreviewRenderContext(...)`. Without it, their
existing full-detail behavior is unchanged. Studio supplies the context only
for previews; it is not persisted in plotting profiles.

## State and projection

Layer changes update the affected requested settings and list rows. Undo/redo
stores reversible changes and shares untouched layers and views. Rendered
automatic values remain separate from requested settings and undo history.
The Qt canvas and toolbar are retained across numerical view replacements.
Compatible appearance updates reuse a background; changed geometry or layout
invalidates it. Generation and revision guards reject stale worker results.

Registered density, position, and spatial orientation projections transfer
conservative footprint weights directly into requested bins. Filtered 1D
orientation projections use the same transfer. They avoid sorting an intermediate
registered 4D grid, while preserving geometry-specific volumes, source/frame
coverage, and interface pooling. The explicit materialized-registration API
remains available. Expansion batches obey the existing memory policy and
cancellation checks. GUI caches are revision keyed and byte limited; ordinary
mutable Python inputs are recomputed.
