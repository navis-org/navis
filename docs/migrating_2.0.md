---
icon: material/sign-direction
hide:
  - navigation
---

# :material-sign-direction: Migrating to {{ navis }} 2.0

{{ navis }} 2.0 is the first major release since 1.0, which means we finally got to
break a few things. This page gives you a quick overview of what changed and what
you may have to change in your own code. For the full list of additions, improvements
and fixes, see the [changelog](changelog.md).

!!! tip "TL;DR"
    Most code will keep working: the old names are still around and will simply
    emit a `DeprecationWarning`. The things most likely to bite you are the
    [removed interfaces](#removed), the [results that change](#results-that-change)
    and the new [requirements](#requirements).

## What's new in 2.0

<div class="grid cards" markdown>

-   :simple-rust:{ .lg .middle } __Rust is the engine__

    ---

    [navis-fastcore](https://github.com/schlegelp/fastcore-rs) is now required and
    the pure-Python fallbacks are gone. The same goes for the various optional
    backends for mesh simplification and smoothing, CMTK/elastix binaries and `pycpd`.
    Everybody gets the one fast implementation - see
    [how much faster](#how-much-faster) below.

-   :material-cube-outline:{ .lg .middle } __One neuron model__

    ---

    Each neuron type now declares in one place which data belongs to its
    nodes, vertices, points or voxels. That gives us [`navis.masked`][navis.masked]
    to work on part of a neuron, [`Neuron.attach`][navis.BaseNeuron.attach] to carry
    your own data along, and a [`Mesh`][navis.Mesh] that keeps its skeleton
    through subsetting, masking and simplification.

-   :material-tag-text-outline:{ .lg .middle } __One name per thing__

    ---

    The neuron classes are now [`Skeleton`][navis.Skeleton], [`Mesh`][navis.Mesh],
    [`Voxels`][navis.Voxels] and [`Dotprops`][navis.Dotprops]. A distance cap is
    always `max_dist`, `min_size` always counts elements and `min_length` is always
    a distance. And every morphology function that takes a single neuron is also a
    method (e.g. `sk.heal()`, `sk.smooth()`).

-   :material-new-box:{ .lg .middle } __New tools__

    ---

    [`plot_collage`][navis.plot_collage], [`plot3d(snapshot=True)`][navis.plot3d],
    [`nblast_knn`][navis.nblast_knn], mesh healing and soma detection, a proper
    sparse [`Voxels`][navis.Voxels] toolkit, `navis.ml`, `.rds`/`.rda` I/O without R,
    [`Pipeline`][navis.Pipeline] and parallel backends that can run on a cluster.

</div>

On top of that there are a *lot* of bug fixes. Quite a few of them mean you will get
slightly different numbers than in 1.12 - see [Results that change](#results-that-change).

## How much faster you ask?

We benchmarked 59 functions in {{ navis }} 1.11 against 2.0. The median function
is **18x faster** and needs **8x less memory**. 13 functions are more than 100x
faster, and only two got (marginally) slower. Some highlights:

| Function | 1.11 | 2.0 | Faster | Peak memory |
|----------|-----:|----:|-------:|------------:|
| [`betweenness_centrality`][navis.betweenness_centrality] | 7.6 s | 1.4 ms | 5,400x | 35 MB :octicons-arrow-right-24: 2 MB |
| [`CMTKtransform`][navis.transforms.CMTKtransform] (100k points) | 1.6 s | 1.2 ms | 1,300x | 52 MB :octicons-arrow-right-24: 26 MB |
| [`geodesic_matrix`][navis.geodesic_matrix] (1k x 1k nodes) | 4.7 s | 6.7 ms | 700x | 842 MB :octicons-arrow-right-24: 4 MB |
| [`prune_twigs`][navis.prune_twigs]`(exact=True)` | 22.5 s | 40 ms | 570x | 4.5 GB :octicons-arrow-right-24: 10 MB |
| [`heal_skeleton`][navis.heal_skeleton] (51 fragments) | 2.3 s | 19 ms | 120x | 348 MB :octicons-arrow-right-24: 10 MB |
| [`split_axon_dendrite`][navis.split_axon_dendrite] | 30.5 s | 0.35 s | 87x | 7.0 GB :octicons-arrow-right-24: 76 MB |
| [`plot2d`][navis.plot2d] (mesh, 200k faces) | 0.40 s | 4.8 ms | 83x | 82 MB :octicons-arrow-right-24: 11 MB |
| [`smooth_mesh`][navis.smooth_mesh] (1M faces) | 1.6 s | 35 ms | 46x | 833 MB :octicons-arrow-right-24: 108 MB |
| [`nblast_allbyall`][navis.nblast_allbyall] (200 neurons) | 13.2 s | 1.9 s | 7x | about the same |

Unless noted otherwise, skeleton functions were run on a 100k-node skeleton.

??? info "How we measured"
    - 1.11 ran **without** navis-fastcore, which was optional back then. If you already
      had fastcore installed, your speed-up will be smaller.
    - 2.0 was measured on a pre-release build (`2.0.0-rc.1`) on an Apple M3 Max. Each function runs
      in a fresh process; times are the best of several runs, and memory is the peak
      memory used by the call.
    - The biggest wins come from functions that used to build a full n x n matrix
      (e.g. all-by-all geodesic distances) to answer a question you can get by
      simply walking the tree. That's why many of them save as much memory as time.
    - NBLAST was timed with the fastcore backend, which is now the default. The old
      pure-Python backend (`backend="builtin"`) runs at about the same speed as before.
    - The benchmark lives in the `.benchmark/` folder of the repository if you want to
      run it yourself.

## Migration checklist

!!! info "Finding old names in your code"
    Python hides `DeprecationWarning`s by default outside of `__main__`. Run your
    code with `python -W default::DeprecationWarning` (or `pytest -W default`) to
    see them.

### Renamed (old name still works)

These will keep working for now but emit a `DeprecationWarning`:

| Old | New |
|-----|-----|
| `navis.TreeNeuron` | [`navis.Skeleton`][] |
| `navis.MeshNeuron` | [`navis.Mesh`][] |
| `navis.VoxelNeuron` | [`navis.Voxels`][] |
| `navis.break_fragments()` | [`navis.split_components()`][navis.split_components] |
| `navis.split_into_fragments()` | [`navis.split_neurites()`][navis.split_neurites] |
| `navis.graph.connected_subgraph()` | [`navis.graph.connecting_nodes()`][navis.graph.connecting_nodes] |
| `Skeleton.subtrees` | `Skeleton.connected_components()` |
| `Skeleton.n_trees`, `Skeleton.n_skeletons` | `Skeleton.n_components` |
| `Skeleton.is_tree` | [`Skeleton.is_acyclic`][navis.Skeleton.is_acyclic] |
| `nblast_*(limit_dist=)` | `max_dist=` |
| `geodesic_matrix(limit=)`, `average_skeletons(limit=)` | `max_dist=` |
| `cable_overlap(dist=)` | `max_dist=` |
| `split_neurites(min_size=)` | `min_length=` |
| `prune_twigs(size=)` | `min_length=` |
| `drop_fluff(keep_size=)` | `min_size=` |
| `heal_skeleton(drop_disc=)`, `heal_mesh(drop_disc=)` | `keep_largest=` |
| `smooth_mesh(L=)` | `lamb=` |
| `bridging_graph(reciprocal=)` & co. | `inverse_weight=` (default changed from `0.5` to `1`) |
| `simplify_mesh(backend=)`, `smooth_mesh(backend=)` | ignored - there is only one backend now |

A few things to note:

- The old class names are **aliases**, so `isinstance(x, navis.TreeNeuron)` and
  subclassing work as before, and old pickled neurons still load. However,
  `.type` now reads e.g. `"navis.Skeleton"` - if you filter by that string
  (e.g. in a [`NeuronList.summary()`][navis.NeuronList.summary]), you will need to update it.
- Passing both the old and the new name of an argument raises a `TypeError`.
- All distance arguments (`max_dist`, `min_length`) now also accept unit strings
  like `"5 microns"`.

### Renamed or changed (no alias)

| Old | New |
|-----|-----|
| `navis.betweeness_centrality` | [`navis.betweenness_centrality`][navis.betweenness_centrality] (typo fixed) |
| `navis.graph.connected_components_of(x, mask)` | `navis.connected_components(x, mask=...)` |
| `break_fragments(..., labels_only=True)` | [`navis.connected_components`][] |
| `dp.drop_fluff(500)` | `dp.drop_fluff(epsilon=500)` (`epsilon` is now keyword-only) |
| `prune_by_strahler(..., relocate_connectors=)` | removed - connectors on pruned branches are now dropped (this was the default anyway) |
| `downsample_neuron(x, method=...)` | now raises a `ValueError` if `method` does not apply to that neuron type (it used to be silently ignored) |
| custom `ivscc_features` feature classes | must subclass `Features` and take a `NeuronContext` instead of a neuron |
| `neuromorpho.find_neurons()` without filters | raises instead of asking for confirmation - pass a filter or `page_limit` |
| `vfb.get_skeletons()` without matches | returns an empty `NeuronList` instead of `None` |

### Removed

| Removed | Use instead |
|---------|-------------|
| `navis.interfaces.r` (and the `navis[r]` extra) | [`read_rds`][navis.read_rds]/[`write_rds`][navis.write_rds] and [`read_rda`][navis.read_rda]/[`write_rda`][navis.write_rda] - no R needed ([tutorial](../generated/gallery/0_io/tutorial_io_03_r)) |
| `navis.interfaces.cytoscape` | [`navis.network2nx`][] + `networkx.write_graphml` |
| the `vispy` backend, `navis.Viewer` | [octarine](https://schlegelp.github.io/octarine/) - [`plot3d`][navis.plot3d] returns an `octarine.Viewer` |
| `plot3d(combine=, shading=, shininess=, name=)` | these were vispy-only |
| `navis.meshes.simplify_mesh_fqmr` & co., `navis.meshes.available_backends` | [`navis.simplify_mesh`][], [`navis.smooth_mesh`][] |
| `navis.find_soma(x)[0]` | [`find_soma`][navis.find_soma] now returns a single node ID (or `None`) |

Still working but deprecated (to be removed in 3.0): the `"binary"` CMTK/elastix
transform backend and the `"python"` (`morphops`/`molesq`) landmark backend.

### Results that change

The functions below return something (slightly) different than in 1.12. In most
cases that's because the old result was wrong. If you have tests pinned to exact
outputs, you will have to update them.

| What | Why |
|------|-----|
| NBLAST scores (~1e-5) | runs on the `float32` coordinates stored in `Dotprops` (~45% less memory); use [`cast_neuron`][navis.cast_neuron] to get `float64` back |
| [`smooth_skeleton`][navis.smooth_skeleton] | the window is now centred (not trailing), branch points stay put and an even `window` is rounded down |
| [`smooth_mesh`][navis.smooth_mesh] | defaults to Taubin's λ&#124;μ filter instead of a plain Laplacian (which shrank the example neuron's volume by 55%) |
| [`smooth_voxels`][navis.smooth_voxels] | treats everything outside the neuron as empty instead of mirroring at the edge |
| [`skeletonize`][navis.skeletonize]`(shave=True)` (the default) | also removes short twigs on thick neurites; use `shave="bristles"` for the old behaviour |
| [`downsample_neuron`][navis.downsample_neuron] | keeps a slightly different set (~7%) of nodes |
| [`find_soma`][navis.find_soma] | returns the node with the fattest neighbourhood instead of all candidates |
| [`fix_mesh`][navis.fix_mesh]`(fill_holes=True)` | now closes holes of any size (trimesh only closed tiny ones), so volume and watertightness change |
| [`Mesh.volume`][navis.Mesh.volume], `Volume.volume` | no longer depend on where the mesh sits - matters for meshes that are not watertight |
| [`drop_internals`][navis.drop_internals] | no longer throws away most of meshes that are far from the origin |
| [`betweenness_centrality`][navis.betweenness_centrality]`(from_=)` | sources right next to the root now count |
| [`collapse_nodes`][navis.collapse_nodes] | no longer re-roots the neuron |
| `node_label_sorting`, [`rewire_skeleton`][navis.rewire_skeleton] | ties are broken deterministically |
| [`ivscc_features`][navis.ivscc_features] | neurons are now **rows** (add `.T` for the old layout), and several features were wrong or have changed meaning |
| bridging transforms | ~29% of the routes in `navis-flybrains` change, mostly because we no longer invert a transform when there is a forward one |
| [`align_rigid`][navis.align.align_rigid], [`align_deform`][navis.align.align_deform] | run on `rcpd` (20-28x faster), return `rcpd` transform objects and fix four `pycpd` bugs |
| [`plot2d`][navis.plot2d] with meshes | proper surface rendering with depth ordering |
| [`read_precomputed`][navis.read_precomputed] | no longer breaks skeletons into many pieces if edges are stored "child first" |
| `models.BayesianTraversalModel` | the summary for nodes not reached for certain within `max_steps` has changed, and there is a new `p_reached` column. Use `method="legacy"` to reproduce older results |
| `parallel=True` | uses `joblib` instead of `pathos` by default |
| NBLAST functions | run on the much faster fastcore backend by default - locally and on a cluster. Scores can differ by ~1e-4 where a point has two equally close neighbours. `approx_nn=True`, `smat=None`, `smat="v1"` and custom scoring functions now raise an error unless you pass `backend="builtin"` |
| [`geodesic_matrix`][navis.geodesic_matrix], [`sholl_analysis`][navis.sholl_analysis], [`make_dotprops`][navis.make_dotprops], [`Voxels`][navis.Voxels] | bug fixes - see the [changelog](changelog.md) |

### Requirements

- Python **3.11** or later
- **`navis-fastcore >= 0.13.2`** is now required. There are prebuilt wheels for macOS,
  Windows and most flavours of Linux - only Alpine Linux needs to build it from source.
  (`pip install navis[fastcore]` still works but doesn't do anything anymore)
- **`sparse-cubes[skeleton] >= 0.5.0`** is now required (for [`Voxels`][navis.Voxels])
- `rcpd` is a new optional dependency for alignment: `pip install navis[cpd]`
- `pathos`, `six` and `pypng` are no longer needed, and `navis[all]` no longer installs `cloud-volume`

!!! note
    The plotting tutorials have been reorganized, so old links to
    `generated/gallery/1_plotting/...` will no longer work.

## Worth a look

None of these break anything, but they might save you some work:

- [**`navis.masked`**][navis.masked]: work on part of a neuron and have your
  changes folded back into the full neuron afterwards - no more subsetting and
  stitching things back together by hand ([tutorial](../generated/gallery/tutorial_basic_03_masking))
- [**`Neuron.attach`**][navis.BaseNeuron.attach]: attach your own per-node or
  per-vertex data and have it follow along through subsetting, masking, etc.
  ([tutorial](../generated/gallery/tutorial_basic_04_attach))
- [**`plot3d(..., snapshot=True)`**][navis.plot3d]: a proper 3D render on a
  matplotlib axes, e.g. for figures you want to annotate or save as PDF
- [**`plot_collage`**][navis.plot_collage]: put a few hundred neurons on a single page
  ([tutorial](../generated/gallery/1d_plotting_misc/zzz_tutorial_plotting_misc_04_collage))
- [**`nblast_knn`**][navis.nblast_knn]: if you only need the top matches - for 164k
  neurons that's a 26 MB k-NN graph instead of a 107 GB score matrix
- [**`navis.Pipeline`**][navis.Pipeline]: chain several operations and run them in
  one go, so neurons are sent to the workers only once
  ([tutorial](../generated/gallery/6_misc/tutorial_misc_00_multiprocess))
- [**`set_parallel_backend`**][navis.set_parallel_backend]: run `parallel=True` on
  `joblib`, a `dask` cluster, SLURM or your own executor - NBLAST included
- [**`downsample_neuron(..., method="rdp")`**][navis.downsample_neuron]: downsample
  by shape, keeping nodes where the neuron actually bends
- [**`smooth_skeleton(..., sigma=)`**][navis.smooth_skeleton]: smooth over a distance
  rather than a number of nodes, so results don't depend on sampling
- **`navis.config.strict`** (or `NAVIS_STRICT=1`): for servers and pipelines - remote
  fetches raise instead of returning partial results, and nothing asks for input
- [**`write_parquet(..., format="neurarrow")`**][navis.write_parquet]: for files that
  need to be read by tools other than {{ navis }}
