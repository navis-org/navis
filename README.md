[![Docs](https://github.com/navis-org/navis/actions/workflows/build-docs.yml/badge.svg)](https://github.com/navis-org/navis/actions/workflows/build-docs.yml) [![Tests](https://github.com/navis-org/navis/actions/workflows/test-package.yml/badge.svg)](https://github.com/navis-org/navis/actions/workflows/test-package.yml) [![Test tutorials](https://github.com/navis-org/navis/actions/workflows/test-tutorials.yml/badge.svg)](https://github.com/navis-org/navis/actions/workflows/test-tutorials.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/navis-org/navis/blob/master/examples/colab.ipynb) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8191725.svg)](https://zenodo.org/doi/10.5281/zenodo.4699382) [![Downloads](https://pepy.tech/badge/navis)](https://pepy.tech/project/navis)

<img src="https://github.com/navis-org/navis/raw/master/docs/_static/logo_new.png" height="150">

NAVis is a Python library for **N**euron **A**nalysis and **Vis**ualization.
Its heavy lifting runs on a compiled Rust core
([navis-fastcore](https://github.com/schlegelp/fastcore-rs)), so it keeps up
with connectome-scale data - on a laptop.

Visit our documentation [here](https://navis-org.github.io/navis/ "NAVis Documentation")!

## Getting started
NAVis requires Python 3.11 or later. To install it with all the optional extras:

```sh
pip3 install "navis[all]"
```

The Rust core ships as prebuilt wheels for macOS, Windows and Linux, so there is
nothing to compile. If you run into issues, try a minimal install (`pip3 install navis`)
and add optional dependencies as needed - see the
[install instructions](https://navis-org.github.io/navis/stable/installation/) for details.

> [!TIP]
> Coming from NAVis 1.x? Version 2.0 is a lot faster, but it also renames and
> changes a few things. See the
> [migration guide](https://navis-org.github.io/navis/stable/migrating_2.0/) for what's
> new and what you might have to update in your code.

<p align="center">
  <img src="https://github.com/navis-org/navis/raw/master/docs/_static/readme_cx_blink.gif" alt="Central complex neurons appearing one by one, rendered as meshes with NAVis" width="720">
  <br>
  <sub>50 central complex cell types, left and right, from the <a href="https://neuprint.janelia.org">male CNS connectome</a>, rendered with NAVis.</sub>
</p>

## Fast
All the expensive parts of NAVis - graph traversal, geodesic distances, NBLAST,
mesh operations and transforms - run in compiled Rust. Look ma, no for-loops! 😉

A few examples:

* **NBLAST**: all-by-all for 160k zebrafish neurons (~25 billion comparisons) in about
  12 hours
* **skeletonization**: a 200k-face mesh to skeleton in under 0.1 seconds on a laptop
* **axon/dendrite split**: a 100k-node skeleton in 0.35 seconds on a laptop
* **mesh smoothing**: a 1M-face mesh in under 40 milliseconds on a laptop

## AI coding assistants
Using an AI coding assistant (Claude Code, Cursor, Copilot and co)? Point it at
[llms.txt](https://navis-org.github.io/navis/stable/llms.txt): a condensed index of the whole
API plus the things that are easy to get wrong (brain spaces, units, what NBLAST needs),
with per-section `llms-full-*.txt` files for the complete docstrings. For example, add
this line to your `CLAUDE.md`, `AGENTS.md` or Cursor rules:

```
NAVis docs for LLMs: https://navis-org.github.io/navis/stable/llms.txt
```

## Features
**Load & convert**
* **polyglot**: work with and convert between neuron skeletons, meshes, dotprops and images
* **import-export**: read/write SWCs, neuroglancer's ["*precomputed*"](https://github.com/google/neuroglancer/tree/master/src/datasource/precomputed) format, NMX/NML, NRRD, mesh-files and more
* **remote data**: load neurons directly from [neuPrint](https://neuprint.janelia.org), [neuromorpho.org](http://neuromorpho.org) and other online repositories
* **R-friendly**: exchange neurons with the [natverse](http://natverse.org) by reading/writing `.rds`/`.rda` files - no R or `rpy2` required

**Analyze & compare**
* **process**: skeletonization, meshing, smoothing, repair, downsampling, etc.
* **morphometrics**: Strahler analysis, cable length, volume, tortuosity and more
* **similarity**: compare & cluster by morphology (e.g. NBLAST, persistence or form factor) or connectivity metrics
* **transform**: move data between template brains (built-in support for HDF5, CMTK, Elastix and landmark-based transforms)
* **machine learning**: utilities to prepare neurons as model inputs (e.g. sampling, normalization, augmentation)
* **model** neurons and networks using the *NEURON* simulator

**Visualize**
* **plot**: 2D (matplotlib) and 3D (octarine, plotly or k3d) plots
* **render**: use Blender 3D for high quality [visualizations](https://youtu.be/wl3sFG7WQJc)

**Scale**
* **parallel**: out-of-the-box support for multiprocessing - locally or on a cluster (dask, SLURM)
* **extensible**: build your own package on top of navis - see [pymaid](https://pymaid.readthedocs.io/en/latest/) for example

## Questions?
Questions on how to use `navis` are best placed in [discussions](https://github.com/navis-org/navis/discussions). Same goes for cool projects or analyses you made using `navis` -
we'd love to hear from you!

## Changelog

A summary of changes can be found
[here](https://navis-org.github.io/navis/stable/changelog/). If you are upgrading
from 1.x, see the [migration guide](https://navis-org.github.io/navis/stable/migrating_2.0/).

## NAVis & friends
<p align="center">
<img src="https://github.com/navis-org/navis/blob/master/docs/_static/navis_ecosystem.png?raw=true" width="700">
</p>

NAVis comes with batteries included but is also highly extensible. Some
libraries built on top of NAVis:
* [flybrains](https://github.com/navis-org/navis-flybrains) (_Drosophila_, mostly), [fishbrains](https://github.com/navis-org/navis-fishbrains) and [mousebrains](https://github.com/navis-org/navis-mousebrains) provides brain templates, meshes and transforms to use with navis
* [pymaid](https://pymaid.readthedocs.io/en/latest/) pulls and pushes data from/to CATMAID servers
* [fafbseg](https://fafbseg-py.readthedocs.io/en/latest/index.html) contains tools to work with auto-segmented data for the FAFB EM dataset including FlyWire

## Who uses NAVis?
NAVis has been used in a range of neurobiological publications. See [here](https://navis-org.github.io/navis/stable/publications/) for a partial list.

We have implemented various published algorithms and methods:

1. NBLAST: Comparison of neurons based on morphology [(Costa et al., 2016)](https://www.cell.com/neuron/fulltext/S0896-6273(16)30265-3?_returnURL=https%3A%2F%2Flinkinghub.elsevier.com%2Fretrieve%2Fpii%2FS0896627316302653%3Fshowall%3Dtrue)
2. Vertex Similarity: Comparison of neurons based on connectivity [(Jarrell et al., 2012)](http://science.sciencemag.org/content/337/6093/437.long)
3. Comparison of neurons based on synapse distribution
[(Schlegel et al., 2016)](https://elifesciences.org/content/5/e16799)
4. Synapse flow centrality for axon-dendrite splits [(Schneider-Mizell et al., 2016)](https://elifesciences.org/articles/12059)

Working on your own cool new method? Consider adding it to NAVis!

## Citing NAVis
We'd love to know if you found NAVis useful for your research! You can help us
spread the word by citing the DOI provided by Zenodo [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8191725.svg)](https://zenodo.org/doi/10.5281/zenodo.4699382)

## License
This code is under [GNU GPL V3](LICENSE).

## Acknowledgments
NAVis is inspired by and inherits much of its design from the excellent
[natverse](http://natverse.org) R packages by
[Greg Jefferis](https://github.com/jefferis), [Alex Bates](https://github.com/alexanderbates),
[James Manton](https://github.com/ajdm) and others.

## Contributing
Want to contribute? Great, here is how!

#### Report bugs or request features
Open an [issue](https://github.com/navis-org/navis/issues). For bug reports
please make sure to include some code/data with a minimum example for us to
reproduce the bug.

#### Contribute code
We're always happy for people to contribute code - be it a small bug fix, a
new feature or improved documentation.

Here's how you'd do it in a nutshell:

1. Fork this repository
2. `git clone` it to your local machine
3. Install the full development dependencies with `pip install -r requirements.txt`
4. Install the package in editable mode with `pip install -e ".[all]"`
5. Create, `git add`, `git commit`, `git push`, and pull request your changes.

Run the tests locally with `pytest -v`.

Docstrings should use the [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) format,
and make sure you include any relevant links and citations.
Unit tests should be [doctests](https://docs.python.org/3/library/doctest.html)
and/or use [pytest](https://docs.pytest.org/en/stable/) in the `./tests` directory.

Doctests have access to the `tmp_dir: pathlib.Path` variable,
which should be used if any files need to be written.

Feel free to get in touch either through an [issue](https://github.com/navis-org/navis/issues)
or [discussion](https://github.com/navis-org/navis/discussions) if you need
pointers or input on how to implement an idea.
