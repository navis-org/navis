
#    This script is part of navis (http://www.github.com/navis-org/navis).
#    Copyright (C) 2018 Philipp Schlegel
#
#    This program is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    This program is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.

"""Module contains functions implementing NBLAST."""

import math
import time
import numbers
import os
import operator
from functools import partial

import numpy as np
import pandas as pd

from typing import Callable, Dict, Union, Optional
from typing_extensions import Literal

from navis.nbl.smat import Lookup2d, smat_fcwb, _nblast_v1_scoring

from .. import utils, config, _deprecated
from ..compute.dispatch import cpu_count, default_n_workers
from ..core import NeuronList, Dotprops, make_dotprops
from .base import Blaster, NestedIndices, parse_precision
from .backends import resolve_backend

__all__ = ['nblast', 'nblast_smart', 'nblast_allbyall', 'nblast_knn',
           'sim_to_dist']

fp = os.path.dirname(__file__)
smat_path = os.path.join(fp, 'score_mats')

logger = config.get_logger(__name__)

# This multiplier controls job size for NBLASTs (only relevant for
# multiprocessing and if progress=True).
# Larger multiplier = larger job sizes = fewer jobs = slower updates & less overhead
# Smaller multiplier = smaller job sizes = more jobs = faster updates & more overhead
JOB_SIZE_MULTIPLIER = 1
JOB_MAX_TIME_SECONDS = 60 * 30

# Minimum number of work blocks to create per core. Values > 1 give the process
# pool spare work to hide stragglers (neurons vary in size, so equal block
# *counts* don't mean equal block *times*) at the cost of shipping a little more
# neuron data. See `partition_grid`.
MIN_BLOCKS_PER_CORE = 2

# Scores that combine the query->target and target->query directions into a
# single value, so the result is one matrix the same shape as query x target.
COMBINED_SCORES = ('forward', 'mean', 'min', 'max')
# `both` instead returns the two directions side by side, stacked under a
# (query, score) MultiIndex. Only `nblast` knows how to assemble that.
ALLOWED_SCORES = COMBINED_SCORES + ('both',)


class NBlaster(Blaster):
    """Implements version 2 of the NBLAST algorithm.

    Please note that some properties are computed on initialization and
    changing parameters (e.g. `use_alpha`) at a later stage will mess things
    up!

    Parameters
    ----------
    use_alpha :     bool
                    Whether or not to use alpha values for the scoring.
                    If True, the dotproduct of nearest neighbor vectors will
                    be scaled by `sqrt(alpha1 * alpha2)`.
    normalized :    bool
                    If True, will normalize scores by the best possible score
                    (i.e. self-self) of the query neuron.
    smat :          navis.nbl.smat.Lookup2d | pd.DataFrame | str | Callable
                    How to convert the point match pairs into an NBLAST score,
                    usually by a lookup table:
                     - if 'auto' (default), will use the "official" NBLAST scoring
                       matrices based on FCWB data. Same behaviour as in R's
                       nat.nblast implementation.
                     - if `smat='v1'` it uses the analytic formulation of the
                       NBLAST scoring from Kohl et. al (2013). You can adjust parameter
                       `sigma_scaling` (default to 10) using `smat_kwargs`.
                     - DataFrames will be used to build a `Lookup2d`
                     - if `Callable` given, it passes distance and dot products as
                       first and second argument respectively
                     - if `smat=None` the scores will be generated as the
                       product of the distances and the dotproduct of the vectors
                       of nearest-neighbor pairs
    smat_kwargs:    Dictionary with additional parameters passed to scoring
                    functions. For example: `smat_kwargs["sigma_scoring"] = 10`.
    max_dist :      float | "auto" | None
                    Sets the max distance for the nearest neighbor search
                    (`distance_upper_bound`). Typically this should be the
                    highest distance considered by the scoring function. If
                    "auto", will extract that value from the first axis of the
                    scoring matrix.
    progress :      bool
                    If True, will show a progress bar.

    """

    def __init__(self, use_alpha=False, normalized=True, smat='auto',
                 max_dist=None, approx_nn=False, dtype=np.float64,
                 progress=True, smat_kwargs=dict()):
        """Initialize class."""
        super().__init__(progress=progress, dtype=dtype)
        self.use_alpha = use_alpha
        self.normalized = normalized
        self.approx_nn = approx_nn
        self.desc = "NBlasting"

        if smat is None:
            self.score_fn = operator.mul
        elif isinstance(smat, pd.DataFrame):
            self.score_fn = Lookup2d.from_dataframe(smat)
        elif isinstance(smat, str) and smat == 'auto':
            self.score_fn = smat_fcwb(self.use_alpha)
        elif isinstance(smat, str) and smat == 'v1':
            self.score_fn = partial(
                _nblast_v1_scoring, sigma_scoring = smat_kwargs.get('sigma_scoring', 10)
            )
        else:
            self.score_fn = smat

        if max_dist == "auto":
            try:
                if self.score_fn.axes[0].boundaries[-1] != np.inf:
                    self.distance_upper_bound = self.score_fn.axes[0].boundaries[-1]
                else:
                    # If the right boundary is open (i.e. infinity), we will use
                    # the second highest boundary plus a 5% offset
                    self.distance_upper_bound = self.score_fn.axes[0].boundaries[-2] * 1.05
            except AttributeError:
                logger.warning("Could not infer distance upper bound from scoring function")
                self.distance_upper_bound = None
        else:
            self.distance_upper_bound = max_dist

    def append(self, dotprops: Dotprops, self_hit: Optional[float] = None) -> NestedIndices:
        """Append dotprops.

        Returns the numerical index appended dotprops.
        If dotprops is a (possibly nested) sequence of dotprops,
        return a (possibly nested) list of indices.

        Note that `self_hit` is ignored (and hence calculated from scratch)
        when `dotprops` is a nested list of dotprops.
        """
        if isinstance(dotprops, Dotprops):
            return self._append_dotprops(dotprops, self_hit=self_hit)

        try:
            return [self.append(n) for n in dotprops]
        except TypeError:  # i.e. not iterable
            raise ValueError(f"Expected Dotprops or iterable thereof; got {type(dotprops)}")

    def _append_dotprops(self, dotprops: Dotprops, self_hit: Optional[float] = None) -> int:
        next_id = len(self)
        self.neurons.append(dotprops)
        self.ids.append(dotprops.id)
        # Calculate score for self hit
        if not self_hit:
            self.self_hits.append(self.calc_self_hit(dotprops))
        else:
            self.self_hits.append(self_hit)
        return next_id

    def calc_self_hit(self, dotprops):
        """Non-normalized value for self hit."""
        if not self.use_alpha:
            return len(dotprops.points) * self.score_fn(0, 1.0)
        else:
            dists = np.repeat(0, len(dotprops.points))
            alpha = dotprops.alpha * dotprops.alpha
            dots = np.repeat(1, len(dotprops.points)) * np.sqrt(alpha)
            return self.score_fn(dists, dots).sum()

    def single_query_target(self, q_idx: int, t_idx: int, scores='forward'):
        """Query single target against single target."""
        # Take a short-cut if this is a self-self comparison
        if q_idx == t_idx:
            if self.normalized:
                return 1
            return self.self_hits[q_idx]

        # Run nearest-neighbor search for query against target
        data = self.neurons[q_idx].dist_dots(self.neurons[t_idx],
                                             alpha=self.use_alpha,
                                             # eps=0.1 means we accept 10% inaccuracy
                                             eps=.1 if self.approx_nn else 0,
                                             distance_upper_bound=self.distance_upper_bound)
        if self.use_alpha:
            dists, dots, alpha = data
            dots *= np.sqrt(alpha)
        else:
            dists, dots = data

        scr = self.score_fn(dists, dots).sum()

        # Normalize against best hit
        if self.normalized:
            scr /= self.self_hits[q_idx]

        # For the mean score we also have to produce the reverse score
        if scores in ('mean', 'min', 'max', 'both'):
            reverse = self.single_query_target(t_idx, q_idx, scores='forward')
            if scores == 'mean':
                scr = (scr + reverse) / 2
            elif scores == 'min':
                scr = min(scr, reverse)
            elif scores == 'max':
                scr = max(scr, reverse)
            elif scores == 'both':
                # If both scores are requested
                scr = [scr, reverse]

        return scr


@_deprecated.renamed_kwargs(limit_dist="max_dist")
def nblast_smart(query: Union[Dotprops, NeuronList],
                 target: Optional[str] = None,
                 t: Union[int, float] = 90,
                 criterion: Union[Literal['percentile'],
                                  Literal['score'],
                                  Literal['N']] = 'percentile',
                 scores: Union[Literal['forward'],
                               Literal['mean'],
                               Literal['min'],
                               Literal['max']] = 'forward',
                 return_mask: bool = False,
                 normalized: bool = True,
                 use_alpha: bool = False,
                 smat: Optional[Union[str, pd.DataFrame]] = 'auto',
                 max_dist: Optional[Union[Literal['auto'], int, float]] = 'auto',
                 approx_nn: bool = False,
                 precision: Union[int, str, np.dtype] = 64,
                 n_cores: Optional[int] = None,
                 progress: bool = True,
                 backend: Optional[str] = None,
                 smat_kwargs: Optional[Dict] = dict()) -> pd.DataFrame:
    """Smart(er) NBLAST query against target neurons.

    In contrast to [`navis.nblast`][], this function will first run a
    "pre-NBLAST" in which only 10% of the query dotprops' points are used.
    Using those initial scores we select, for each query, the highest scoring
    targets and run the full NBLAST only on those query-target pairs (see
    `t` and `criterion` for fine-tuning).

    Parameters
    ----------
    query :         Dotprops | NeuronList
                    Query neuron(s) to NBLAST against the targets. Neurons
                    should be in microns as NBLAST is optimized for that and
                    have similar sampling resolutions.
    target :        Dotprops | NeuronList, optional
                    Target neuron(s) to NBLAST against. Neurons should be in
                    microns as NBLAST is optimized for that and have
                    similar sampling resolutions. If not provided, will NBLAST
                    queries against themselves.
    t :             int | float
                    Determines for which pairs we will run a full NBLAST. See
                    `criterion` parameter for details.
    criterion :     "percentile" | "score" | "N"
                    Criterion for selecting query-target pairs for full NBLAST:
                      - "percentile" runs full NBLAST on the `t`-th percentile
                      - "score" runs full NBLAST on all scores above `t`
                      - "N" runs full NBLAST on top `t` targets
    return_mask :   bool
                    If True, will also return a boolean mask that shows which
                    scores are based on a full NBLAST and which ones only on
                    the pre-NBLAST.
    scores :        'forward' | 'mean' | 'min' | 'max'
                    Determines the final scores:
                      - 'forward' (default) returns query->target scores
                      - 'mean' returns the mean of query->target and
                        target->query scores
                      - 'min' returns the minium between query->target and
                        target->query scores
                      - 'max' returns the maximum between query->target and
                        target->query scores
    use_alpha :     bool, optional
                    Emphasizes neurons' straight parts (backbone) over parts
                    that have lots of branches.
    normalized :    bool, optional
                    Whether to return normalized NBLAST scores.
    smat :          str | pd.DataFrame | Callable
                    Score matrix. If 'auto' (default), will use scoring matrices
                    from FCWB. Same behaviour as in R's nat.nblast
                    implementation.
                    If `smat='v1'` it uses the analytic formulation of the
                    NBLAST scoring from Kohl et. al (2013). You can adjust parameter
                    `sigma_scaling` (default to 10) using `smat_kwargs`.
                    If `smat=None` the scores will be
                    generated as the product of the distances and the dotproduct
                    of the vectors of nearest-neighbor pairs.
                    If `Callable` given, it passes distance and dot products as
                    first and second argument respectively.
    smat_kwargs:    Dictionary with additional parameters passed to scoring
                    functions.
    max_dist :      float | "auto" | None
                    Sets the max distance for the nearest neighbor search
                    (`distance_upper_bound`). Typically this should be the
                    highest distance considered by the scoring function. If
                    "auto", will extract that value from the scoring matrix.
                    While this can give a ~2X speed up, it will introduce slight
                    inaccuracies because we won't have a vector component for
                    points without a nearest neighbour within the distance
                    limits. The impact depends on the scoring function but with
                    the default FCWB `smat`, this is typically limited to the
                    third decimal (0.0086 +/- 0.0027 for an all-by-all of 1k
                    neurons).
    approx_nn :     bool
                    If True, will use approximate nearest neighbors. This gives
                    a >2X speed up but also produces only approximate scores.
                    Impact depends on the use case - testing highly recommended!
                    Only supported by `backend="builtin"`, which is itself
                    much slower than the default fastcore backend.
    precision :     int [16, 32, 64] | str [e.g. "float64"] | np.dtype
                    Precision for scores. Defaults to 64 bit (double) floats.
                    This is useful to reduce the memory footprint for very large
                    matrices. In real-world scenarios 32 bit (single)- and
                    depending on the purpose even 16 bit (half) - are typically
                    sufficient.
    n_cores :       int, optional
                    Max number of cores to use for nblasting. Default is
                    half the available cores.
    progress :      bool
                    Whether to show progress bars.
    backend :       str, optional
                    Which NBLAST backend to use. `None` (default) uses
                    `navis.config.default_nblast_backend`, which is "fastcore"
                    (the Rust implementation) unless you change it. The
                    alternative is "builtin", the much slower pure-Python
                    reference implementation and the only one that supports
                    `approx_nn=True`, `smat=None`, `smat="v1"` and custom
                    scoring functions.
                    "auto" picks the fastest backend that supports the request.

    Returns
    -------
    scores :        pandas.DataFrame
                    Matrix with NBLAST scores. Rows are query neurons, columns
                    are targets. The order is the same as in `query`/`target`
                    and the labels are based on the neurons' `.id` property.
    mask :          np.ndarray
                    Only if `return_mask=True`: a boolean mask with same shape
                    as `scores` that shows which scores are based on a full
                    NBLAST and which ones only on the pre-NBLAST.

    References
    ----------
    Costa M, Manton JD, Ostrovsky AD, Prohaska S, Jefferis GS. NBLAST: Rapid,
    Sensitive Comparison of Neuronal Structure and Construction of Neuron
    Family Databases. Neuron. 2016 Jul 20;91(2):293-311.
    doi: 10.1016/j.neuron.2016.06.012.

    Examples
    --------
    >>> import navis
    >>> nl = navis.example_neurons(n=5)
    >>> print(nl.units)
    [8 8 8 8 8] nanometer
    >>> # Convert to microns
    >>> nl_um = nl * (8 / 1000)
    >>> # Convert to dotprops
    >>> dps = navis.make_dotprops(nl_um)
    >>> # Run a NBLAST where only the top target from the pre-NBLAST is run
    >>> # through a full NBLAST
    >>> scores = navis.nblast_smart(dps[:3], dps[3:], t=1, criterion='N')

    See Also
    --------
    [`navis.nblast`][]
                The conventional full NBLAST.
    [`navis.nblast_allbyall`][]
                NBLAST neurons against each other.
    [`navis.synblast`][]
                A synapse-based variant of NBLAST.

    """
    utils.eval_param(criterion, name='criterion',
                     allowed_values=("percentile", "score", "N"))
    # Not `ALLOWED_SCORES`: the second pass here scores individual pairs, and
    # there is nowhere in a single matrix to put a second score per pair.
    utils.eval_param(scores, name='scores', allowed_values=COMBINED_SCORES)

    # All-by-all if no target was provided
    aba = isinstance(target, type(None))
    if aba:
        target = query

    # Make sure we're working on NeuronLists
    query_dps = NeuronList(query)
    target_dps = NeuronList(target)

    # Checked here so that every backend reads `t` the same way
    if criterion == 'N':
        try:
            t = int(t)
        except (TypeError, ValueError):
            raise TypeError(f'`t` must be (convertible to) an integer for '
                            f'criterion "N" - got "{type(t)}"')
        if not 0 <= t <= len(target_dps):
            raise ValueError('`t` must be between 0 and the total number of '
                             f'targets ({len(target_dps)}) for criterion "N", '
                             f'got {t}')
    else:
        try:
            t = float(t)
        except (TypeError, ValueError):
            raise TypeError(f'`t` must be (convertible to) a number for '
                            f'criterion "{criterion}" - got "{type(t)}"')
        if criterion == 'percentile' and not 0 < t < 100:
            raise ValueError('Expected `t` to be between 0 and 100 for '
                             f'criterion "percentile", got {t}')

    n_cores = n_cores or default_n_workers()
    # Normalised once here for every backend (fastcore draws its bars in Rust)
    progress = progress and not config.pbar_hide
    precision = parse_precision(precision)

    # Run NBLAST preflight checks
    nblast_preflight(query_dps, target_dps, n_cores,
                     req_unique_ids=True,
                     req_microns=isinstance(smat, str) and smat == 'auto')

    # Select the backend that will run this NBLAST
    # `max_dist` may be given as a unit string, e.g. "5 microns"
    max_dist = resolve_max_dist(query_dps, max_dist)

    be = resolve_backend("nblast_smart",
                         backend or config.default_nblast_backend,
                         scores=scores, approx_nn=approx_nn, smat=smat)

    return be.nblast_smart(query_dps, target_dps,
                           aba=aba,
                           t=t,
                           criterion=criterion,
                           scores=scores,
                           return_mask=return_mask,
                           normalized=normalized,
                           use_alpha=use_alpha,
                           smat=smat,
                           max_dist=max_dist,
                           approx_nn=approx_nn,
                           precision=precision,
                           n_cores=n_cores,
                           progress=progress,
                           smat_kwargs=smat_kwargs)


@_deprecated.renamed_kwargs(limit_dist="max_dist")
def nblast(query: Union[Dotprops, NeuronList],
           target: Optional[str] = None,
           scores: Union[Literal['forward'],
                         Literal['mean'],
                         Literal['min'],
                         Literal['max']] = 'forward',
           normalized: bool = True,
           use_alpha: bool = False,
           smat: Optional[Union[str, pd.DataFrame, Callable]] = 'auto',
           max_dist: Optional[Union[Literal['auto'], int, float]] = None,
           approx_nn: bool = False,
           precision: Union[int, str, np.dtype] = 64,
           n_cores: Optional[int] = None,
           progress: bool = True,
           backend: Optional[str] = None,
           smat_kwargs: Optional[Dict] = dict()) -> pd.DataFrame:
    """NBLAST query against target neurons.

    This implements the NBLAST algorithm from Costa et al. (2016) (see
    references) and mirror the implementation in R's `nat.nblast`
    (https://github.com/natverse/nat.nblast).

    Parameters
    ----------
    query :         Dotprops | NeuronList
                    Query neuron(s) to NBLAST against the targets. Neurons
                    should be in microns as NBLAST is optimized for that and
                    have similar sampling resolutions.
    target :        Dotprops | NeuronList, optional
                    Target neuron(s) to NBLAST against. Neurons should be in
                    microns as NBLAST is optimized for that and have
                    similar sampling resolutions. If not provided, will NBLAST
                    queries against themselves.
    scores :        'forward' | 'mean' | 'min' | 'max' | 'both'
                    Determines the final scores:

                      - 'forward' (default) returns query->target scores
                      - 'mean' returns the mean of query->target and
                        target->query scores
                      - 'min' returns the minium between query->target and
                        target->query scores
                      - 'max' returns the maximum between query->target and
                        target->query scores
                      - 'both' will return forward and reverse scores as
                        multi-index DataFrame

    use_alpha :     bool, optional
                    Emphasizes neurons' straight parts (backbone) over parts
                    that have lots of branches.
    normalized :    bool, optional
                    Whether to return normalized NBLAST scores.
    smat :          str | pd.DataFrame | Callable
                    Score matrix. If 'auto' (default), will use scoring matrices
                    from FCWB. Same behaviour as in R's nat.nblast
                    implementation.
                    If `smat='v1'` it uses the analytic formulation of the
                    NBLAST scoring from Kohl et. al (2013). You can adjust parameter
                    `sigma_scaling` (default to 10) using `smat_kwargs`.
                    If `Callable` given, it passes distance and dot products as
                    first and second argument respectively.
                    If `smat=None` the scores will be
                    generated as the product of the distances and the dotproduct
                    of the vectors of nearest-neighbor pairs.
    max_dist :      float | "auto" | None
                    Sets the max distance for the nearest neighbor search
                    (`distance_upper_bound`). Typically this should be the
                    highest distance considered by the scoring function. If
                    "auto", will extract that value from the scoring matrix.
                    While this can give a ~2X speed up, it will introduce slight
                    inaccuracies because we won't have a vector component for
                    points without a nearest neighbour within the distance
                    limits. The impact depends on the scoring function but with
                    the default FCWB `smat`, this is typically limited to the
                    third decimal (0.0086 +/- 0.0027 for an all-by-all of 1k
                    neurons).
    approx_nn :     bool
                    If True, will use approximate nearest neighbors. This gives
                    a >2X speed up but also produces only approximate scores.
                    Impact depends on the use case - testing highly recommended!
                    Only supported by `backend="builtin"`, which is itself
                    much slower than the default fastcore backend.
    n_cores :       int, optional
                    Max number of cores to use for nblasting. Default is
                    half the available cores.
    precision :     int [16, 32, 64] | str [e.g. "float64"] | np.dtype
                    Precision for scores. Defaults to 64 bit (double) floats.
                    This is useful to reduce the memory footprint for very large
                    matrices. In real-world scenarios 32 bit (single)- and
                    depending on the purpose even 16 bit (half) - are typically
                    sufficient.
    progress :      bool
                    Whether to show progress bars. This may cause some overhead,
                    so switch off if you don't really need it.
    backend :       str, optional
                    Which NBLAST backend to use. `None` (default) uses
                    `navis.config.default_nblast_backend`, which is "fastcore"
                    (the Rust implementation) unless you change it. The
                    alternative is "builtin", the much slower pure-Python
                    reference implementation and the only one that supports
                    `approx_nn=True`, `smat=None`, `smat="v1"` and custom
                    scoring functions.
                    "auto" picks the fastest backend that supports the request.
    smat_kwargs:    Dictionary with additional parameters passed to scoring
                    functions.

    Returns
    -------
    scores :        pandas.DataFrame
                    Matrix with NBLAST scores. Rows are query neurons, columns
                    are targets. The order is the same as in `query`/`target`
                    and the labels are based on the neurons' `.id` property.

    References
    ----------
    Costa M, Manton JD, Ostrovsky AD, Prohaska S, Jefferis GS. NBLAST: Rapid,
    Sensitive Comparison of Neuronal Structure and Construction of Neuron
    Family Databases. Neuron. 2016 Jul 20;91(2):293-311.
    doi: 10.1016/j.neuron.2016.06.012.

    Examples
    --------
    >>> import navis
    >>> nl = navis.example_neurons(n=5)
    >>> print(nl.units)
    [8 8 8 8 8] nanometer
    >>> # Convert to microns
    >>> nl_um = nl * (8 / 1000)
    >>> # Convert to dotprops
    >>> dps = navis.make_dotprops(nl_um)
    >>> # Run the nblast
    >>> scores = navis.nblast(dps[:3], dps[3:])

    See Also
    --------
    [`navis.nblast_allbyall`][]
                NBLAST neurons against each other.
    [`navis.nblast_smart`][]
                A smart(er) NBLAST suited for very large NBLAST.
    [`navis.synblast`][]
                A synapse-based variant of NBLAST.

    """
    utils.eval_param(scores, name='scores', allowed_values=ALLOWED_SCORES)

    if isinstance(target, type(None)):
        target = query

    # Make sure we're working on NeuronLists
    query_dps = NeuronList(query)
    target_dps = NeuronList(target)

    n_cores = n_cores or default_n_workers()
    # Normalised once here for every backend (fastcore draws its bars in Rust)
    progress = progress and not config.pbar_hide
    precision = parse_precision(precision)

    # Run NBLAST preflight checks
    nblast_preflight(query_dps, target_dps, n_cores,
                     req_unique_ids=True,
                     req_microns=isinstance(smat, str) and smat == 'auto')

    # Select the backend that will run this NBLAST
    # `max_dist` may be given as a unit string, e.g. "5 microns"
    max_dist = resolve_max_dist(query_dps, max_dist)

    be = resolve_backend("nblast",
                         backend or config.default_nblast_backend,
                         scores=scores, approx_nn=approx_nn, smat=smat)

    return be.nblast(query_dps, target_dps,
                     scores=scores,
                     normalized=normalized,
                     use_alpha=use_alpha,
                     smat=smat,
                     max_dist=max_dist,
                     approx_nn=approx_nn,
                     precision=precision,
                     n_cores=n_cores,
                     progress=progress,
                     smat_kwargs=smat_kwargs)


def _check_signature_grid(query, target, voxel, n_dirs):
    """Refuse a signature grid that could not be allocated.

    `nblast_knn`'s first stage bins every point into a voxel grid spanning the
    query and target clouds; the candidate search then walks a *dense* feature
    -> neuron index over it. That index is allocated from the grid's shape
    rather than from the voxels that are actually occupied, so what it costs is
    set by the neurons' extent and not by their size - and `voxel` is an edge
    length in whatever units the points are in. The same neurons in nanometres
    instead of microns therefore imply a grid 1000x finer per axis, i.e. 1e9
    times the cells.

    Getting that wrong is not a slow run but a dead interpreter: the index is
    one contiguous block, and a failed allocation in Rust aborts the process -
    no `MemoryError`, no traceback, just SIGABRT. Hence the check up-front,
    against the same limit that guards navis' own dense grids.
    """
    if not voxel > 0:
        raise ValueError(f'`voxel` must be a positive edge length, got {voxel}')

    clouds = [n.points for n in query]
    if target is not None:
        clouds += [n.points for n in target]
    clouds = [p for p in clouds if len(p)]
    if not clouds:
        return

    lo = np.min([p.min(axis=0) for p in clouds], axis=0)
    hi = np.max([p.max(axis=0) for p in clouds], axis=0)

    # A NaN or infinite coordinate makes the extent unmeasurable rather than
    # large. Leave those to fastcore, which drops non-finite points out of the
    # bounding box, instead of guessing at a grid size here.
    if not np.isfinite(hi - lo).all():
        return

    # Mirrors fastcore's `SigGrid::spanning`: a voxel of margin below the
    # lowest point and above the highest, plus two cells of slack per axis.
    dims = [math.ceil(span / voxel) + 4 for span in (hi - lo)]

    # One `usize` per (voxel, direction bin). fastcore briefly holds two such
    # arrays at once, so the effective ceiling is conservative by 2x.
    utils.check_grid_size(
        dims + [max(int(n_dirs), 1)],
        dtype=np.int64,
        hint=(f'`nblast_knn` bins points into {voxel}-unit voxels (x{n_dirs} '
              'tangent-direction bins), so this usually means the neurons are '
              'not in microns - convert them (e.g. `nl / 1000` for nanometres) '
              'or raise `voxel` to match the units they are in.'))


@_deprecated.renamed_kwargs(limit_dist="max_dist")
def nblast_knn(query: Union[Dotprops, NeuronList],
               target: Optional[Union[Dotprops, NeuronList]] = None,
               k: int = 20,
               scores: Union[Literal['forward'], Literal['mean'],
                             Literal['min'], Literal['max']] = 'mean',
               n_candidates: int = 200,
               format: Union[Literal['long'], Literal['wide'],
                             Literal['arrays']] = 'long',
               normalized: bool = True,
               use_alpha: bool = False,
               smat: Optional[Union[str, pd.DataFrame]] = 'auto',
               max_dist: Optional[Union[Literal['auto'], int, float]] = None,
               precision: Union[int, str, np.dtype] = 64,
               n_cores: Optional[int] = None,
               progress: bool = True,
               backend: Optional[str] = None,
               voxel: float = 20.0,
               n_dirs: int = 3,
               splat: bool = True,
               smat_kwargs: Optional[Dict] = dict()):
    """Find the `k` nearest neighbours of each neuron, without the full matrix.

    An all-by-all NBLAST is the wrong shape for a k-nearest-neighbour question
    at scale: 164k neurons is 2.7e10 pairs and a 107 GB score matrix, when all
    that is wanted from it is a 26 MB k-NN graph (typically to feed a UMAP
    embedding). This computes that graph directly, in three stages:

    1. each neuron is reduced to a coarse voxel-occupancy signature;
    2. the `n_candidates` most similar neurons per row are shortlisted from
       those signatures;
    3. the *exact* NBLAST score is computed for the shortlisted pairs only.

    Every returned score is therefore an exact NBLAST score - only *which*
    neurons get shortlisted is approximate. Measured on 163,976 neurons,
    recall@20 is 0.990 at the default `n_candidates`, having scored 0.16% of
    pairs.

    !!! important
        Unlike the other NBLAST functions this one has no built-in Python
        implementation - it is provided only by the `fastcore` backend.

    Parameters
    ----------
    query :         Dotprops | NeuronList
                    Query neuron(s) to find neighbours for.
    target :        Dotprops | NeuronList, optional
                    If given, neighbours are searched among these instead of
                    among `query` itself. Note the difference this makes: with
                    `target=None` (default) each neuron is excluded from its own
                    neighbour list, whereas with an explicit `target` nothing is
                    excluded and a neuron present in both sets will match itself
                    at a score of 1. The candidate shortlist is also slightly
                    less generous in this mode - consider raising
                    `n_candidates` by ~40% to get comparable recall.
    k :             int
                    Number of neighbours to return per query neuron.
    scores :        'mean' | 'forward' | 'min' | 'max'
                    How to combine the forward and reverse score of each pair.
                    Note this happens *before* the top-`k` cut, which is why it
                    matters more here than for a full score matrix: with a
                    matrix you can symmetrise afterwards against the transpose,
                    but once only `k` neighbours per row are kept the transpose
                    is gone. Hence the default is `'mean'` rather than
                    `'forward'` as elsewhere in navis. `'both'` is not
                    available.
    n_candidates :  int
                    Size of the per-neuron shortlist, and the one knob trading
                    recall against runtime. Measured recall@20 on 163,976 real
                    neurons: 0.911 at 50, 0.969 at 100, 0.990 at 200, 0.996 at
                    400. The budget required for a given recall grows only about
                    logarithmically with the number of neurons.
    format :        'long' | 'wide' | 'arrays'
                    Shape of the returned data - see `Returns`.
    normalized :    bool
                    Whether to return normalized NBLAST scores.
    use_alpha :     bool
                    Whether to weight NBLAST scores by the "alpha" (local
                    backbone-ness) of the query neuron's points.
    smat :          str | pd.DataFrame | Lookup2d
                    Scoring matrix. Defaults to the FCWB matrix ("auto"), which
                    expects neurons in microns. Callables and `"v1"` are not
                    supported here.
    max_dist :      float | "auto" | None
                    Distance at which to stop the nearest-neighbour search.
    precision :     int [16, 32, 64] | str | np.dtype
                    Precision for the returned scores.
    n_cores :       int
                    Number of threads to use. Unlike the other NBLAST
                    functions, this always runs on this machine and ignores a
                    cluster set via `navis.set_parallel_backend`.
    progress :      bool
                    Whether to show a progress bar.
    backend :       str, optional
                    Which NBLAST backend to use. Only "fastcore" implements this
                    operation, so this really only exists for symmetry with the
                    other NBLAST functions.
    voxel :         float
                    Edge length of the signature voxels used for the shortlist,
                    in the units of the neurons (microns for the FCWB matrix).
                    10-20 measure equivalently. Neurons in smaller units imply a
                    proportionally finer - and much larger - grid; if it would
                    exceed `navis.config.max_grid_size` this raises a
                    `MemoryError` rather than letting the allocation fail.
    n_dirs :        int
                    Number of tangent-direction bins for the signature. Use 1 to
                    disable them.
    splat :         bool
                    Whether to trilinearly spread each point over its 8
                    surrounding voxels when building the signature. Worth about
                    0.05 recall@20.
    smat_kwargs :   dict
                    Additional parameters passed to scoring functions.

    Returns
    -------
    pandas.DataFrame
                    For `format='long'` (default) a tidy frame with one row per
                    match and columns `query`, `target`, `score` and `rank`
                    (1 = best). Neurons with fewer than `k` candidates simply
                    contribute fewer rows.

                    For `format='wide'` the layout
                    [`navis.nbl.extract_matches`][navis.nbl.extract_matches]
                    produces: an `id` column plus `match_1`/`score_1` ...
                    `match_k`/`score_k`, padded with `None`/`NaN`.
    (idx, scores) : (np.ndarray, np.ndarray)
                    For `format='arrays'`, two `(n_query, k)` arrays: integer
                    *positions* into `target` (or into `query` if `target` is
                    `None`) and the matching scores, descending. Short rows are
                    padded with `-1`/`-inf`. This is the form
                    [UMAP](https://umap-learn.readthedocs.io) wants - pass
                    `precomputed_knn=(idx, 1 - scores)`.

    References
    ----------
    Costa M, Manton JD, Ostrovsky AD, Prohaska S, Jefferis GS. NBLAST: Rapid,
    Sensitive Comparison of Neuronal Structure and Construction of Neuron
    Family Databases. Neuron. 2016 Jul 20;91(2):293-311.
    doi: 10.1016/j.neuron.2016.06.012.

    Examples
    --------
    >>> import navis
    >>> nl = navis.example_neurons(n=5)
    >>> # Convert to microns and then to dotprops
    >>> dps = navis.make_dotprops(nl * (8 / 1000))
    >>> knn = navis.nblast_knn(dps, k=2, progress=False)     # doctest: +SKIP
    >>> knn.columns.tolist()                                 # doctest: +SKIP
    ['query', 'target', 'score', 'rank']

    Feed a UMAP embedding:

    >>> idx, scores = navis.nblast_knn(dps, k=20,
    ...                                format='arrays')      # doctest: +SKIP
    >>> import umap                                          # doctest: +SKIP
    >>> emb = umap.UMAP(precomputed_knn=(idx, 1 - scores)).fit(...)  # doctest: +SKIP

    See Also
    --------
    [`navis.nblast_allbyall`][]
                Computes the full score matrix - use when you can afford it and
                want exact neighbours.
    [`navis.nblast_smart`][]
                Also prunes the pairs it scores, but returns a (sparse) full
                matrix rather than a k-NN graph.
    [`navis.nbl.extract_matches`][]
                Pulls top matches out of an existing score matrix.

    """
    utils.eval_param(scores, name='scores',
                     allowed_values=('forward', 'mean', 'min', 'max', None))
    utils.eval_param(format, name='format',
                     allowed_values=('long', 'wide', 'arrays'))

    if not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f'`k` must be a positive integer, got {k}')

    # N.B. unlike in `nblast` we must NOT default `target` to `query`: passing
    # the same set twice is a different (and here unwanted) operation - it stops
    # fastcore excluding each neuron from its own neighbour list.
    query_dps = NeuronList(query)
    target_dps = NeuronList(target) if target is not None else None

    n_cores = n_cores or default_n_workers()
    # Normalised once here for every backend (fastcore draws its bars in Rust)
    progress = progress and not config.pbar_hide
    precision = parse_precision(precision)

    nblast_preflight(query_dps,
                     target_dps if target_dps is not None else query_dps,
                     n_cores,
                     req_unique_ids=True,
                     req_microns=isinstance(smat, str) and smat == 'auto')
    # `max_dist` may be given as a unit string, e.g. "5 microns"
    max_dist = resolve_max_dist(query_dps, max_dist)

    _check_signature_grid(query_dps, target_dps, voxel, n_dirs)

    # Select the backend. Note we default to "auto" rather than to
    # `config.default_nblast_backend`: a user may have set the latter to
    # "builtin", which has no k-NN implementation at all,
    # so honouring it would make the plain `navis.nblast_knn(x)` call fail.
    be = resolve_backend("nblast_knn",
                         backend or "auto",
                         scores=scores, smat=smat)

    return be.nblast_knn(query_dps, target_dps,
                         k=k,
                         scores=scores,
                         n_candidates=n_candidates,
                         format=format,
                         normalized=normalized,
                         use_alpha=use_alpha,
                         smat=smat,
                         max_dist=max_dist,
                         precision=precision,
                         n_cores=n_cores,
                         progress=progress,
                         voxel=voxel,
                         n_dirs=n_dirs,
                         splat=splat,
                         smat_kwargs=smat_kwargs)


@_deprecated.renamed_kwargs(limit_dist="max_dist")
def nblast_allbyall(x: NeuronList,
                    normalized: bool = True,
                    use_alpha: bool = False,
                    smat: Optional[Union[str, pd.DataFrame, Callable]] = 'auto',
                    max_dist: Optional[Union[Literal['auto'], int, float]] = None,
                    approx_nn: bool = False,
                    precision: Union[int, str, np.dtype] = 64,
                    n_cores: Optional[int] = None,
                    progress: bool = True,
                    backend: Optional[str] = None,
                    smat_kwargs: Optional[Dict] = dict()) -> pd.DataFrame:
    """All-by-all NBLAST of inputs neurons.

    With the default fastcore backend this is no faster than
    `nblast(query=x, target=x)`, which spots that query and target are the
    very same neuron objects (copies don't count). With `backend="builtin"`
    it is.

    Parameters
    ----------
    x :             Dotprops | NeuronList
                    Neuron(s) to NBLAST against each other. Neurons should
                    be in microns as NBLAST is optimized for that and have
                    similar sampling resolutions.
    n_cores :       int, optional
                    Max number of cores to use for nblasting. Default is
                    half the available cores.
    use_alpha :     bool, optional
                    Emphasizes neurons' straight parts (backbone) over parts
                    that have lots of branches.
    normalized :    bool, optional
                    Whether to return normalized NBLAST scores.
    smat :          str | pd.DataFrame | Callable, optional
                    Score matrix/function:
                     - If `smat='auto'` (default), will use scoring matrices
                       based on flycircuit data. Same behaviour as in R's
                       nat.nblast implementation.
                     - For `smat='v1'`, uses the analytic formulation of the
                       NBLAST scoring from Kohl et. al (2013). You can adjust
                       parameter `sigma_scaling` (default to 10) using `smat_kwargs`.
                     - For `smat=None` the scores will be generated as the product
                       of the distances and the dotproduct of the vectors of
                       nearest-neighbor pairs.
                     - If function, must consume distance and dot products as
                       first and second argument, respectively and return float.
    max_dist :      float | "auto" | None
                    Sets the max distance for the nearest neighbor search
                    (`distance_upper_bound`). Typically this should be the
                    highest distance considered by the scoring function. If
                    "auto", will extract that value from the scoring matrix.
                    While this can give a ~2X speed up, it will introduce slight
                    inaccuracies because we won't have a vector component for
                    points without a nearest neighbour within the distance
                    limits. The impact depends on the scoring function but with
                    the default FCWB `smat`, this is typically limited to the
                    third decimal (0.0086 +/- 0.0027 for an all-by-all of 1k
                    neurons).
    approx_nn :     bool
                    If True, will use approximate nearest neighbors. This gives
                    a >2X speed up but also produces only approximate scores.
                    Impact depends on the use case - testing highly recommended!
                    Only supported by `backend="builtin"`, which is itself
                    much slower than the default fastcore backend.
    precision :     int [16, 32, 64] | str [e.g. "float64"] | np.dtype
                    Precision for scores. Defaults to 64 bit (double) floats.
                    This is useful to reduce the memory footprint for very large
                    matrices. In real-world scenarios 32 bit (single)- and
                    depending on the purpose even 16 bit (half) - are typically
                    sufficient.
    progress :      bool
                    Whether to show progress bars. This cause may some overhead,
                    so switch off if you don't really need it.
    backend :       str, optional
                    Which NBLAST backend to use. `None` (default) uses
                    `navis.config.default_nblast_backend`, which is "fastcore"
                    (the Rust implementation) unless you change it. The
                    alternative is "builtin", the much slower pure-Python
                    reference implementation and the only one that supports
                    `approx_nn=True`, `smat=None`, `smat="v1"` and custom
                    scoring functions.
                    "auto" picks the fastest backend that supports the request.
    smat_kwargs:    Dictionary with additional parameters passed to scoring
                    functions.

    Returns
    -------
    scores :        pandas.DataFrame
                    Matrix with NBLAST scores. Rows are query neurons, columns
                    are targets. The order is the same as in `x`
                    and the labels are based on the neurons' `.id` property.

    References
    ----------
    Costa M, Manton JD, Ostrovsky AD, Prohaska S, Jefferis GS. NBLAST: Rapid,
    Sensitive Comparison of Neuronal Structure and Construction of Neuron
    Family Databases. Neuron. 2016 Jul 20;91(2):293-311.
    doi: 10.1016/j.neuron.2016.06.012.

    Examples
    --------
    >>> import navis
    >>> nl = navis.example_neurons(n=5)
    >>> print(nl.units)
    [8 8 8 8 8] nanometer
    >>> # Convert to microns
    >>> nl_um = nl * (8 / 1000)
    >>> # Make dotprops
    >>> dps = navis.make_dotprops(nl_um)
    >>> # Run the nblast
    >>> scores = navis.nblast_allbyall(dps)

    See Also
    --------
    [`navis.nblast`][]
                For generic query -> target nblasts.

    """
    # Make sure we're working on NeuronLists
    dps = NeuronList(x)

    # Run NBLAST preflight checks
    n_cores = n_cores or default_n_workers()
    # Normalised once here for every backend (fastcore draws its bars in Rust)
    progress = progress and not config.pbar_hide
    precision = parse_precision(precision)

    # Note that we are passing the same dotprops twice to avoid having to
    # change the function's signature. Should have little to no overhead.
    nblast_preflight(dps, dps, n_cores,
                     req_unique_ids=True,
                     req_microns=isinstance(smat, str) and smat == 'auto')
    # `max_dist` may be given as a unit string, e.g. "5 microns"
    max_dist = resolve_max_dist(dps, max_dist)

    # Select the backend that will run this NBLAST
    be = resolve_backend("nblast_allbyall",
                         backend or config.default_nblast_backend,
                         approx_nn=approx_nn, smat=smat)

    return be.nblast_allbyall(dps,
                              normalized=normalized,
                              use_alpha=use_alpha,
                              smat=smat,
                              max_dist=max_dist,
                              approx_nn=approx_nn,
                              precision=precision,
                              n_cores=n_cores,
                              progress=progress,
                              smat_kwargs=smat_kwargs)


def test_single_query_time(q, t, it=100):
    """Test average time of a single NBLAST query."""
    # Get a median-sized query and target
    q_ix = np.argsort(q.n_points)[len(q)//2]
    t_ix = np.argsort(t.n_points)[len(t)//2]

    # Run a quick single query benchmark
    timings = []
    for i in range(it):  # Run N tests
        s = time.time()
        _ = t[t_ix].dist_dots(q[q_ix])  # Dist dot (ignore scoring / normalizing)
        timings.append(time.time() - s)
    return np.mean(timings)  # seconds per medium sized query


def estimate_target_blocks(q, t, T=10):
    """Estimate a block count such that each block takes about `T` seconds.

    Times a single query and extrapolates to how many blocks the query x target
    matrix should be split into for each to run for ~`T` seconds. The result
    feeds `partition_grid` as its `target_blocks`.

    Parameters
    ----------
    q,t :       NeuronList of Dotprops
                Query and targets, respectively.
    T :         int
                Time (in seconds) to aim for per block.

    Returns
    -------
    int
                Target number of blocks.

    """
    # Test a single query
    time_per_query = test_single_query_time(q, t)

    # Number of queries per job such that each job runs in `T` second
    queries_per_batch = T / time_per_query

    # Number of neurons per batch
    neurons_per_batch  = max(1, int(np.sqrt(queries_per_batch)))

    n_rows = max(1, len(q) // neurons_per_batch)
    n_cols = max(1, len(t) // neurons_per_batch)

    return n_rows * n_cols


def partition_grid(n_cores, nq, nt, target_blocks, min_per_core=MIN_BLOCKS_PER_CORE):
    """Pick a balanced (n_rows, n_cols) grid for the query x target matrix.

    The grid is chosen so that work spreads across `n_cores` workers without
    leaving cores idle and without shipping more neuron data than necessary:

    - **No idle cores.** The block count is rounded to a whole multiple of
      `n_cores` (so every wave uses all cores) and floored at
      ``min_per_core * n_cores`` blocks. The floor gives the pool spare work to
      hide stragglers - neurons vary in size, so equal block *counts* don't
      mean equal block *times*, and one block per core would leave the rest
      idle whenever a block runs long. Both bounds are capped at ``nq * nt`` -
      we can't make more blocks than there are query/target pairs.
    - **Minimal data.** Among grids of the chosen size we pick the one that
      ships the least neuron data. Each block pickles its slice of queries and
      targets to a spawned process; a query slice is re-sent once per column
      and a target slice once per row, so the data shipped is
      ``n_cols * nq + n_rows * nt``.

    Parameters
    ----------
    n_cores :       int
                    Number of worker processes the blocks will run on.
    nq, nt :        int
                    Number of queries and targets, respectively.
    target_blocks : int
                    Desired number of blocks (e.g. derived from a per-block
                    runtime target). Raised to the floor and rounded up to a
                    whole multiple of `n_cores`.
    min_per_core :  int
                    Minimum number of blocks to create per core.

    Returns
    -------
    n_rows, n_cols

    """
    nq, nt = int(nq), int(nt)
    max_blocks = nq * nt
    if max_blocks <= 1 or n_cores <= 1:
        return 1, 1

    # Desired block count: at least `min_per_core` per core, at most one block
    # per query/target pair.
    lo = min(max_blocks, max(1, min_per_core) * n_cores)
    want = min(max_blocks, max(int(round(target_blocks)), lo))

    best_key = best_grid = None
    for n_rows in range(1, min(nq, want) + 1):
        # Fewest columns that reach `want` blocks with this many rows. n_rows
        # never exceeds `want`, so the ceil-division is always >= 1.
        n_cols = min(nt, -(-want // n_rows))  # -(-a // b) == ceil(a / b)
        n_blocks = n_rows * n_cols
        # Don't accept a grid that would idle cores - unless we've simply run
        # out of pairs to split (n_blocks == max_blocks).
        if n_blocks < lo and n_blocks < max_blocks:
            continue
        # Prefer complete waves, then least data shipped (n_cols * nq + n_rows *
        # nt), then closest to `want`.
        key = (n_blocks % n_cores != 0, n_cols * nq + n_rows * nt,
               abs(n_blocks - want))
        if best_key is None or key < best_key:
            best_key, best_grid = key, (n_rows, n_cols)

    # `best_grid` is always set: n_rows == min(nq, want) yields n_blocks >= want
    # (or == max_blocks), which passes the filter.
    return best_grid


def find_optimal_partition(n_cores, q, t):
    """Find a balanced (n_rows, n_cols) grid using the minimal number of blocks.

    Thin wrapper around [`partition_grid`][navis.nbl.nblast_funcs.partition_grid]
    for callers that only have the query and target NeuronLists at hand. Passes
    no meaningful block target, so the grid lands on `partition_grid`'s
    `min_per_core` floor - the smallest partition that still keeps every core
    busy.

    Parameters
    ----------
    n_cores :   int
                Number of available cores.
    q,t :       NeuronList of Dotprops
                Query and targets, respectively.

    Returns
    -------
    n_rows, n_cols

    """
    return partition_grid(n_cores, len(q), len(t), target_blocks=0)


def force_dotprops(x, k, resample, progress=False):
    """Force data into Dotprops."""
    if isinstance(x, (NeuronList, list)):
        dp = [force_dotprops(n, k, resample) for n in config.tqdm(x,
                                                                  desc='Dotprops',
                                                                  disable=not progress,
                                                                  leave=False)]
        return NeuronList(dp)

    # Try converting non-Dotprops
    if not isinstance(x, Dotprops):
        return make_dotprops(x, k=k, resample=resample)

    # Return Dotprops
    return x


def check_microns(x):
    """Check if neuron data is in microns.

    Returns either [True, None (=unclear), False]
    """
    microns = [config.ureg.Unit('microns'),
               config.ureg.Unit('um'),
               config.ureg.Unit('micrometer'),
               config.ureg.Unit('dimensionless')]
    if not isinstance(x, NeuronList):
        x = NeuronList(x)

    # For very large NeuronLists converting the unit string to pint units is
    # the time consuming step. Here we will first reduce to unique units:
    unit_str = []
    for n in x:
        if isinstance(n._unit_str, str):
            unit_str.append(n._unit_str)
        else:
            unit_str += list(n._unit_str)
    unit_str = np.unique(unit_str)

    any_not_microns = False
    all_units = True
    for u in unit_str:
        # If not a unit (i.e. `None`)
        if not u:
            all_units = False
            continue

        # Convert to proper unit
        u = config.ureg(u).to_compact().units

        if u not in microns:
            any_not_microns = True

    if any_not_microns:
        return False
    elif all_units:
        return True
    return None


def align_dtypes(*x, downcast=False, inplace=True):
    """Align data types of dotprops.

    Parameters
    ----------
    *x :        Dotprops | NeuronLists thereof
    downcast :  bool
                If True, will downcast all points to the lowest precision
                dtype.
    inplace :   bool
                If True, will modify the original neuron objects. If False, will
                make a copy before changing dtypes.

    Returns
    -------
    *x
                Input data with aligned dtypes.

    """
    dtypes = get_dtypes(x)

    if len(dtypes) == 1:
        return x

    if not inplace:
        for i in range(x):
            x[i] = x[i].copy()

    if downcast:
        target = lowest_type(*x)
    else:
        target = np.result_type(*dtypes)

    for n in x:
        if isinstance(n, NeuronList):
            for i in range(len(n)):
                n[i].points = n[i].points.astype(target, copy=False)
        elif isinstance(n, Dotprops):
            n.points = n.points.astype(target, copy=False)
        else:
            raise TypeError(f'Unable to process "{type(n)}"')

    return x


def get_dtypes(*x):
    """Collect data types of dotprops points."""
    dtypes = set()
    for n in x:
        if isinstance(n, NeuronList):
            dtypes = dtypes | get_dtypes(n)
        elif isinstance(n, Dotprops):
            dtypes.add(n.points.dtype)
        else:
            raise TypeError(f'Unable to process "{type(n)}"')
    return dtypes


def lowest_type(*x):
    """Find the lowest data type."""
    dtypes = get_dtypes(x)

    if len(dtypes) == 1:
        return dtypes[0]

    lowest = dtypes[0]
    for dt in dtypes[1:]:
        lowest = demote_types(lowest, dt)

    return lowest


def demote_types(a, b):
    """Determine the lower of two dtypes."""
    if isinstance(a, np.ndarray):
        a = a.dtype
    if isinstance(b, np.ndarray):
        b = b.dtype

    # No change is same
    if a == b:
        return a

    # First, get the "higher" type
    higher = np.promote_types(a, b)
    # Now get the one that's not higher
    if a != higher:
        return a
    return b


def sim_to_dist(x):
    """Convert similarity scores to distances.

    Parameters
    ----------
    x :     (M, M) np.ndarray | pandas.DataFrame
            Similarity score matrix to invert.

    Returns
    -------
    distances

    """
    if not isinstance(x, (np.ndarray, pd.DataFrame)):
        raise TypeError(f'Expected numpy array or pandas DataFrame, got "{type(x)}"')

    if isinstance(x, pd.DataFrame):
        mx = x.values.max()
    else:
        mx = x.max()

    return (x - mx) * -1


def resolve_max_dist(x, max_dist):
    """Let `max_dist` be given as a unit string, e.g. `"5 microns"`.

    `"auto"` and `None` are the two non-numeric values NBLAST understands in
    their own right and pass through untouched; anything else that is a string
    is read against the neurons' `.units`.
    """
    if not isinstance(max_dist, str) or max_dist == "auto":
        return max_dist

    return float(NeuronList(x)[0].map_units(max_dist, on_error="raise"))


def nblast_preflight(query, target, n_cores, batch_size=None,
                     req_unique_ids=False, req_dotprops=True, req_points=True,
                     req_microns=True):
    """Run preflight checks for NBLAST."""
    if req_dotprops:
        if query.types != (Dotprops, ):
            raise TypeError(f'`query` must be Dotprop(s), got "{query.types}". '
                            'Use `navis.make_dotprops` to convert neurons.')

        if target.types != (Dotprops, ):
            raise TypeError(f'`target` must be Dotprop(s), got "{target.types}". '
                            'Use `navis.make_dotprops` to convert neurons.')

        if req_points:
            no_points = query.n_points == 0
            if any(no_points):
                raise ValueError('Some query dotprops appear to have no points: '
                                 f'{query.id[no_points]}')
            no_points = target.n_points == 0
            if any(no_points):
                raise ValueError('Some target dotprops appear to have no points: '
                                 f'{target.id[no_points]}')

    if req_unique_ids:
        # At the moment, neurons need to have a unique ID for things to work
        if query.is_degenerated:
            raise ValueError('Queries have non-unique IDs.')
        if target.is_degenerated:
            raise ValueError('Targets have non-unique IDs.')

    # Check if query or targets are in microns
    # Note this test can return `None` if it can't be determined
    if req_microns:
        if check_microns(query) is False:
            logger.warning('NBLAST is optimized for data in microns and it looks '
                           'like your queries may not be in microns.')
        if check_microns(target) is False:
            logger.warning('NBLAST is optimized for data in microns and it looks '
                           'like your targets may not be in microns.')

    if not isinstance(n_cores, numbers.Number) or n_cores < 1:
        raise TypeError('`n_cores` must be an integer > 0')

    n_cores = int(n_cores)
    if n_cores > cpu_count():
        logger.warning('`n_cores` should not larger than the number of '
                       'available cores')

    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError('`batch_size` must be >= 1 or `None`.')


def eval_max_dist(x):
    """Evaluate `max_dist` parameter."""
    if x == 'auto':
        return
    if isinstance(x, type(None)):
        return
    if isinstance(x, numbers.Number):
        return

    raise ValueError(f'`max_dist` must be None, "auto" or float, got {x}' )
