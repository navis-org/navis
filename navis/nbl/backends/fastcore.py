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

"""NBLAST backend backed by ``navis-fastcore`` (Rust) - the default.

``navis-fastcore`` reimplements classic NBLAST in Rust. It accepts navis
``Dotprops`` directly (they expose ``.points``/``.vect``/``.alpha``) and a navis
``Lookup2d`` as the scoring matrix, does its own threading, and returns a plain
numpy array which we wrap back into a labeled DataFrame.

It does not support ``approx_nn`` or arbitrary/callable/analytic (``'v1'``)
scoring matrices - those need the built-in reference backend.

The public NBLAST functions hand every backend an already-parsed ``precision``
(a numpy dtype) and a ``progress`` that already honours ``config.pbar_hide``.

``nblast_knn`` is *exclusive* to this backend - there is no built-in
implementation to fall back on.
"""

import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from ... import config, utils
from ..base import SMART_DOWNSAMPLE, parse_precision, select_targets
from .base import NblastBackend
from .blocks import (BlockwiseMixin, _cells, _is_remote, _scores_frame,
                     _span)

logger = config.get_logger(__name__)

#: Single-threaded seconds of work to aim for per block when an NBLAST is sent
#: to a cluster. Each block then runs with all of its worker's cores, so the
#: wall time per block is this divided by that worker's core count. Blocks are
#: deliberately much bigger than the built-in backend's: a cluster job has real
#: overhead, and fastcore gets no faster from being cut finer.
BLOCK_SECONDS = 60 * 30


def _to_dotprops(dps, use_alpha, step=1):
    """Turn Dotprops into fastcore's lightweight `Dotprop`s for shipping.

    Keeps every `step`-th point, like `Dotprops.downsample(step)` - which
    leaves neurons with no more than `step` points alone.
    """
    out = []
    for n in dps:
        sl = slice(None, None, step if len(n.points) > step else 1)
        alpha = None
        if use_alpha and getattr(n, 'alpha', None) is not None:
            alpha = n.alpha[sl]
        out.append(utils.fastcore.Dotprop(n.points[sl], n.vect[sl], alpha))
    return out


def _both(query, target, kw, query_ids, target_ids):
    """``scores='both'``: the forward and the reverse score, one row each.

    The reverse score of a (query, target) pair is the target NBLASTed against
    the query, normalised by the target's self-hit. `kw` must have
    ``symmetry=None``.
    """
    fc = utils.fastcore
    fwd = np.asarray(fc.nblast(query, target, **kw))
    M = np.empty((2 * fwd.shape[0], fwd.shape[1]), dtype=fwd.dtype)
    M[0::2] = fwd
    del fwd
    M[1::2] = np.asarray(fc.nblast(target, query, **kw)).T
    return _scores_frame(M, query_ids, target_ids, 'both')


def _same(query, target):
    """Whether `target` holds the very same neurons as `query`, in order.

    Then every pair's reverse score is another pair's forward score, and
    NBLASTing one direction is enough.
    """
    return query is target or (len(query) == len(target)
                               and all(a is b for a, b in zip(query, target)))


def _mean(a, b):
    c = a + b
    c /= 2
    return c


_COMBINE = {'mean': _mean, 'min': np.minimum, 'max': np.maximum}


def _symmetrize(M, how, chunk=512):
    """Combine square `M` with its transpose (``'mean'``/``'min'``/``'max'``).

    In place and a chunk at a time, so it needs no second matrix. Computed
    in `M`'s own dtype, which for float32 and float64 gives the same bits as
    fastcore's `symmetry`. A float16 'mean' would not - fastcore averages
    before rounding to float16 - so `_self_scores` works in float32 for that.
    """
    op = _COMBINE[how]
    for i in range(0, len(M), chunk):
        for j in range(i, len(M), chunk):
            c = op(M[i:i + chunk, j:j + chunk], M[j:j + chunk, i:i + chunk].T)
            M[i:i + chunk, j:j + chunk] = c
            if j != i:
                M[j:j + chunk, i:i + chunk] = c.T
    return M


def _against_itself(F, scores):
    """Turn the forward scores of x against itself into `scores`.

    The reverse score of (i, j) is the forward score of (j, i), i.e. the
    reverse matrix is just the transpose of the forward one.
    """
    if scores == 'both':
        M = np.empty((2 * len(F), len(F)), dtype=F.dtype)
        M[0::2] = F
        # From `F`, not from `M[0::2]`: numpy would copy an overlapping source
        M[1::2] = F.T
        return M
    if scores in _COMBINE:
        return _symmetrize(F, scores)
    return F


@dataclass
class _Job:
    """One block of a distributed fastcore NBLAST.

    `op` is a fastcore function name ("nblast", "nblast_allbyall",
    "nblast_pairs", "synblast") or "both". `query`/`target` hold just this
    block's neurons (`target` is unused by "nblast_allbyall"); `queries_ix`/
    `targets_ix` are their rows/columns in the full matrix. `pairs` is only
    used by "nblast_pairs", the IDs by everything else.
    """

    op: str
    query: list
    target: list
    kwargs: dict
    queries_ix: np.ndarray
    targets_ix: np.ndarray
    query_ids: Any = None
    target_ids: Any = None
    pairs: Optional[np.ndarray] = None


def _worker_cores():
    """Threads this block may use.

    A cluster worker's budget is whatever its scheduler allocated, not a slice
    of the machine that sent the work. A dask worker knows its share (a
    `LocalCluster` splits the machine between its workers) and runs up to that
    many tasks at once, so each block gets the share left over by the blocks
    running next to it. Anything else - a SLURM array task, say - runs one
    block at a time and gets the cores its process may run on.
    """
    try:
        from distributed import get_worker
        state = get_worker().state
    except Exception:
        return None
    return max(1, state.nthreads // max(1, len(state.executing)))


def _run_job(job, n_cores=None, progress=False):
    """Run one block - in a worker, or right here (then with `n_cores`)."""
    kw = dict(job.kwargs, progress=progress,
              n_cores=_worker_cores() if n_cores is None else n_cores)
    if job.op == 'both':
        return _both(job.query, job.target, kw, job.query_ids, job.target_ids)
    if job.op == 'nblast_pairs':
        return utils.fastcore.nblast_pairs(job.query, job.target, job.pairs,
                                           **kw)
    if job.op == 'nblast_allbyall':
        M = utils.fastcore.nblast_allbyall(job.query, **kw)
    else:
        M = getattr(utils.fastcore, job.op)(job.query, job.target, **kw)
    return _scores_frame(M, job.query_ids, job.target_ids)


def _sample(x, m):
    """Up to `m` neurons around the median size of `x`."""
    sizes = [len(n.points) if hasattr(n, 'points') else len(n) for n in x]
    order = np.argsort(sizes)
    start = max(0, len(x) // 2 - m // 2)
    return [x[i] for i in order[start:start + m]]


def _timed(run, *args):
    start = time.perf_counter()
    run(*args)
    return time.perf_counter() - start


def _block_cost(run, q, t, T, m=8):
    """Fit a block's single-threaded cost as ``a * (rows + cols) + b * rows * cols``.

    A per-neuron cost (building its spatial index) plus a per-pair cost.
    Timing a single pair would charge the per-neuron cost to every pair and
    make blocks ~100x too small, so both terms are fitted from a 1x1 and an
    m x m run of median-sized neurons. Returns ``None`` if the whole of
    ``q x t`` fits into `T` anyway (then there is nothing to fit).
    """
    qs, ts = _sample(q, m), _sample(t, m)
    _timed(run, qs[:1], ts[:1])              # warm-up
    t1 = _timed(run, qs[:1], ts[:1])
    # `t1` per pair over-estimates the total, so this is a safe early exit
    if t1 * len(q) * len(t) <= T:
        return None
    s, p = len(qs) + len(ts), len(qs) * len(ts)
    if p - s / 2 <= 0:   # too few neurons for a second point: all per-pair
        return 0.0, t1
    b = max((_timed(run, qs, ts) - t1 * s / 2) / (p - s / 2), 1e-9)
    return max((t1 - b) / 2, 0.0), b


class FastcoreBackend(BlockwiseMixin, NblastBackend):
    """NBLAST backend using ``navis-fastcore`` - the default.

    On a single machine, each operation is one Rust call that parallelises
    with threads inside that call (`n_cores` caps them).

    If [`navis.set_parallel_backend`][] points at a cluster (dask,
    submitit/SLURM), the score matrix is instead cut into blocks, each block is
    sent to a worker and run there with all of that worker's cores, and the
    results are stitched back together. Blocks are sized for a cluster job
    (see `BLOCK_SECONDS`), not for a local process pool.

    ``nblast_knn`` is the exception: it always runs on this machine.
    """

    name = "fastcore"
    # Preferred over the builtin backend when it can serve the request
    priority = 10

    # What runs a block in the worker (see `BlockwiseMixin._map`)
    _runner = staticmethod(_run_job)

    # N.B. no `available()` override: navis-fastcore is a hard requirement, so
    # the base class' `return True` is already correct.

    def _smat_ok(self, smat):
        """Whether fastcore can consume this `smat`."""
        if isinstance(smat, str):
            return smat == 'auto'
        # N.B. not `None`: navis documents that as "distance x dot product"
        # scores, whereas fastcore reads it as "the default FCWB matrix"
        if isinstance(smat, pd.DataFrame):
            return True
        # A navis Lookup2d (or anything with the expected duck-type)
        return hasattr(smat, 'cells') and hasattr(smat, 'axes')

    def unsupported(self, operation, **params):
        reasons = super().unsupported(operation)
        if reasons:
            return reasons

        reasons = []
        if params.get('approx_nn', False):
            reasons.append("'approx_nn=True' is not supported by fastcore")
        if not self._smat_ok(params.get('smat', 'auto')):
            reasons.append("fastcore only supports smat='auto', a DataFrame "
                           "or a Lookup2d")
        return reasons

    def _convert_smat(self, smat, use_alpha):
        """Convert navis `smat` to something fastcore understands.

        We resolve ``'auto'`` to the very same FCWB ``Lookup2d`` the built-in
        backend uses, so both backends score against an identical matrix.
        """
        from ..smat import smat_fcwb, Lookup2d
        if isinstance(smat, str) and smat == 'auto':
            return smat_fcwb(use_alpha)
        if isinstance(smat, pd.DataFrame):
            return Lookup2d.from_dataframe(smat)
        # A ready Lookup2d
        return smat

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _kwargs(self, smat, use_alpha, normalized, max_dist, precision,
                symmetry=None):
        """The fastcore arguments shared by every NBLAST call."""
        return dict(smat=self._convert_smat(smat, use_alpha),
                    normalize=normalized,
                    symmetry=symmetry,
                    use_alpha=use_alpha,
                    limit_dist=max_dist,
                    precision=parse_precision(precision).itemsize * 8)

    def _remote(self, n_cores):
        """``(parallel backend, n_workers)`` if this runs on a cluster, else None."""
        be, n_workers = self._dispatcher(n_cores)
        return (be, n_workers) if _is_remote(be) else None

    def _map(self, jobs, n_cores, progress, desc="NBLASTing", *, backend):
        # A lone block runs right here: give it the caller's cores and bar
        if len(jobs) == 1:
            yield jobs[0], _run_job(jobs[0], n_cores=n_cores, progress=progress)
            return
        yield from super()._map(jobs, n_cores, progress, desc=desc,
                                backend=backend)

    def _grid(self, fn, q, t, kw, n_workers, progress, scores='forward'):
        """(n_rows, n_cols) for sending `fn(q, t)` to a cluster.

        A job that fits into one block's budget stays one block - `_map` then
        runs it right here, on all cores, instead of sending it anywhere.
        """
        from ..nblast_funcs import partition_grid

        if n_workers <= 1:
            return 1, 1

        def run(a, b):
            getattr(utils.fastcore, fn)(a, b, **dict(kw, n_cores=1,
                                                     progress=False))

        # 'both' scores each pair in both directions, i.e. twice the timed work
        T = BLOCK_SECONDS / (2 if scores == 'both' else 1)
        cost = _block_cost(run, q, t, T)
        if cost is None:
            return 1, 1
        a, b = cost
        # Square blocks: solve 2 * a * n + b * n ** 2 = T for n
        n = max(1, int((-a + np.sqrt(a ** 2 + b * T)) / b))
        target_blocks = max(1, len(q) // n) * max(1, len(t) // n)
        return partition_grid(n_workers, len(q), len(t),
                              target_blocks=target_blocks)

    def _distribute(self, fn, q, t, query_ids, target_ids, kw, remote, *,
                    n_cores, progress, scores='forward', desc='NBLASTing'):
        """Run `fn(q, t)` on the cluster in blocks and stitch the result."""
        be, n_workers = remote
        grid = self._grid(fn, q, t, kw, n_workers, progress, scores)
        query_ids, target_ids = np.asarray(query_ids), np.asarray(target_ids)
        op = 'both' if scores == 'both' else fn
        jobs = [_Job(op, [q[i] for i in qix], [t[i] for i in tix], kw,
                     queries_ix=qix, targets_ix=tix,
                     query_ids=query_ids[qix], target_ids=target_ids[tix])
                for qix, tix in _cells(len(q), len(t), *grid)]
        return self._stitch(jobs, n_cores, progress, backend=be,
                            query_ids=query_ids, target_ids=target_ids,
                            dtype=np.dtype(f"float{kw['precision']}"),
                            scores=scores, desc=desc)

    def _self_scores(self, fn, x, ids, kw, remote, *, n_cores, progress,
                     scores, desc='NBLASTing'):
        """`fn(x, x)` as a matrix of `scores`, scoring each pair one way only.

        The reverse score of (i, j) is the forward score of (j, i), so 'mean',
        'min', 'max' and 'both' all come from the forward matrix and its
        transpose - at the cost of 'forward' rather than twice that. NBLAST
        runs as an all-by-all, which fastcore does faster than the same
        neurons as separate query and target.

        On a cluster (`remote`), the blocks score forward only, and those on
        the diagonal are all-by-alls. `x` must then be picklable (see
        `_to_dotprops`). Returns a plain array.
        """
        dtype = np.dtype(f"float{kw['precision']}")
        kw = dict(kw, symmetry=None)
        if scores == 'mean' and dtype.itemsize < 4:
            # Average before rounding to float16, like fastcore does
            kw['precision'] = 32
        grid = self._grid(fn, x, x, kw, remote[1], progress) if remote else (1, 1)
        if tuple(grid) == (1, 1):
            # All of it right here, on all cores
            kw = dict(kw, n_cores=n_cores, progress=progress)
            fc = utils.fastcore
            F = (fc.nblast_allbyall(x, **kw) if fn == 'nblast'
                 else getattr(fc, fn)(x, x, **kw))
            return _against_itself(np.asarray(F), scores).astype(dtype,
                                                                 copy=False)

        # Square, so that the blocks on the diagonal hold the same neurons as
        # query and target (`partition_grid` may round to e.g. 8 x 16)
        k = int(np.ceil(np.sqrt(grid[0] * grid[1])))

        ids = np.asarray(ids)
        jobs = []
        for qix, tix in _cells(len(x), len(x), k, k):
            diag = fn == 'nblast' and np.array_equal(qix, tix)
            jobs.append(_Job('nblast_allbyall' if diag else fn,
                             [x[i] for i in qix],
                             None if diag else [x[i] for i in tix], kw,
                             queries_ix=qix, targets_ix=tix,
                             query_ids=ids[qix], target_ids=ids[tix]))

        # Each block is written straight to where it goes - for 'both', its
        # transpose too - so there is never a second full matrix
        n = len(x)
        M = np.empty((2 * n if scores == 'both' else n, n),
                     dtype=np.dtype(f"float{kw['precision']}"))
        for job, res in self._map(jobs, n_cores, progress, desc=desc,
                                  backend=remote[0]):
            F = res.to_numpy()
            q, t = _span(job.queries_ix), _span(job.targets_ix)
            if scores == 'both':
                # Forward rows are the even ones, reverse rows the odd ones
                M[2 * q.start:2 * q.stop:2, t] = F
                M[2 * t.start + 1:2 * t.stop:2, q] = F.T
            else:
                M[q, t] = F
        if scores in _COMBINE:
            _symmetrize(M, scores)
        return M.astype(dtype, copy=False)

    # ------------------------------------------------------------------ #
    # Operations
    # ------------------------------------------------------------------ #
    def nblast(self, query, target, *, scores, normalized, use_alpha, smat,
               max_dist, approx_nn, precision, n_cores, progress, smat_kwargs):
        symmetry = None if scores in (None, 'forward', 'both') else scores
        kw = self._kwargs(smat, use_alpha, normalized, max_dist, precision,
                          symmetry)

        remote = self._remote(n_cores)
        if _same(query, target):
            x = _to_dotprops(query, use_alpha) if remote else query
            M = self._self_scores('nblast', x, query.id, kw, remote,
                                  n_cores=n_cores, progress=progress,
                                  scores=scores)
            return _scores_frame(M, query.id, query.id, scores)

        if remote:
            return self._distribute('nblast', _to_dotprops(query, use_alpha),
                                    _to_dotprops(target, use_alpha), query.id,
                                    target.id, kw, remote, n_cores=n_cores,
                                    progress=progress, scores=scores)

        kw = dict(kw, n_cores=n_cores, progress=progress)
        if scores == 'both':
            return _both(query, target, kw, query.id, target.id)
        return _scores_frame(utils.fastcore.nblast(query, target, **kw),
                             query.id, target.id)

    def nblast_knn(self, query, target, *, k, scores, n_candidates, normalized,
                   use_alpha, smat, max_dist, precision, n_cores, progress,
                   voxel, n_dirs, splat, format, smat_kwargs):
        if _is_remote(self._parallel_backend(n_cores)):
            logger.warning('`nblast_knn` does not distribute: it runs on this '
                           'machine and ignores the cluster set via '
                           '`navis.set_parallel_backend`.')
        symmetry = None if scores in (None, 'forward') else scores
        idx, sc = utils.fastcore.nblast_knn(
            query,
            # `None` (rather than `query`) is meaningful: it puts fastcore on
            # the all-by-all path, which excludes each neuron from its own
            # neighbour list. Passing `query` twice would give every row a
            # self-match at 1.0.
            target,
            k=k,
            n_candidates=n_candidates,
            voxel=voxel,
            n_dirs=n_dirs,
            splat=splat,
            n_cores=n_cores,
            progress=progress,
            **self._kwargs(smat, use_alpha, normalized, max_dist, precision,
                           symmetry),
        )

        if format == 'arrays':
            return idx, sc

        # Map the (n_query, k) indices back onto neuron IDs. Rows with fewer
        # than `k` candidates are padded with -1/-inf by fastcore; `-1` would
        # silently index the *last* neuron, so mask before taking.
        target_ids = np.asarray((target if target is not None else query).id)
        query_ids = np.asarray(query.id)
        valid = idx >= 0
        matches = target_ids[np.where(valid, idx, 0)]
        # Take the width from the result rather than from `k`: they agree today,
        # but an IndexError here would be a puzzling way to find out otherwise.
        k = idx.shape[1]

        if format == 'long':
            rank = np.broadcast_to(np.arange(1, k + 1), idx.shape)
            out = pd.DataFrame({
                'query': np.repeat(query_ids, k)[valid.ravel()],
                'target': matches[valid],
                'score': sc[valid],
                'rank': rank[valid],
            })
            return out.reset_index(drop=True)

        # 'wide': the layout `navis.nbl.extract_matches` produces, so the two
        # are interchangeable downstream.
        out = pd.DataFrame({'id': query_ids})
        for i in range(k):
            col = np.where(valid[:, i], matches[:, i], None)
            out[f'match_{i + 1}'] = col
            out[f'score_{i + 1}'] = np.where(valid[:, i], sc[:, i], np.nan)
        return out

    def nblast_smart(self, query, target, *, aba, t, criterion, scores,
                     return_mask, normalized, use_alpha, smat, max_dist,
                     approx_nn, precision, n_cores, progress, smat_kwargs):
        """Smart(er) NBLAST, by the built-in reference's rules.

        Not fastcore's own `nblast_smart`, which differs from navis in two
        places: it selects an all-by-all 'mean' on forward scores (navis on
        the means), and it downsamples neurons that `Dotprops.downsample`
        leaves alone. The two passes are the same Rust calls either way.
        """
        symmetry = None if scores in (None, 'forward') else scores
        kw = self._kwargs(smat, use_alpha, normalized, max_dist, precision,
                          symmetry)
        remote = self._remote(n_cores)
        # Not `aba`: that implies the same neurons, but so can a `target`
        same = _same(query, target)

        # Pre-pass on every `SMART_DOWNSAMPLE`-th point
        q_simp = _to_dotprops(query, use_alpha, step=SMART_DOWNSAMPLE)
        if same:
            out = self._self_scores('nblast', q_simp, query.id, kw, remote,
                                    n_cores=n_cores, progress=progress,
                                    scores=scores, desc='Pre-NBLAST')
        else:
            t_simp = _to_dotprops(target, use_alpha, step=SMART_DOWNSAMPLE)
            if remote:
                coarse = self._distribute('nblast', q_simp, t_simp, query.id,
                                          target.id, kw, remote,
                                          n_cores=n_cores, progress=progress,
                                          desc='Pre-NBLAST')
                out = coarse.to_numpy(copy=True)
                del coarse
            else:
                out = np.asarray(utils.fastcore.nblast(
                    q_simp, t_simp, n_cores=n_cores, progress=progress, **kw))
        mask = select_targets(out, t, criterion)

        # Full pass on the selected pairs only
        if remote:
            q_full = _to_dotprops(query, use_alpha)
            t_full = q_full if same else _to_dotprops(target, use_alpha)
            jobs = self._pair_jobs(mask, q_full, t_full, kw, remote[1])
            for job, res in self._map(jobs, n_cores, progress,
                                      desc='Full NBLAST', backend=remote[0]):
                out[job.queries_ix[job.pairs[:, 0]],
                    job.targets_ix[job.pairs[:, 1]]] = res
        else:
            pi, pj = np.nonzero(mask)
            if len(pi):
                out[pi, pj] = utils.fastcore.nblast_pairs(
                    query, target, np.stack([pi, pj], axis=1),
                    n_cores=n_cores, progress=progress, **kw)

        out = _scores_frame(out, query.id, target.id)
        if not return_mask:
            return out
        return out, _scores_frame(mask, query.id, target.id)

    def _pair_jobs(self, mask, q, t, kw, n_workers):
        """Cut the selected pairs into blocks of whole rows.

        The pre-pass grid is no use here: it was sized on downsampled neurons,
        and the selected pairs are spread unevenly over it. Instead, rows are
        grouped so that each block costs about one budget, by the same cost
        model as `_grid`: a per-neuron cost for every query and target the
        block holds, plus a per-pair cost. Every worker gets a block, and if
        everything fits into one block, it stays one. Each block ships only
        the neurons its pairs need.
        """
        per_row = mask.sum(axis=1)
        total = int(per_row.sum())
        if not total:
            return []

        def run(a, b):
            utils.fastcore.nblast(a, b, **dict(kw, n_cores=1, progress=False))

        cost = _block_cost(run, q, t, BLOCK_SECONDS)
        if cost is None:   # even all pairs would fit into one block
            return self._jobs_for_rows(mask, q, t, kw, np.arange(len(q)))
        a, b = cost
        T = min(BLOCK_SECONDS,
                (a * (len(q) + len(t)) + b * total) / max(n_workers, 1))

        # Greedily fill each block up to `T`
        seen = np.zeros(len(t), dtype=bool)
        splits, n_rows, n_targets, n_pairs = [], 0, 0, 0
        for i in np.flatnonzero(per_row):
            new = int(np.count_nonzero(mask[i] & ~seen))
            if n_rows and (a * (n_rows + 1 + n_targets + new)
                           + b * (n_pairs + per_row[i])) > T:
                splits.append(i)
                seen[:] = False
                n_rows, n_targets, n_pairs = 0, 0, 0
                new = int(per_row[i])
            seen |= mask[i]
            n_rows, n_targets, n_pairs = (n_rows + 1, n_targets + new,
                                          n_pairs + per_row[i])

        jobs = []
        for rows in np.split(np.arange(len(q)), splits):
            jobs += self._jobs_for_rows(mask, q, t, kw, rows)
        return jobs

    @staticmethod
    def _jobs_for_rows(mask, q, t, kw, rows):
        """A `nblast_pairs` job for the selected pairs in `rows` (or none)."""
        if not len(rows):
            return []
        pi, pj = np.nonzero(mask[rows[0]:rows[-1] + 1])
        if not len(pi):
            return []
        uq, pi = np.unique(pi, return_inverse=True)
        ut, pj = np.unique(pj, return_inverse=True)
        qix = rows[0] + uq
        return [_Job('nblast_pairs', [q[i] for i in qix], [t[i] for i in ut],
                     kw, queries_ix=qix, targets_ix=ut,
                     pairs=np.stack([pi, pj], axis=1))]

    def _encode_connectors(self, query, target, by_type, cn_types,
                           same=False):
        """Turn navis neurons into fastcore's numeric connector arrays.

        navis stores connectors as DataFrames with string type labels, whereas
        fastcore wants each neuron as an ``(N, 3)`` (``[x, y, z]``) or - when
        ``by_type`` - ``(N, 4)`` (``[x, y, z, type]``) float array. When grouping
        by type we build a single string->int map shared across query and target
        so that like types compare against each other; ``cn_types`` filtering is
        applied here (so fastcore is called with ``cn_types=None``).
        """
        keep = None if cn_types is None else set(cn_types)

        def types_of(nl):
            s = set()
            for n in nl:
                vals = n.connectors['type']
                if keep is not None:
                    vals = vals[vals.isin(keep)]
                s.update(vals.unique().tolist())
            return s

        type_map = {}
        if by_type:
            types = types_of(query) if same else (types_of(query)
                                                  | types_of(target))
            all_types = sorted(types, key=str)
            type_map = {t: i for i, t in enumerate(all_types)}

        def encode(nl):
            out = []
            for n in nl:
                cn = n.connectors
                if keep is not None:
                    cn = cn[cn['type'].isin(keep)]
                pts = cn[['x', 'y', 'z']].to_numpy(dtype=np.float64)
                if by_type:
                    codes = cn['type'].map(type_map).to_numpy(dtype=np.float64)
                    pts = np.hstack([pts, codes.reshape(-1, 1)])
                out.append(np.ascontiguousarray(pts, dtype=np.float64))
            return out

        q_arr = encode(query)
        return q_arr, q_arr if same else encode(target)

    def synblast(self, query, target, *, by_type, cn_types, scores, normalized,
                 smat, n_cores, progress):
        same = _same(query, target)
        q_arr, t_arr = self._encode_connectors(query, target, by_type, cn_types,
                                               same)
        symmetry = None if scores in (None, 'forward') else scores
        kw = dict(by_type=by_type,
                  cn_types=None,  # already applied in _encode_connectors
                  smat=self._convert_smat(smat, use_alpha=False),
                  normalize=normalized,
                  symmetry=symmetry,
                  precision=64)  # match the built-in SynBlaster's float64 scores

        remote = self._remote(n_cores)
        if same:
            M = self._self_scores('synblast', q_arr, query.id, kw, remote,
                                  n_cores=n_cores, progress=progress,
                                  scores=scores)
            return _scores_frame(M, query.id, query.id)

        if remote:
            return self._distribute('synblast', q_arr, t_arr, query.id,
                                    target.id, kw, remote, n_cores=n_cores,
                                    progress=progress, scores=scores)

        M = utils.fastcore.synblast(q_arr, t_arr, n_cores=n_cores,
                                    progress=progress, **kw)
        return _scores_frame(M, query.id, target.id)

    def nblast_allbyall(self, x, *, normalized, use_alpha, smat, max_dist,
                        approx_nn, precision, n_cores, progress, smat_kwargs):
        # navis' all-by-all always returns forward scores
        kw = self._kwargs(smat, use_alpha, normalized, max_dist, precision)

        remote = self._remote(n_cores)
        dps = _to_dotprops(x, use_alpha) if remote else x
        M = self._self_scores('nblast', dps, x.id, kw, remote, n_cores=n_cores,
                              progress=progress, scores='forward')
        return _scores_frame(M, x.id, x.id)
