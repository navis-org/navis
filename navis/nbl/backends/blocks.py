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

"""Cutting an NBLAST into blocks and running them on the parallel backend.

Shared by the NBLAST backends that can distribute: they cut the query x target
matrix into blocks, hand those to whatever [`navis.set_parallel_backend`][]
points at, and stitch the results back together. Only *what runs inside a
block* differs between backends - that is the backend's ``_runner``, a
module-level (i.e. picklable by reference) function taking one job.
"""

import numpy as np
import pandas as pd

from ... import config


def _is_remote(backend):
    """Whether a parallel backend runs work somewhere other than this machine."""
    return backend.concurrent and not backend.shares_machine


def _span(ix):
    """The contiguous range of rows (or columns) a block's indices cover."""
    return slice(ix[0], ix[-1] + 1)


def _cells(nq, nt, n_rows, n_cols):
    """Yield the ``(queries_ix, targets_ix)`` of each block of the grid."""
    for qix in np.array_split(np.arange(nq), n_rows):
        for tix in np.array_split(np.arange(nt), n_cols):
            yield qix, tix


def _scores_frame(M, query_ids, target_ids, scores='forward'):
    """Label a score matrix the way every NBLAST returns it.

    With ``scores='both'`` each query owns two adjacent rows - forward, then
    reverse - under a ``(query, score)`` MultiIndex.
    """
    if scores == 'both':
        index = pd.MultiIndex.from_product([query_ids, ['forward', 'reverse']],
                                           names=['query', 'score'])
    else:
        index = pd.Index(query_ids, name='query')
    # N.B. pandas >=3 copies an ndarray handed to the constructor by default,
    # which is unnecessary here and expensive for large matrices.
    return pd.DataFrame(M, index=index,
                        columns=pd.Index(target_ids, name='target'),
                        copy=False)


class BlockwiseMixin:
    """Partitioning, dispatch and stitching of block-wise NBLASTs.

    Subclasses set ``_runner`` to a ``staticmethod`` wrapping a module-level
    function that runs one job in the worker. Jobs must carry ``queries_ix``
    and ``targets_ix`` (their rows/columns in the full matrix).
    """

    _runner = None

    def _dispatcher(self, n_cores):
        """Where this NBLAST's blocks will run, and how many workers that is.

        Resolved once per operation, because the grid and `_map` have to
        agree: the grid is sized against the number of workers, and only the
        backend knows what that really is (`n_cores` describes *this* machine
        and says nothing about how big a cluster is).

        Deliberately resolved without a task count - how many blocks there are
        is not known until the grid has been chosen, and choosing the grid
        needs this. `_map` applies the "not worth dispatching" check itself.
        """
        backend = self._parallel_backend(n_cores)
        return backend, backend.worker_count(n_cores)

    @staticmethod
    def _parallel_backend(n_cores):
        """The parallel backend `parallel` work currently resolves to."""
        from ... import compute

        return compute.resolve_backend(n_workers=n_cores)

    def _map(self, jobs, n_cores, progress, desc="NBLASTing", *, backend):
        """Run `jobs` and yield ``(job, result)`` tuples as they complete.

        Each *job* is a picklable object holding what the backend's
        ``_runner`` needs to compute one block. A single block runs inline;
        anything more goes to the parallel backend.

        Results are yielded as they arrive rather than collected, so a caller
        can write each block into the output matrix and let it go. Collecting
        them first would hold a second copy of the whole matrix.

        One block per unit of work: `chunksize=1` opts out of the bundling that
        the cluster backends apply to single neurons, because a block is
        already the unit the partitioner sized for a transport.
        """
        from ...compute import imap_tasks

        # A lone block is not worth a round trip, whatever the backend
        if not (backend.concurrent and len(jobs) > 1):
            for this in jobs:
                yield this, self._runner(this)
            return

        for this in jobs:
            # No per-block progress bars (read by the built-in `NBlaster`;
            # fastcore's runner switches them off itself)
            this.progress = False

        tasks = [(self._runner, (this,), {}) for this in jobs]

        # We drop the "N / N_total" bit from the progress bar because it's
        # not helpful here. Hence our own bar rather than the dispatcher's.
        fmt = '{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]'
        with config.tqdm(total=len(jobs), desc=desc, bar_format=fmt,
                         smoothing=0, disable=not progress,
                         leave=False) as pbar:
            # No `threads=`: the default budget - the machine divided between
            # the workers - is the right one here. NBLAST used to pin one
            # thread per worker, from a time when nothing capped native
            # threading at all and pykdtree's OpenMP would otherwise claim
            # every core in every worker. Dividing the machine already prevents
            # that, and pinning on top of it left NBLAST running at a fraction
            # of the cores it had asked for.
            for index, res in imap_tasks(tasks, backend=backend, chunksize=1,
                                         n_workers=n_cores, disable=True):
                pbar.update()
                yield jobs[index], res

    def _stitch(self, jobs, n_cores, progress, *, backend, query_ids,
                target_ids, dtype, scores='forward', desc="NBLASTing"):
        """Run `jobs` and assemble their blocks into one labelled matrix.

        Blocks must be contiguous ranges of rows and columns (see `_cells`).
        With ``scores='both'`` each query owns two adjacent rows - forward,
        then reverse. A single block already *is* the whole matrix, labels and
        all, so it is handed straight back rather than copied.
        """
        if len(jobs) == 1:
            (_, res), = self._map(jobs, n_cores, progress, desc=desc,
                                  backend=backend)
            return res

        n_rows = len(query_ids) * (2 if scores == 'both' else 1)
        M = np.empty((n_rows, len(target_ids)), dtype=dtype)
        for this, res in self._map(jobs, n_cores, progress, desc=desc,
                                   backend=backend):
            q, t = _span(this.queries_ix), _span(this.targets_ix)
            if scores == 'both':
                q = slice(2 * q.start, 2 * q.stop)
            M[q, t] = res.to_numpy()
        return _scores_frame(M, query_ids, target_ids, scores)
