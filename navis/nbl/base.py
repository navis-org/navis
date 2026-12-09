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

"""Module containing base classes for BLASTING."""

import numbers

import numpy as np
import pandas as pd

from abc import ABC, abstractmethod
from typing import Union, List

from .. import utils, config

INT_DTYPES = {16: np.int16, 32: np.int32, 64: np.int64, None: None,
              'single': np.int32, 'double': np.int64}
FLOAT_DTYPES = {16: np.float16, 32: np.float32, 64: np.float64, None: None,
                'single': np.float32, 'double': np.float64}

logger = config.logger

#: `nblast_smart`'s pre-pass keeps every n-th point.
SMART_DOWNSAMPLE = 10


def select_targets(scores, t, criterion):
    """Boolean mask of the targets `nblast_smart` re-scores in full.

    Parameters
    ----------
    scores :    (n_query, n_target) array
                The pre-pass scores.
    t :         int | float
                Threshold for `criterion`.
    criterion : "percentile" | "score" | "N"
                Keep, per query (row), the targets at or above the `t`-th
                percentile, those scoring at least `t`, or the top `t`.

    """
    if criterion == 'percentile':
        return scores >= np.percentile(scores, t, axis=1)[:, None]
    if criterion == 'score':
        return scores >= t
    if criterion == 'N':
        k = int(min(max(t, 0), scores.shape[1]))
        mask = np.zeros(scores.shape, dtype=bool)
        if k > 0:
            top = np.argsort(scores, axis=1)[:, ::-1][:, :k]
            np.put_along_axis(mask, top, True, axis=1)
        return mask
    raise ValueError(f"Unknown criterion {criterion!r}; expected "
                     "'percentile', 'score' or 'N'.")


def parse_precision(precision):
    """Turn NBLAST's `precision` argument into a numpy float dtype.

    Accepts what the NBLAST functions document: 16/32/64, "single"/"double",
    a dtype name (e.g. "float64") or a numpy dtype. `None` means float64.
    """
    error = ValueError(f'Unknown precision/dtype {precision!r}. Expected one '
                       'of 16, 32 or 64 (default).')
    # Integers first: `np.dtype(64)` is not "64 bits"
    if isinstance(precision, numbers.Integral) and not isinstance(precision, bool):
        if int(precision) not in FLOAT_DTYPES:
            raise error
        return np.dtype(FLOAT_DTYPES[int(precision)])
    try:
        dtype = np.dtype(precision)
    except TypeError:
        raise error
    if dtype not in (np.float16, np.float32, np.float64):
        raise error
    return dtype


NestedIndices = Union[int, List['NestedIndices']]


class Blaster(ABC):
    """Base class for blasting."""

    def __init__(self, dtype=np.float64, progress=True):
        """Initialize class."""
        self.dtype = dtype
        self.progress = progress
        self.desc = "Blasting"
        self.self_hits = []
        self.neurons = []
        self.ids = []

    def __len__(self):
        return len(self.neurons)

    @abstractmethod
    def append(self, neurons) -> NestedIndices:
        """Append neurons."""
        pass

    @abstractmethod
    def calc_self_hit(self, neurons):
        """Non-normalized value for self hit."""
        pass

    @abstractmethod
    def single_query_target(self, q_idx, t_idx, scores='forward'):
        """Query single target against single target."""
        pass

    @property
    def dtype(self):
        """Data type used for scores."""
        return self._dtype

    @dtype.setter
    def dtype(self, dtype):
        # Any numpy dtype: e.g. hash-based blasters count in integers. The
        # NBLAST functions only allow floats, via `parse_precision`.
        if isinstance(dtype, numbers.Integral) and not isinstance(dtype, bool):
            self._dtype = parse_precision(dtype)
        else:
            self._dtype = np.dtype(dtype)

    def pair_query_target(self, pairs, scores='forward'):
        """BLAST multiple pairs.

        Parameters
        ----------
        pairs :             tuples
                            Tuples of (query_ix, target_ix) to query.
        scores :            "forward" | "mean" | "min" | "max" | "both"
                            Which scores to return.

        """
        # See `multi_query_target` for explanation on progress bars
        scr = []
        for p in config.tqdm_classic(pairs,
                             desc=f'{self.desc} pairs',
                             leave=False,
                             position=getattr(self,
                                              'pbar_position',
                                              None),
                             disable=not self.progress):
            scr.append(self.single_query_target(p[0], p[1], scores=scores))

        return scr

    def multi_query_target(self, q_idx, t_idx, scores='forward'):
        """BLAST multiple queries against multiple targets.

        Parameters
        ----------
        q_idx,t_idx :       iterable
                            Iterable of query/target neuron indices to BLAST.
        scores :            "forward" | "mean" | "min" | "max" | "both"
                            Which scores to return.

        """
        shape = (len(q_idx), len(t_idx)) if scores != 'both' else (len(q_idx), len(t_idx), 2)
        res = np.empty(shape, dtype=self.dtype)
        for i, q in enumerate(config.tqdm(q_idx,
                                          desc=self.desc,
                                          leave=False,
                                          position=getattr(self,
                                                           'pbar_position',
                                                           None),
                                          disable=not self.progress)):
            for k, t in enumerate(t_idx):
                res[i, k] = self.single_query_target(q, t, scores=scores)

        # Generate results
        if res.ndim == 2:
            res = pd.DataFrame(res)
            res.columns = [self.ids[t] for t in t_idx]
            res.index = [self.ids[q] for q in q_idx]
            res.index.name = 'query'
            res.columns.name = 'target'
        else:
            # For scores='both' we will create a DataFrame with multi-index
            ix = pd.MultiIndex.from_product([[self.ids[q] for q in q_idx],
                                             ['forward', 'reverse']],
                                            names=["query", "score"])
            res = pd.DataFrame(np.hstack((res[:, :, 0],
                                          res[:, :, 1])).reshape(len(q_idx) * 2,
                                                                 len(t_idx)),
                               index=ix,
                               columns=[self.ids[t] for t in t_idx])
            res.columns.name = 'target'

        return res

    def all_by_all(self, scores='forward'):
        """BLAST all-by-all neurons."""
        res = self.multi_query_target(range(len(self.neurons)),
                                      range(len(self.neurons)),
                                      scores='forward')

        # For all-by-all BLAST we can get the mean score by
        # transposing the scores
        if scores == 'mean':
            res = (res + res.T) / 2
        elif scores == 'min':
            res.loc[:, :] = np.dstack((res, res.T)).min(axis=2)
        elif scores == 'max':
            res.loc[:, :] = np.dstack((res, res.T)).max(axis=2)
        elif scores == 'both':
            ix = pd.MultiIndex.from_product([res.index, ['forward', 'reverse']],
                                            names=["query", "score"])
            res = pd.DataFrame(np.hstack((res[:, :, 0],
                                          res[:, :, 1])).reshape(res.shape[0] * 2,
                                                                 res.shape[1]),
                               index=ix,
                               columns=res.columns)

        return res

    def __len__(self):
        return len(self.neurons)
