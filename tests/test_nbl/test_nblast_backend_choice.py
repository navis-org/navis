"""Which NBLAST backend runs, and that a distributed fastcore NBLAST (cut into
blocks and sent to the parallel backend) gives the same scores as a local one.

A `DummyBackend(shares_machine=False)` stands in for a cluster (dask,
submitit/SLURM): it runs every block inline but tells navis that its workers
are not on this machine, which is what makes fastcore cut the matrix up.
"""

import logging

import navis
import numpy as np
import pytest

from pandas.testing import assert_frame_equal

from navis.nbl.backends import fastcore, resolve_backend

from tests.test_compute_backends import DummyBackend
from tests.test_nbl.test_nblast_dispatch import blocks_dispatched as n_blocks


@pytest.fixture(scope="module")
def dps():
    """Dotprops in microns, resampled to 1 micron.

    Resampled because the raw example skeletons have query points with two
    equidistant nearest neighbours, and the fastcore and built-in backends'
    k-d trees break such ties differently (scores then differ by ~1e-4). That
    is not a disagreement about NBLAST, so we keep it out of the comparison.
    """
    return navis.make_dotprops(navis.example_neurons(n=5, kind="skeleton") / 1000,
                               k=5, resample=1, progress=False)


@pytest.fixture
def cluster(monkeypatch):
    """A parallel backend that claims to run off this machine.

    The per-block time budget is shrunk so that even these few neurons get cut
    into several blocks - a real cluster job would run them as one.
    """
    monkeypatch.setattr(fastcore, "BLOCK_SECONDS", 1e-6)
    be = DummyBackend(shares_machine=False)
    with navis.set_parallel_backend(be):
        yield be


# --------------------------------------------------------------------------- #
# Choosing a backend
# --------------------------------------------------------------------------- #
def test_default_is_fastcore():
    assert navis.config.default_nblast_backend == "fastcore"


def test_unsupported_options_are_refused_with_a_pointer(dps):
    with pytest.raises(ValueError, match="backend='builtin'"):
        navis.nblast(dps[:2], dps[:2], approx_nn=True, progress=False)


def test_scores_both_is_supported_by_fastcore():
    assert resolve_backend("nblast", "fastcore", scores="both").name == "fastcore"


def test_auto_still_falls_back(dps):
    assert resolve_backend("nblast", "auto", approx_nn=True).name == "builtin"


def test_fastcore_distributes(cluster):
    # Nothing special-cases clusters any more: fastcore runs there itself
    assert resolve_backend("nblast", "auto").name == "fastcore"


def test_knn_on_a_cluster_warns(dps, cluster, caplog):
    with caplog.at_level(logging.WARNING):
        navis.nblast_knn(dps, k=2, progress=False)
    assert "does not distribute" in caplog.text


# --------------------------------------------------------------------------- #
# Distributed == local
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scores", ["forward", "mean", "min", "max", "both"])
def test_distributed_nblast_matches_local(dps, cluster, scores):
    q, t = dps[:3], dps[2:]
    with navis.set_parallel_backend("serial"):
        local = navis.nblast(q, t, scores=scores, progress=False)
    dist = navis.nblast(q, t, scores=scores, n_cores=4, progress=False)

    assert n_blocks(cluster) > 1
    assert_frame_equal(dist, local)


def test_distributed_allbyall_matches_local(dps, cluster):
    with navis.set_parallel_backend("serial"):
        local = navis.nblast_allbyall(dps, progress=False)
    dist = navis.nblast_allbyall(dps, n_cores=4, progress=False)

    assert n_blocks(cluster) > 1
    np.testing.assert_allclose(dist.values, local.values, rtol=0, atol=1e-12)
    assert list(dist.index) == list(local.index)
    assert list(dist.columns) == list(local.columns)


@pytest.mark.parametrize("aba", [False, True])
@pytest.mark.parametrize("scores", ["forward", "mean"])
@pytest.mark.parametrize("criterion, t", [("percentile", 50), ("N", 2),
                                          ("score", 0.1)])
def test_distributed_smart_matches_local(dps, cluster, aba, scores,
                                         criterion, t):
    q, tg = (dps, dps) if aba else (dps[:3], dps[2:])
    kw = dict(scores=scores, criterion=criterion, t=t, return_mask=True,
              progress=False)
    with navis.set_parallel_backend("serial"):
        local, local_mask = navis.nblast_smart(q, None if aba else tg, **kw)
    dist, dist_mask = navis.nblast_smart(q, None if aba else tg, n_cores=4,
                                         **kw)

    assert n_blocks(cluster) > 1
    assert_frame_equal(dist_mask, local_mask)
    np.testing.assert_allclose(dist.values, local.values, rtol=0, atol=1e-12)


def test_distributed_synblast_matches_local(with_connectors, cluster):
    nl = with_connectors
    with navis.set_parallel_backend("serial"):
        local = navis.synblast(nl, nl, progress=False)
    dist = navis.synblast(nl, nl, n_cores=4, progress=False)

    assert n_blocks(cluster) > 1
    assert_frame_equal(dist, local)


# --------------------------------------------------------------------------- #
# x against itself: scored in one direction, the other is the transpose
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scores", ["forward", "mean", "min", "max", "both"])
@pytest.mark.parametrize("precision", [16, 32, 64])
@pytest.mark.parametrize("normalized", [True, False])
def test_x_against_itself_matches_two_directions(dps, scores, precision,
                                                 normalized):
    # Copies are the same neurons as different objects: scored both ways
    kw = dict(scores=scores, precision=precision, normalized=normalized,
              progress=False)
    same = navis.nblast(dps, dps, **kw)
    both_ways = navis.nblast(dps, dps.copy(), **kw)
    assert same.dtypes.iloc[0] == both_ways.dtypes.iloc[0]
    # The all-by-all adds up in a different order: equal up to rounding
    np.testing.assert_allclose(same.values, both_ways.values, rtol=1e-12,
                               atol=1e-12)
    assert same.index.equals(both_ways.index)


@pytest.mark.parametrize("scores", ["forward", "mean", "min", "max", "both"])
@pytest.mark.parametrize("precision", [16, 32])
def test_distributed_x_against_itself_matches_local(dps, cluster, scores,
                                                    precision, monkeypatch):
    sent = []
    _map = fastcore.FastcoreBackend._map

    def spy(self, jobs, *args, **kwargs):
        sent.extend(jobs)
        return _map(self, jobs, *args, **kwargs)

    monkeypatch.setattr(fastcore.FastcoreBackend, "_map", spy)
    with navis.set_parallel_backend("serial"):
        local = navis.nblast(dps, dps.copy(), scores=scores,
                             precision=precision, progress=False)
    dist = navis.nblast(dps, dps, scores=scores, precision=precision,
                        n_cores=4, progress=False)

    assert n_blocks(cluster) > 1
    # Every block scores forward only, and the diagonal ones are all-by-alls
    assert all(j.kwargs["symmetry"] is None and j.op != "both" for j in sent)
    assert any(j.op == "nblast_allbyall" for j in sent)
    np.testing.assert_allclose(dist.values, local.values, rtol=0, atol=1e-12)
    assert dist.index.equals(local.index)
    assert dist.dtypes.iloc[0] == local.dtypes.iloc[0]


def test_self_grid_is_square(dps, monkeypatch):
    # `partition_grid` may hand back e.g. 8 x 16; the diagonal needs k x k
    monkeypatch.setattr(fastcore.FastcoreBackend, "_grid",
                        lambda *a, **k: (2, 4))
    sent = []
    _map = fastcore.FastcoreBackend._map

    def spy(self, jobs, *args, **kwargs):
        sent.extend(jobs)
        return _map(self, jobs, *args, **kwargs)

    monkeypatch.setattr(fastcore.FastcoreBackend, "_map", spy)
    with navis.set_parallel_backend(DummyBackend(shares_machine=False)):
        navis.nblast(dps, dps, n_cores=4, progress=False)
    assert len(sent) == 9
    assert sum(j.op == "nblast_allbyall" for j in sent) == 3


@pytest.mark.parametrize("scores", ["forward", "mean", "min", "max"])
def test_synblast_x_against_itself(with_connectors, cluster, scores):
    nl = with_connectors
    with navis.set_parallel_backend("serial"):
        both_ways = navis.synblast(nl, nl.copy(), scores=scores,
                                   progress=False)
        same = navis.synblast(nl, nl, scores=scores, progress=False)
    dist = navis.synblast(nl, nl, scores=scores, n_cores=4, progress=False)

    assert n_blocks(cluster) > 1
    assert_frame_equal(same, both_ways)
    assert_frame_equal(dist, both_ways)


def test_symmetrize_works_in_chunks():
    rng = np.random.default_rng(0)
    M = rng.random((7, 7)).astype(np.float32)
    for how, op in [("mean", lambda a, b: (a + b) / 2),
                    ("min", np.minimum), ("max", np.maximum)]:
        expected = op(M, M.T)
        np.testing.assert_array_equal(fastcore._symmetrize(M.copy(), how,
                                                           chunk=3), expected)


def test_a_small_job_on_a_cluster_stays_one_block(dps):
    # Well within one block's budget: not worth sending anywhere
    be = DummyBackend(shares_machine=False)
    with navis.set_parallel_backend(be):
        navis.nblast(dps[:3], dps[2:], n_cores=4, progress=False)
    assert n_blocks(be) == 0


def test_a_local_pool_does_not_cut_fastcore_up(dps):
    be = DummyBackend(shares_machine=True)
    with navis.set_parallel_backend(be):
        navis.nblast(dps[:3], dps[2:], n_cores=4, progress=False)
    assert n_blocks(be) == 0


# --------------------------------------------------------------------------- #
# fastcore == the built-in reference
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("func, aba, kwargs", [
    ("nblast", False, {}),
    ("nblast", False, {"scores": "both"}),
    ("nblast_allbyall", True, {}),
    ("nblast_smart", False, {}),
    # An all-by-all 'mean' selects on the mean pre-pass scores
    ("nblast_smart", True, {"scores": "mean", "t": 50}),
    ("nblast_smart", False, {"criterion": "score", "t": 0.3}),
])
def test_backends_agree(dps, func, aba, kwargs):
    f = getattr(navis, func)
    args = (dps,) if aba else (dps[:3], dps[2:])
    a = f(*args, backend="builtin", n_cores=1, progress=False, **kwargs)
    b = f(*args, backend="fastcore", progress=False, **kwargs)
    assert a.index.equals(b.index)
    np.testing.assert_allclose(a.values, b.values, atol=1e-6)


def test_smart_leaves_small_neurons_alone(dps):
    # `Dotprops.downsample(10)` keeps neurons of <= 10 points whole, and so
    # must fastcore's pre-pass, or the two backends pick different pairs
    tiny = navis.NeuronList([navis.Dotprops(n.points[:8], k=None,
                                            vect=n.vect[:8], id=n.id,
                                            units=n.units)
                             for n in dps])
    kw = dict(t=1, criterion="N", return_mask=True, progress=False)
    a, a_mask = navis.nblast_smart(tiny[:3], tiny[2:], backend="builtin",
                                   n_cores=1, **kw)
    b, b_mask = navis.nblast_smart(tiny[:3], tiny[2:], backend="fastcore", **kw)
    assert (a_mask.values == b_mask.values).all()
    np.testing.assert_allclose(a.values, b.values, atol=1e-6)


@pytest.mark.parametrize("criterion, t", [("percentile", 0),
                                          ("percentile", 100), ("N", 99)])
def test_smart_checks_t_for_every_backend(dps, criterion, t):
    with pytest.raises(ValueError):
        navis.nblast_smart(dps[:3], dps[2:], criterion=criterion, t=t,
                           progress=False)


def test_synblast_backends_agree(with_connectors):
    nl = with_connectors
    a = navis.synblast(nl, nl, backend="builtin", n_cores=1, progress=False)
    b = navis.synblast(nl, nl, backend="fastcore", progress=False)
    np.testing.assert_allclose(a.values, b.values, atol=1e-6)


@pytest.mark.parametrize("precision, dtype", [
    (32, np.float32), (np.int64(32), np.float32), ("single", np.float32),
    ("float32", np.float32),
    (np.float32, np.float32), (np.dtype("float64"), np.float64),
])
def test_fastcore_accepts_every_documented_precision(dps, precision, dtype):
    # navis documents ints, names and numpy dtypes; fastcore only takes the
    # first two, so the backend has to translate (`update_scores` passes a dtype)
    scores = navis.nblast(dps[:2], dps[:2], backend="fastcore",
                          precision=precision, progress=False)
    assert scores.values.dtype == dtype


@pytest.mark.parametrize("precision", ["int32", "float128", 8])
def test_non_float_precision_is_refused(dps, precision):
    with pytest.raises(ValueError, match="precision"):
        navis.nblast(dps[:2], dps[:2], precision=precision, progress=False)


def test_smat_none_is_refused_by_fastcore(dps):
    # navis documents `smat=None` as "distance x dot product" scores, while
    # fastcore would read it as "the default FCWB matrix"
    with pytest.raises(ValueError, match="backend='builtin'"):
        navis.nblast(dps[:2], dps[:2], smat=None, progress=False)


def test_t_may_be_given_as_text(dps):
    a = navis.nblast_smart(dps[:3], dps[2:], t="50", progress=False)
    b = navis.nblast_smart(dps[:3], dps[2:], t=50, progress=False)
    assert_frame_equal(a, b)


def test_blasters_still_take_any_dtype():
    # Only the NBLAST functions' `precision` is restricted to floats; e.g. the
    # hash-based blaster counts in integers
    from navis.nbl.nblast_funcs import NBlaster
    assert NBlaster(dtype=np.int64).dtype == np.int64
    assert NBlaster(dtype=32).dtype == np.float32


def test_fastcore_backend_takes_precision_as_documented(dps):
    # Callers using the backend directly may pass 64 rather than a dtype
    from navis.nbl.backends.fastcore import FastcoreBackend
    scores = FastcoreBackend().nblast(
        dps[:2], dps[:2], scores="forward", normalized=True, use_alpha=False,
        smat="auto", max_dist=None, approx_nn=False, precision=64, n_cores=1,
        progress=False, smat_kwargs={})
    assert scores.values.dtype == np.float64
