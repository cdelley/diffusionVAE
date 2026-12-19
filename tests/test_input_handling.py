"""Regression tests: sparse input, counts in a layer, and VB with its default prior."""

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from torch.distributions import Gamma, LogNormal

from diffusionVAE._module import _kl_lognormal_gamma

from .conftest import fit

KEYS = ("xy_map", "xy_mle", "noise_epsilon")


EPOCHS = 3  # enough to compare inputs; equal inputs must give equal results


def latents_of(model):
    return model.get_latent_representation()


@pytest.fixture(scope="module")
def dense(sim):
    return latents_of(fit(sim, sim.adata.copy(), max_epochs=EPOCHS))


def test_sparse_counts_match_dense(sim, dense):
    adata = sim.adata.copy()
    adata.X = sp.csr_matrix(adata.X)
    model = fit(sim, adata, max_epochs=EPOCHS)
    profile = model.module.normalized_noise_dist
    assert profile.shape == (sim.adata.n_vars,)
    expected = sim.adata.X.mean(axis=0) / sim.adata.X.mean(axis=0).sum()
    np.testing.assert_allclose(profile, expected, rtol=1e-5)
    # Sparse and dense means round differently in float32, and training can amplify
    # that slightly for a few cells; the bug this guards against moved cells by ~4 units.
    shift = np.linalg.norm(latents_of(model)["xy_map"] - dense["xy_map"], axis=1)
    assert np.median(shift) < 1e-3
    assert shift.max() < 0.05


def test_counts_in_a_layer_match_counts_in_x(sim, dense):
    adata = sim.adata.copy()
    adata.layers["counts"] = adata.X.copy()
    adata.X = np.zeros_like(adata.X)
    layered = latents_of(fit(sim, adata, layer="counts", max_epochs=EPOCHS))
    for key in KEYS:
        np.testing.assert_allclose(layered[key], dense[key], rtol=1e-5, atol=1e-5)


def test_kl_lognormal_gamma_matches_monte_carlo():
    torch.manual_seed(0)
    q = LogNormal(torch.tensor(-0.3), torch.tensor(0.4))
    p = Gamma(torch.tensor(10.0), torch.tensor(20.0))
    x = q.sample((400_000,))
    monte_carlo = (q.log_prob(x) - p.log_prob(x)).mean()
    assert abs(float(_kl_lognormal_gamma(q, p)) - float(monte_carlo)) < 0.01


def test_vb_trains_with_its_default_prior(sim, truth):
    model = fit(sim, method="VB", max_epochs=5)
    xy = latents_of(model)["xy_map"]
    assert np.isfinite(xy).all()
    span = np.ptp(sim.x_enc)
    assert np.median(np.linalg.norm(xy - truth, axis=1)) < 0.25 * span


def test_noise_profile_keeps_float32(sim):
    from diffusionVAE._module import NoiseModel

    counts = np.asarray(sim.adata.X, dtype=np.float32)
    for matrix in (counts, sp.csr_matrix(counts)):
        profile = NoiseModel.get_average(matrix)
        assert profile.shape == (counts.shape[1],)
        assert profile.dtype == np.float32
