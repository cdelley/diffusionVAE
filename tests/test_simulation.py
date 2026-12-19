import numpy as np
import pytest
import torch

import diffusionVAE

from .conftest import simulate


def test_public_names_are_importable():
    for name in diffusionVAE.__all__:
        assert hasattr(diffusionVAE, name)


def test_output_shapes(sim):
    assert sim.adata.shape == (200, 24)
    assert sim.adata.layers["rate_signal"].shape == (200, 24)
    assert sim.x_img.shape == sim.y_img.shape == (200,)
    assert len(sim.encodings) == len(sim.x_enc) == len(sim.y_enc) == 12 * 12
    assert {tag for pair in sim.encodings for tag in pair} == set(range(24))


def test_counts_are_non_negative_integers(sim):
    counts = np.asarray(sim.adata.X)
    assert (counts >= 0).all()
    np.testing.assert_array_equal(counts, np.round(counts))


def test_cells_lie_inside_the_array(sim):
    assert sim.x_enc.min() <= sim.x_img.min()
    assert sim.x_img.max() <= sim.x_enc.max()
    assert sim.y_enc.min() <= sim.y_img.min()
    assert sim.y_img.max() <= sim.y_enc.max()


@pytest.mark.parametrize("approach", ["abs", "rel"])
def test_both_noise_definitions(approach):
    data = simulate(approach=approach, lambda_noise=0.1, downsample=20)
    assert data.adata.shape == (20, 24)


def test_seeded_simulation_is_reproducible(sim):
    torch.manual_seed(123)  # the global torch state must not matter
    np.testing.assert_array_equal(simulate().adata.X, sim.adata.X)
    assert not np.array_equal(simulate(seed=8).adata.X, sim.adata.X)
