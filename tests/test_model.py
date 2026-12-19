import numpy as np
import pytest

from diffusionVAE import DiffusionVI


def median_error(xy, truth):
    return np.median(np.linalg.norm(xy - truth, axis=1))


@pytest.fixture(scope="module")
def latents(trained):
    return trained.get_latent_representation(refine="local_grid", logpostprob_output=True)


def test_recovers_positions_better_than_baselines(trained, latents, sim, truth):
    centre = np.array([[np.mean(sim.x_enc), np.mean(sim.y_enc)]])
    assert median_error(latents["xy_map"], truth) < 0.25 * median_error(centre, truth)

    # Top-two-tag spot assignment, compared on the cells it assigns.
    simple = trained.get_simple_position_estimate()
    ok = ~np.isnan(simple[:, 0])
    assert ok.sum() > 100
    refined_error = median_error(latents["xy_refine"][ok], truth[ok])
    assert refined_error < 0.75 * median_error(simple[ok], truth[ok])


def test_definitions_of_position_outputs(trained, latents):
    """xy_map is the posterior mean, xy_mle the mode, xy_err the posterior spread."""
    grid = trained.module.xy_grid.numpy()
    post = np.exp(latents["logpostprob"])
    mean = post @ grid
    variance = post @ grid**2 - mean**2
    np.testing.assert_allclose(post.sum(axis=1), 1, atol=1e-3)
    np.testing.assert_allclose(latents["xy_map"], mean, atol=1e-2)
    np.testing.assert_array_equal(latents["xy_mle"], grid[post.argmax(axis=1)])
    np.testing.assert_allclose(latents["xy_err"] ** 2, variance.sum(axis=1), atol=1e-2)


def test_simple_estimate_needs_no_training(sim):
    DiffusionVI.setup_anndata(sim.adata)
    model = DiffusionVI(sim.adata, sim.encodings, sim.x_enc, sim.y_enc)
    assert model.get_simple_position_estimate().shape == (sim.adata.n_obs, 2)


def test_save_and_reload(trained, latents, tmp_path):
    trained.save(str(tmp_path / "model"), save_anndata=True)
    loaded = DiffusionVI.load(str(tmp_path / "model"), accelerator="cpu")
    reloaded = loaded.get_latent_representation(refine="local_grid")
    for key in ("xy_map", "xy_mle", "xy_err", "xy_refine", "noise_epsilon"):
        np.testing.assert_allclose(reloaded[key], latents[key], rtol=1e-5, atol=1e-5)


def test_split_half_error(trained, latents, truth):
    result = trained.get_split_half_error(seed=0)
    error = result["split_half_error"]
    assert error.shape == (len(truth),)
    assert result["xy_half1"].shape == result["xy_half2"].shape == (len(truth), 2)
    np.testing.assert_allclose(
        error, np.linalg.norm(result["xy_half1"] - result["xy_half2"], axis=1) / 2
    )
    # On simulated data, precision should be of the same order as the true error.
    true_error = median_error(latents["xy_refine"], truth)
    assert 0.5 * true_error < np.median(error) < 2 * true_error
    again = trained.get_split_half_error(seed=0)
    np.testing.assert_array_equal(again["split_half_error"], error)


def test_split_half_rejects_non_integer_counts(trained, sim):
    adata = sim.adata.copy()
    adata.X = adata.X + 0.5
    with pytest.raises(ValueError):
        trained.get_split_half_error(adata=adata)
