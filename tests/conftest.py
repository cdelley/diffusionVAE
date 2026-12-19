import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
import scvi

from diffusionVAE import DiffusionVI, make_test_data


def simulate(**overrides):
    """Simulate a small array with known cell positions (spot spacing is 2)."""
    kwargs = {
        "diffusion_constant": 1.0,
        "scale": 200.0,
        "lambda_noise": 0.5,
        "n_labels": 24,
        "max_n_spots": 12,
        "fit_to_array": True,
        "fit_margin": 0.05,
        "downsample": 200,
        "plot": False,
    }
    kwargs.update(overrides)
    return make_test_data(**kwargs)


@pytest.fixture(scope="session")
def sim():
    return simulate()


@pytest.fixture(scope="session")
def truth(sim):
    return np.column_stack([sim.x_img, sim.y_img])


def fit(sim, adata=None, layer=None, max_epochs=30, **model_kwargs):
    """Set up and train a grid-mode model on the CPU, with a fixed seed."""
    adata = sim.adata if adata is None else adata
    scvi.settings.seed = 0
    DiffusionVI.setup_anndata(adata, layer=layer)
    model = DiffusionVI(adata, sim.encodings, sim.x_enc, sim.y_enc, **model_kwargs)
    model.train(
        max_epochs=max_epochs,
        plan_kwargs={"lr": 1e-2},
        accelerator="cpu",
        enable_progress_bar=False,
    )
    return model


@pytest.fixture(scope="session")
def trained(sim):
    """Grid-mode model after a short CPU training run."""
    return fit(sim, method="MLE")
