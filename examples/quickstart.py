"""Simulate tag counts, fit the model and compare position errors with the known truth."""

import numpy as np
import scvi

from diffusionVAE import DiffusionVI, make_test_data

scvi.settings.seed = 0  # seeds the training; make_test_data has its own seed

# Simulate 400 cells on a 16 x 16 array whose spots each carry two of 32 tags.
# Neighbouring spots are 2 units apart.
test = make_test_data(
    diffusion_constant=1.0,
    scale=200.0,
    lambda_noise=0.5,
    n_labels=32,
    max_n_spots=16,
    fit_to_array=True,
    fit_margin=0.05,
    downsample=400,
    plot=False,
)
adata = test.adata  # cells x tags count matrix
truth = np.column_stack([test.x_img, test.y_img])

# Fit the model, using the encoding of the array that was simulated.
DiffusionVI.setup_anndata(adata)
model = DiffusionVI(
    adata,
    spot_encoding=test.encodings,
    spot_xpos=test.x_enc,
    spot_ypos=test.y_enc,
    method="MLE",
)
model.train(
    max_epochs=30,
    plan_kwargs={"lr": 1e-2},
    accelerator="cpu",
    enable_progress_bar=False,
)

# Position estimates, each of shape (n_cells, 2).
latents = model.get_latent_representation(refine="local_grid")
estimates = {
    "xy_map (posterior mean on the grid)": latents["xy_map"],
    "xy_mle (posterior mode on the grid)": latents["xy_mle"],
    "xy_refine (sub-grid refinement)": latents["xy_refine"],
    "simple (spot of the two top tags)": model.get_simple_position_estimate(),
}

# The simple estimate leaves some cells unassigned (NaN), so compare the cells it did assign.
assigned = ~np.isnan(estimates["simple (spot of the two top tags)"][:, 0])
print(f"median tags per cell: {np.median(adata.X.sum(axis=1)):.0f}")
print(f"median position error on {assigned.sum()} of {adata.n_obs} cells (spot spacing is 2):")
for name, xy in estimates.items():
    error = np.linalg.norm(xy - truth, axis=1)
    print(f"  {name:<37}{np.median(error[assigned]):.2f}")

# Precision without knowing the truth: localise two random halves of each cell's counts.
split = model.get_split_half_error(seed=0)
print(f"median split-half error (xy_refine): {np.median(split['split_half_error']):.2f}")
