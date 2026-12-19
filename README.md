# diffusionVAE

diffusionVAE recovers the position in the tissue of each nucleus in a spatial single-cell experiment. The tissue sits on an array of printed spots, each carrying a known pair of DNA barcodes (tags). The tags diffuse into nearby nuclei and are sequenced with them, so the mix of tags in a nucleus indicates where it was.

- **Inputs:** a nuclei × tags count matrix (`AnnData`), and the array layout: which two tags each spot carries, and its x and y position.
- **Outputs:** an x, y position for each nucleus with a model-based measure of its spread, an estimated noise fraction for each nucleus, and one diffusion constant for the dataset.

**Status:** research code, alpha. The API may change.

## How it works

Tags spread from each spot by diffusion (Fick's law), so the expected tag counts at any position can be calculated from the array layout. For each nucleus, the model compares the observed counts with the expected counts at every point of a grid over the array. This gives a posterior probability for each grid point. Training fits the diffusion constant and a small neural network that predicts each nucleus's background noise fraction.

There are two ways to fit these parameters:

- **`method="MLE"`** (default) optimises a single diffusion constant directly, regularised by its prior.
- **`method="VB"`** (variational Bayes) fits a `LogNormal` distribution for the diffusion constant and a `Beta` distribution for each noise fraction.

## Installation

The package is not on PyPI. Install it from GitHub:

```bash
pip install git+https://github.com/cdelley/diffusionVAE
```

Development install:

```bash
git clone https://github.com/cdelley/diffusionVAE
cd diffusionVAE
pip install -e ".[dev]"
```

Python 3.10 or later is required, and 3.12 is recommended. Recent scvi-tools releases no longer support Python 3.10, so pip installs an older one there (1.3.3).

## Quick start

This is [`examples/quickstart.py`](examples/quickstart.py). It uses only simulated data and takes about 20 seconds on two CPU cores.

```python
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
```

It ends with:

```text
median tags per cell: 116
median position error on 349 of 400 cells (spot spacing is 2):
  xy_map (posterior mean on the grid)  0.69
  xy_mle (posterior mode on the grid)  0.72
  xy_refine (sub-grid refinement)      0.16
  simple (spot of the two top tags)    0.73
median split-half error (xy_refine): 0.14
```

`xy_map` and `xy_mle` are limited by the grid, which by default has one point per spot. On this easy simulated dataset they are therefore only slightly better than the simple estimate. `refine="local_grid"` recalculates the posterior on a finer grid around the best grid point, which removes that limit. These numbers describe this simulation, not real tissue. The last digit can differ between package versions.

### What the outputs mean

| Key | Meaning |
|---|---|
| `xy_map` | Posterior **mean** position over the grid. Despite the name, it is not the maximum a posteriori (MAP) estimate. |
| `xy_mle` | Posterior **mode**: the most probable grid point. The position prior is uniform, so this is also the maximum-likelihood grid point, given the fitted diffusion constant and noise fraction. |
| `xy_err` | Spread of the grid posterior around `xy_map`: `sqrt(Var[x] + Var[y])`, in the units of the array coordinates. |
| `xy_refine` | Returned when `refine` is set. With `"local_grid"`, the posterior mean on a fine grid around `xy_mle`. |
| `noise_epsilon` | Estimated background noise fraction of each nucleus. |
| `diffusion_constant` | Estimated diffusion constant, in squared coordinate units. |

**`xy_err` is not a calibrated error bar.** It assumes that the model and its fitted parameters are correct, and it ignores the error caused by the grid spacing. Do not read it as a confidence radius. The package has no calibration step.

### Measuring precision without the truth

`get_split_half_error()` splits each nucleus's tag counts at random into two halves, localises each half with the trained model, and returns half the distance between the two estimates. Each half has about half the counts, so this approximates the error at the full count. It measures precision (how much the estimate moves with counting noise), not accuracy: an error shared by both halves, such as a wrong diffusion constant, does not show up. In the quick start the median split-half error was 0.14, against a true median error of 0.16.

By default it compares `xy_refine` with `refine="local_grid"`. Do not use it with `xy_map` or `xy_mle` on a coarse grid: when the posterior is concentrated, both halves land on the same grid point and the error comes out near zero, however far the estimate is from the truth.

`get_simple_position_estimate()` places each nucleus at the spot encoded by its two most abundant tags, or returns `NaN` if no spot carries that pair. It is a method of the model object but uses no fitted parameters, so it can be called before training.

## Loading a real array layout

`encoding_converters.from_scienion_print_file` reads a Scienion print file. The file has no header, and each field describes one spot as `<row>/<column> <tag1>,<tag2>`. Fields are either in double quotes, as in this `.csv` example:

```text
"1/1 1A1,1A2","1/2 1A2,1A10","1/3 1A1,1A10"
"2/1 1A10,1B1","2/2 1A1,1B1","2/3 1A2,1B1"
```

or separated by tabs, without quotes. The loader raises an error if a field doesn't match this pattern or no spots are found.

```python
from diffusionVAE import encoding_converters

enc = encoding_converters.from_scienion_print_file("my_array.csv", scale=1.0)

spot_encoding = enc["numerical_encoding"]  # tag pair of each spot, as column numbers
spot_xpos = enc["encoding_x_position"]  # from the column, centred on 0, times scale
spot_ypos = enc["encoding_y_position"]  # from the row, centred on 0, times scale
```

Pass these three to `DiffusionVI` in place of `test.encodings`, `test.x_enc` and `test.y_enc`. The columns of the count matrix must be in the order given by `enc["str_to_num_convert"]`, which is the natural sort order of the tag names (1A1, 1A2, ..., 1A10).

`scale` is the distance between neighbouring spots. It sets the unit of all positions. The default prior on the diffusion constant expects a value of about 1.

## Amortised position encoder (experimental)

With `position_inference="encoder"`, a neural network predicts each position in a single pass instead of evaluating the whole grid. Training it directly is unstable, so it is pretrained first, on simulated data, on the output of a trained grid model ("distillation"), or both. This continues from the quick start:

```python
encoder_model = DiffusionVI(
    adata,
    test.encodings,
    test.x_enc,
    test.y_enc,
    method="MLE",
    position_inference="encoder",
    layer_dims=[256, 64],
)
# Match epsilon_range to the noise fraction expected in the data.
encoder_model.pretrain_encoder(signal="synthetic", epsilon_range=(0.0, 0.3))
encoder_model.pretrain_encoder(signal="distill", teacher_model=model)
# Warns that the model is untrained, because pretraining does not count as training.
xy = encoder_model.get_latent_representation()["xy_map"]
```

In this mode `xy_map` and `xy_mle` are the same. With its default settings, the [benchmark script](examples/encoder_pretraining_ablation.py) gives a mean distance to the true positions of 0.59 for synthetic-then-distill pretraining, 0.60 for distillation alone and 0.75 for the grid's `xy_map`; without pretraining the encoder fails (34.5). See [the figure](examples/encoder_ablation.png). The ranking depends on count depth and training settings.

## Limitations

- **Large arrays are slow on a CPU.** The cost grows with nuclei × grid points × tags. The default `make_test_data` array has 2304 spots and 96 tags; with its 1150 nuclei, one training epoch took about 6 seconds on two CPU cores.

## Tests

```bash
pip install -e ".[tests]"
pytest
```

The tests use only simulated data and run in under a minute on a CPU.

## Citation

scGPS-seq: preprint in preparation. Until it is available, please cite this repository. Patent: WO2022132645A1.

## History

The approach was first prototyped in 2022 with Yves Delley ([Bayesian_spatial](https://github.com/cdelley/Bayesian_spatial)). It was then developed further over several years, including an earlier implementation inside a fork of scvi-tools, before being rewritten as this standalone scvi-tools model.

## Package structure

```
src/diffusionVAE/
├── _model.py            # DiffusionVI — scvi-tools model class (+ pretrain_encoder)
├── _module.py           # DiffusionModuleVB, DiffusionDecoder, Encoder, NoiseModel
├── _pretrain.py         # encoder pretraining: simulator + grid-distillation targets
├── _base_components.py  # flexFCLayers — variable-width fully-connected layers
├── _utils.py            # encoding_converters — spatial encoding file I/O
└── _test.py             # make_test_data — synthetic data generator
```

## License

[MIT](LICENSE)
