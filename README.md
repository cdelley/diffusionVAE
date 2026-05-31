# diffusionVAE

A variational inference method for spatial single-cell genomics using diffusion-based spatial encoding.

## Overview

diffusionVAE models cell positions in spatial barcoding arrays by treating molecular diffusion from spotted array positions as the generative process for observed tag counts. Each spot releases molecules that diffuse according to Fick's law; the expected tag-count profile at any candidate cell position is computed analytically over the full spatial grid. Training optimises the diffusion constant and a per-cell noise fraction jointly with a neural-network encoder.

Two inference modes are supported:

- **MLE** — Maximum likelihood estimation. A single global diffusion constant is optimised directly; per-cell noise fractions are predicted by a small neural network.
- **VB** — Variational Bayes. The diffusion constant is treated as a latent variable with a `LogNormal` prior; the noise fraction has a `Beta` prior; amortised variational inference is used for both.

## Installation

```bash
pip install diffusionVAE
```

Development install:

```bash
git clone <repo-url>
cd diffusionVAE
pip install -e ".[dev]"
```

## Quick start

```python
import anndata as ad
from diffusionVAE import DiffusionVI, make_test_data, encoding_converters

# Generate synthetic test data
test = make_test_data(diffusion_constant=5.0, scale=200.0)
adata = test.adata

# Load spatial encoding from a Scienion print file
enc = encoding_converters.from_scienion_print_file("array_layout.csv", scale=1.0)

# Set up and train the model
DiffusionVI.setup_anndata(adata)
model = DiffusionVI(
    adata,
    spot_encoding=enc["numerical_encoding"],
    spot_xpos=enc["encoding_x_position"],
    spot_ypos=enc["encoding_y_position"],
    layer_dims=[96, 10],
    method="MLE",
)
model.train(max_epochs=200)

# Retrieve position estimates
latents = model.get_latent_representation()
xy_map  = latents["xy_map"]   # (n_cells, 2)  posterior-mean positions
xy_mle  = latents["xy_mle"]   # (n_cells, 2)  MLE positions
xy_err  = latents["xy_err"]   # (n_cells,)    positional uncertainty

# Simple nearest-spot position estimate (no model required)
xy_simple = model.get_simple_position_estimate()
```

## Package structure

```
src/diffusionVAE/
├── _model.py            # DiffusionVI — scvi-tools model class
├── _module.py           # DiffusionModuleVB, DiffusionDecoder, Encoder, NoiseModel
├── _base_components.py  # flexFCLayers — variable-width fully-connected layers
├── _utils.py            # encoding_converters — spatial encoding file I/O
└── _test.py             # make_test_data — synthetic data generator
```

## License

[MIT](LICENSE)
test
