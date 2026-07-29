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

## Amortised position encoder (experimental)

In addition to the default grid marginalisation (`position_inference="grid"`), cell positions can
be inferred by an amortised neural-network encoder (`position_inference="encoder"`) — a single
fast forward pass per cell instead of a `batch × n_grid × n_tags` likelihood evaluation. Direct
ELBO training of the encoder is unstable (rugged posterior), so it is **supervised-pretrained**
first and then optionally ELBO-fine-tuned:

```python
DiffusionVI.setup_anndata(adata, batch_key="batch")

# Train a grid teacher (the gold-standard, used to distill into the encoder)
grid = DiffusionVI(adata, enc["numerical_encoding"], enc["encoding_x_position"],
                   enc["encoding_y_position"], method="MLE")
grid.train(max_epochs=200, gradient_clip_val=1.0)

# Encoder model: pretrain on synthetic data, then sharpen by distilling the grid posterior
enc_model = DiffusionVI(adata, enc["numerical_encoding"], enc["encoding_x_position"],
                        enc["encoding_y_position"], method="MLE",
                        position_inference="encoder", layer_dims=[256, 64])
enc_model.pretrain_encoder(signal="synthetic", epsilon_range=(0.0, 0.05))   # match data noise
enc_model.pretrain_encoder(signal="distill", teacher_model=grid)            # de-noised targets
xy = enc_model.get_latent_representation()["xy_map"]
```

`pretrain_encoder(signal=...)` supports `"synthetic"`, `"distill"`, and `"both"`. The **sequential**
synthetic→distill recipe above is the most accurate, approaching the grid edge-to-centre. See
[`examples/encoder_pretraining_notes.md`](examples/encoder_pretraining_notes.md) for the rationale and
findings, and [`examples/encoder_pretraining_ablation.py`](examples/encoder_pretraining_ablation.py)
for a runnable benchmark.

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
test
