# Amortised position encoder — design notes & findings

This documents the amortised neural-network position encoder added to `DiffusionVI`
(`position_inference="encoder"`), the supervised **pretraining** that makes it work, and the
empirical findings from [`encoder_pretraining_ablation.py`](encoder_pretraining_ablation.py).

## Motivation

The base model infers each cell's 2D slide position by brute-force marginalisation over a fixed
grid (`position_inference="grid"`). This is exact but scales as `batch × n_grid × n_tags`, which
is slow/memory-heavy on fine grids and many tags. The goal is a *physical VAE*: latent = 2D
position, decoder = Fick's-law diffusion (`DiffusionDecoder`), encoder = NN. Training the encoder
directly with the ELBO fails — the count→position posterior is rugged/multimodal and the encoder
collapses to the mean of the modes. The fix is to **supervise the encoder before** any ELBO step:

- **`synthetic`** — simulate `(counts, true_position)` pairs through the decoder and regress
  position (Gaussian-NLL + optional L1). Ground-truth target, broad augmentation.
- **`distill`** — turn a trained grid model's posterior into a per-cell Gaussian
  `(mean, covariance)` target (`grid_distillation_targets`, `method="moments"`) and match it.
  Transductive on the real data; needs no ground truth, so it also closes the sim→real gap.
- **`both`** — sum the two losses; **sequential** — pretrain `synthetic` then continue with
  `distill`.

After pretraining, the standard `model.train()` fine-tunes the whole physical VAE with the ELBO.

## Key findings

### 1. Coordinate normalisation is essential
The encoder predicts in a normalised O(1) space and is affine-mapped to physical coordinates
(`z = center + z_norm · half_span`, `_module.py:_encode_position`). Without it, on a realistic
array spanning ±64 the raw regression targets are huge, and the Gaussian-NLL just **inflates the
variance** instead of moving the mean — the encoder collapses to ~random (RMSE ~50 vs grid 0.76).
With normalisation it learns at any array size. This is a conditioning fix, independent of the prior.

### 2. The spatial prior is already flat across the grid
The ELBO prior is `Normal(center, σ = full_span)`, i.e. `N(0, 2)` in half-span units, so the grid
edges sit at ±0.5σ — the prior is nearly flat across the whole array and barely penalises fringe
cells. It only affects ELBO **fine-tuning**, not the supervised pretraining.

### 3. Augmentation must match the data
The default noise prior is `Beta(1,1)` = Uniform[0,1], i.e. up to 100% background — far noisier
than a clean test set. Matching it (`epsilon_range=(0, 0.05)` / `--noise-max`) roughly halved the
synthetic error at realistic scale (RMSE 9.0 → 4.3). Likewise match `D_range` and `libsize_range`.

### 4. Encoder capacity helps modestly
`layer_dims=[96,10]` is tight for ~192 tags; `[256,64]` is a bit better, `[512,128]` overfits.
Exposed as `--layer-dims`. Capacity is a minor lever compared to (3) and (5).

### 5. `distill` > `synthetic`, and *why* (even on fully synthetic data)
The supervised target (the true position) is a **single noisy draw** from `p(z | counts)` — the
counts are Poisson, so the position is not exactly recoverable. The minimum-MSE estimator is the
posterior mean `E[z|counts]`, which both `synthetic` and `distill` converge to *in the limit*. But
`distill` regresses on the grid's **analytic posterior mean** (a de-noised target), while
`synthetic` regresses on `z_true` (= posterior mean + posterior-spread noise). Same optimum, far
less label noise for `distill` ⇒ faster, lower-variance convergence. The gap therefore **grows as
counts drop** (larger posterior spread = noisier `synthetic` targets): at ~50 counts/cell
`synthetic`≈4.0 vs `distill`≈0.83; at high counts they converge. This is the classic
"distillation = learning from soft/de-noised targets" advantage.

### 6. Fringe shrinkage (cells pulled toward centre) — cause & fix
At low counts the encoder pulled fringe cells inward (the grid does **not** — it is calibrated
edge-to-centre, radial slope 0.999). For `distill` the cause was precise: `KL(teacher‖student)`
weights the mean error by the **inverse student covariance**, so uncertain fringe cells (large
covariance) had their mean error down-weighted and drifted to centre. Fix: add a direct mean-MSE
term, `KL + distill_mean_weight · MSE(means)` (`pretrain_encoder(distill_mean_weight=1.0)`), which
keeps means unbiased while the KL still calibrates the covariance. Radial slope 0.958 → **1.000**,
fringe RMSE 1.6 → 1.1. `synthetic` shrinks for the same inverse-variance reason inside its NLL;
raising `l1_weight` mitigates it but `distill` is the better low-count path.

### 7. Fine-tuning helps real data, not matched synthetic data
On a fully-synthetic benchmark there is no sim→real gap, so the ELBO fine-tune only drifts the
already-correct encoder (and its KL-to-prior can re-introduce mild centre pull). Use few/zero
fine-tune epochs here; on **real** data fine-tuning is what adapts the encoder across the gap.

### 8. Memory & device practicalities
- The grid likelihood tensor is `batch × n_grid × n_tags`; at 192 tags with `oversampling=3`
  (192×192 grid) it OOMs. The ablation auto-caps the grid **cell** batch (results unchanged) and
  sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Use `--oversampling 1` (one grid point
  per spot) for realistic arrays. The encoder is `batch × n_tags` and never has this problem.
- `DiffusionDecoder`'s spot geometry is registered as buffers so it follows the module to the GPU
  (encoder mode computes distances on the fly; grid mode used precomputed distances and hid the bug).
- A small Poisson-rate floor (`clamp_min`) prevents the `obs/rate` gradient from exploding when an
  amortised `z` predicts a near-zero rate; it also fixed a pre-existing grid `train()` divergence.

## Recommendations

- **Low counts / production accuracy:** train a grid teacher, then `distill` (now matches the grid
  edge-to-centre). It is far faster than the grid at inference and beats the `simple` top-2-tag
  baseline once counts drop.
- **No teacher available / robustness across conditions:** `synthetic`, with augmentation matched
  to the data (`--noise-max`, `D_range`, `libsize_range`) and adequate `--layer-dims`.
- **Combining them:** prefer **sequential** (`synthetic` then `distill`) over simultaneous `both`.
  Sequential establishes a robust full-array init, then sharpens to the grid's de-noised posterior
  mean; `both` lets the noisier synthetic loss compete with distillation every step. Sequential
  wins at both count levels and is the closest encoder to the grid:

  | method | scale 100 (~50 counts) RMSE / slope | scale 1000 (~500 counts) RMSE / slope |
  |---|---|---|
  | grid (reference) | 0.78 / 1.000 | 0.78 / 1.000 |
  | synthetic | 3.07 / 0.96 | 1.70 / 1.04 |
  | distill | 1.11 / 0.99 | 1.05 / 0.99 |
  | both | 1.39 / 0.97 | 1.04 / 1.01 |
  | **sequential** | **0.96 / 1.01** | **0.93 / 1.01** |

- Keep ELBO fine-tuning gentle (or off) on clean synthetic data; rely on it for real data.

## Reproduce

```bash
# realistic array (192 tags, 64x64 spots, one grid point per spot)
python examples/encoder_pretraining_ablation.py \
    --n-labels 192 --max-spots 64 --oversampling 1 \
    --layer-dims 256,64 --noise-max 0.05 --steps 4000 --finetune 0

# low-count regime where simple fails and distill shines
python examples/encoder_pretraining_ablation.py \
    --n-labels 96 --max-spots 32 --scale 100 --oversampling 1 \
    --layer-dims 256,64 --steps 3000 --finetune 0
```
