r"""Ablation: amortised position encoder vs the brute-force grid.

Compares, on a synthetic slide where the ground-truth cell positions are known
and lie within the array, the position error of:

  * ``simple``     -- top-2-tag spot assignment (baseline, no model)
  * ``grid``       -- brute-force grid marginalisation (the existing method)
  * ``no_pretrain``-- encoder fine-tuned from scratch (the original failure mode)
  * ``synthetic``  -- encoder supervised-pretrained on decoder-simulated data
  * ``distill``    -- encoder distilled from the grid teacher's posterior (moments)
  * ``both``       -- synthetic + distillation losses summed every step
  * ``sequential`` -- synthetic pretraining, then distillation (the best combination)

Reports RMSE vs ground truth and vs the grid, plus wall-clock per method, and
(unless --no-plot) writes a scatter + bar figure next to this script.

See ``encoder_pretraining_notes.md`` for the design rationale and the empirical
findings (coordinate normalisation, noise matching, the distill mean-MSE fix for
fringe shrinkage, why distill beats synthetic, etc.).

Run (CPU is fine)::

    python examples/encoder_pretraining_ablation.py            # quick
    # realistic 192-tag / 64x64 array, one grid point per spot:
    python examples/encoder_pretraining_ablation.py \
        --n-labels 192 --max-spots 64 --oversampling 1 \
        --layer-dims 256,64 --noise-max 0.05 --steps 4000 --finetune 0
"""

import argparse
import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")
# Reduce CUDA fragmentation for the memory-heavy grid (batch x n_grid x n_tags).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import matplotlib

matplotlib.use(os.environ["MPLBACKEND"])
import matplotlib.pyplot as plt
import numpy as np
import scvi
import torch

from diffusionVAE import DiffusionVI, grid_distillation_targets, make_test_data


def rmse(a, b):
    """Return the mean Euclidean distance between two sets of positions."""
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(1)).mean())


def fit_encoder(adata, t, *, signal, teacher=None, steps, finetune, seed,
                layer_dims=None, **pre_kw):
    """Build an encoder model, (optionally) pretrain, then ELBO fine-tune.

    Returns ``(model, xy_pre, xy_post, secs)`` where ``xy_pre`` is the position
    estimate straight after pretraining (None if no pretraining) and ``xy_post``
    is after ELBO fine-tuning -- so pretraining vs fine-tuning can be compared.
    """
    scvi.settings.seed = seed
    model = DiffusionVI(adata, t.encodings, t.x_enc, t.y_enc, method="MLE",
                        position_inference="encoder", layer_dims=layer_dims)
    t0 = time.time()
    xy_pre = None
    if signal == "sequential":
        # First a robust synthetic init over the whole array, then sharpen to the
        # grid's de-noised posterior mean. Beats simultaneous "both" (whose noisier
        # synthetic loss competes with the distillation every step).
        half = max(steps // 2, 1)
        model.pretrain_encoder(signal="synthetic", teacher_model=teacher, n_steps=half,
                               log_every=half, **pre_kw)
        model.pretrain_encoder(signal="distill", teacher_model=teacher, n_steps=half,
                               log_every=half, **pre_kw)
        xy_pre = model.get_latent_representation()["xy_map"]
    elif signal is not None:
        model.pretrain_encoder(signal=signal, teacher_model=teacher, n_steps=steps,
                               log_every=max(steps // 2, 1), **pre_kw)
        xy_pre = model.get_latent_representation()["xy_map"]
    if finetune:
        model.train(max_epochs=finetune, gradient_clip_val=1.0,
                    plan_kwargs={"lr": 1e-3}, check_val_every_n_epoch=finetune)
    xy_post = model.get_latent_representation()["xy_map"]
    return model, xy_pre, xy_post, time.time() - t0


def main():
    """Run the ablation from the command line."""
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=1200)
    p.add_argument("--n-labels", type=int, default=96)
    p.add_argument("--max-spots", type=int, default=32)
    p.add_argument("--diffusion", type=float, default=1.0)
    p.add_argument("--scale", type=float, default=100.0)
    p.add_argument("--steps", type=int, default=2000, help="pretraining steps")
    p.add_argument("--finetune", type=int, default=50, help="ELBO fine-tune epochs")
    p.add_argument("--grid-epochs", type=int, default=60)
    p.add_argument("--oversampling", type=float, default=1)
    p.add_argument("--grid-batch", type=int, default=0,
                   help="grid minibatch size (0 = auto-size to bound VRAM)")
    p.add_argument("--layer-dims", type=str, default="",
                   help="encoder layer widths, e.g. '256,64' (default uses the model's)")
    p.add_argument("--noise-max", type=float, default=0.05,
                   help="max noise fraction in synthetic augmentation (match the data)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    layer_dims = [int(x) for x in args.layer_dims.split(",")] if args.layer_dims else None

    scvi.settings.seed = args.seed

    # ----- data: ground truth on the array, informative counts -----------------
    t = make_test_data(
        diffusion_constant=args.diffusion, scale=args.scale, n_labels=args.n_labels,
        max_n_spots=args.max_spots, approach="abs", downsample=args.cells,
        fit_to_array=True, fit_margin=0.05, plot=False,
        radius=3, radius_circle1=6, radius_circle2=4, radius_circle3=2,
        num_points=args.cells, num_points_circle1=args.cells // 2,
        num_points_circle2=args.cells // 3, num_points_circle3=args.cells // 4,
    )
    adata = t.adata
    gt = np.stack([t.x_img, t.y_img], axis=1)
    DiffusionVI.setup_anndata(adata, batch_key="batch")
    span = float(np.hypot(t.x_enc.max() - t.x_enc.min(), t.y_enc.max() - t.y_enc.min()))
    print(f"cells={adata.n_obs} tags={adata.n_vars} counts/cell~{adata.X.sum(1).mean():.0f} "
          f"array-span={span:.1f} random-RMSE~{span / np.sqrt(6):.2f}\n")

    results = {}      # name -> dict(pred, rmse_gt, rmse_grid, secs)
    preds = {}

    # ----- baselines: simple + grid teacher ------------------------------------
    grid = DiffusionVI(adata, t.encodings, t.x_enc, t.y_enc, method="MLE",
                       grid_oversampling=args.oversampling)
    # Cap the grid batch: its likelihood tensor is batch x n_grid x n_tags, which
    # blows up VRAM on fine grids / many tags (the encoder is batch x n_tags and
    # is unaffected). Keep one copy under ~0.3 GB, with a few intermediates.
    n_grid = int(grid.module.xy_grid.shape[0])
    grid_bs = args.grid_batch or max(4, int(3e8 / (n_grid * adata.n_vars * 4)))
    print(f"grid: {n_grid} points x {adata.n_vars} tags -> grid batch_size={grid_bs}")
    tg0 = time.time()
    grid.train(max_epochs=args.grid_epochs, batch_size=grid_bs, gradient_clip_val=1.0,
               plan_kwargs={"lr": 1e-2}, check_val_every_n_epoch=args.grid_epochs)
    grid_secs = time.time() - tg0
    grid_xy = grid.get_latent_representation(batch_size=grid_bs)["xy_map"]
    preds["grid"] = grid_xy
    results["grid"] = {"rmse_gt": rmse(grid_xy, gt), "rmse_grid": 0.0, "secs": grid_secs}

    simple = grid.get_simple_position_estimate()
    ok = ~np.isnan(simple[:, 0])
    preds["simple"] = simple
    results["simple"] = {"rmse_gt": rmse(simple[ok], gt[ok]),
                         "rmse_grid": rmse(simple[ok], grid_xy[ok]), "secs": 0.0}

    # teacher diagnostics: posterior spread (moments) + multimodality (gaussian_fit)
    spread = grid_distillation_targets(grid, method="moments", batch_size=grid_bs)["fit_residual"]
    mm = grid_distillation_targets(grid, method="gaussian_fit", depth=4,
                                   batch_size=grid_bs)["fit_residual"]
    finmm = np.isfinite(mm)
    print(f"teacher posterior spread median={np.median(spread):.2f}; "
          f"single-Gaussian fit ok for {finmm.sum()}/{len(mm)} cells "
          f"(multimodality diagnostic)\n")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ----- encoder variants -----------------------------------------------------
    # Match the augmentation to the test data: noise fraction up to --noise-max
    # (the default Beta(1,1) prior would train on up to 100% noise, far noisier
    # than this clean test set, which badly hurts the synthetic encoder).
    aug = {"l1_weight": 0.5, "D_range": (args.diffusion * 0.8, args.diffusion * 1.2),
           "epsilon_range": (0.0, args.noise_max),
           "libsize_range": (args.scale * 0.5, args.scale * 1.5)}
    variants = [
        ("no_pretrain", {"signal": None}),
        ("synthetic", dict(signal="synthetic", **aug)),
        ("distill", {"signal": "distill", "teacher": grid, "teacher_batch_size": grid_bs}),
        ("both", dict(signal="both", teacher=grid, teacher_batch_size=grid_bs, **aug)),
        ("sequential", dict(signal="sequential", teacher=grid,
                            teacher_batch_size=grid_bs, **aug)),
    ]
    for name, kw in variants:
        model, xy_pre, xy_post, secs = fit_encoder(
            adata, t, steps=args.steps, finetune=args.finetune, seed=args.seed,
            layer_dims=layer_dims, **kw)
        preds[name] = xy_post
        results[name] = {
            "rmse_gt": rmse(xy_post, gt), "rmse_grid": rmse(xy_post, grid_xy), "secs": secs,
            "rmse_pre": (rmse(xy_pre, gt) if xy_pre is not None else float("nan")),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----- report ---------------------------------------------------------------
    # rmse_pre is the encoder straight after pretraining; rmse_gt is after ELBO
    # fine-tuning. On this fully-synthetic benchmark there is no sim->real gap,
    # so fine-tuning often drifts the encoder; on real data it adapts it.
    print(f"{'method':<12}{'RMSE pre-FT':>13}{'RMSE post-FT':>14}"
          f"{'vs grid':>10}{'time (s)':>10}")
    for name in ["simple", "grid", "no_pretrain", "synthetic", "distill", "both", "sequential"]:
        r = results[name]
        pre = "  -  " if np.isnan(r.get("rmse_pre", float("nan"))) else f"{r['rmse_pre']:.3f}"
        print(f"{name:<12}{pre:>13}{r['rmse_gt']:>14.3f}{r['rmse_grid']:>10.3f}"
              f"{r['secs']:>10.1f}")

    if args.no_plot:
        return
    order = ["simple", "grid", "no_pretrain", "synthetic", "distill", "both", "sequential"]
    fig, axes = plt.subplots(2, len(order), figsize=(3 * len(order), 6))
    for j, name in enumerate(order):
        ax = axes[0, j]
        ax.scatter(t.x_enc, t.y_enc, s=8, marker="+", c="k", alpha=0.4)
        ax.scatter(gt[:, 0], gt[:, 1], s=6, c="0.6", label="GT")
        xy = preds[name]
        ax.scatter(xy[:, 0], xy[:, 1], s=6, c="C3", label="pred")
        ax.set_title(f"{name}\nRMSE(GT)={results[name]['rmse_gt']:.2f}")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        # GT->pred residual lines for a subsample
        sub = np.random.RandomState(0).choice(len(gt), min(40, len(gt)), replace=False)
        for i in sub:
            ax.plot([gt[i, 0], xy[i, 0]], [gt[i, 1], xy[i, 1]], c="C0", lw=0.3, alpha=0.5)
    gs = axes[1, 0].get_gridspec()
    for ax in axes[1, :]:
        ax.remove()
    axbar = fig.add_subplot(gs[1, :])
    axbar.bar(list(order), [results[n]["rmse_gt"] for n in order], color="C3")
    axbar.axhline(span / np.sqrt(6), ls="--", c="k", label="random guess")
    axbar.set_ylabel("RMSE vs ground truth")
    axbar.legend()
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoder_ablation.png")
    fig.savefig(out, dpi=120)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
