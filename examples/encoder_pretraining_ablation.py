"""Ablation: amortised position encoder vs the brute-force grid.

Compares, on a synthetic slide where the ground-truth cell positions are known
and lie within the array, the position error of:

  * ``simple``     -- top-2-tag spot assignment (baseline, no model)
  * ``grid``       -- brute-force grid marginalisation (the existing method)
  * ``no_pretrain``-- encoder fine-tuned from scratch (the original failure mode)
  * ``synthetic``  -- encoder supervised-pretrained on decoder-simulated data
  * ``distill``    -- encoder distilled from the grid teacher's posterior
  * ``both``       -- synthetic + distillation, then ELBO fine-tuned

Run (CPU is fine)::

    python examples/encoder_pretraining_ablation.py            # quick
    python examples/encoder_pretraining_ablation.py --steps 4000 --cells 400 --finetune 20

Reports RMSE vs ground truth and vs the grid, plus wall-clock per method, and
(unless --no-plot) writes a scatter + bar figure next to this script.
"""

import argparse
import os
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use(os.environ["MPLBACKEND"])
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scvi  # noqa: E402
import torch  # noqa: E402

from diffusionVAE import DiffusionVI, grid_distillation_targets, make_test_data  # noqa: E402


def rmse(a, b):
    return float(np.sqrt(((np.asarray(a) - np.asarray(b)) ** 2).sum(1)).mean())


def fit_encoder(adata, t, *, signal, teacher=None, steps, finetune, seed, **pre_kw):
    """Build an encoder model, (optionally) pretrain, then ELBO fine-tune."""
    scvi.settings.seed = seed
    model = DiffusionVI(adata, t.encodings, t.x_enc, t.y_enc, method="MLE",
                        position_inference="encoder")
    t0 = time.time()
    if signal is not None:
        model.pretrain_encoder(signal=signal, teacher_model=teacher, n_steps=steps,
                               log_every=max(steps // 2, 1), **pre_kw)
    if finetune:
        model.train(max_epochs=finetune, gradient_clip_val=1.0,
                    plan_kwargs={"lr": 1e-3}, check_val_every_n_epoch=finetune)
    return model, time.time() - t0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cells", type=int, default=200)
    p.add_argument("--n-labels", type=int, default=20)
    p.add_argument("--max-spots", type=int, default=8)
    p.add_argument("--diffusion", type=float, default=1.0)
    p.add_argument("--scale", type=float, default=3000.0)
    p.add_argument("--steps", type=int, default=2000, help="pretraining steps")
    p.add_argument("--finetune", type=int, default=10, help="ELBO fine-tune epochs")
    p.add_argument("--grid-epochs", type=int, default=60)
    p.add_argument("--oversampling", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()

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
    tg0 = time.time()
    grid.train(max_epochs=args.grid_epochs, gradient_clip_val=1.0,
               plan_kwargs={"lr": 1e-2}, check_val_every_n_epoch=args.grid_epochs)
    grid_secs = time.time() - tg0
    grid_xy = grid.get_latent_representation()["xy_map"]
    preds["grid"] = grid_xy
    results["grid"] = dict(rmse_gt=rmse(grid_xy, gt), rmse_grid=0.0, secs=grid_secs)

    simple = grid.get_simple_position_estimate()
    ok = ~np.isnan(simple[:, 0])
    preds["simple"] = simple
    results["simple"] = dict(rmse_gt=rmse(simple[ok], gt[ok]),
                             rmse_grid=rmse(simple[ok], grid_xy[ok]), secs=0.0)

    # multimodality diagnostic from the teacher (Gaussian-fit residual)
    diag = grid_distillation_targets(grid, method="gaussian_fit", depth=4)["fit_residual"]
    fin = np.isfinite(diag)
    print(f"teacher single-Gaussian fits: {fin.sum()}/{len(diag)} ok, "
          f"median residual={np.nanmedian(diag[fin]):.2f}\n")

    # ----- encoder variants -----------------------------------------------------
    variants = [
        ("no_pretrain", dict(signal=None)),
        ("synthetic", dict(signal="synthetic", l1_weight=0.5,
                           D_range=(args.diffusion * 0.8, args.diffusion * 1.2),
                           libsize_range=(args.scale * 0.5, args.scale * 1.5))),
        ("distill", dict(signal="distill", teacher=grid)),
        ("both", dict(signal="both", teacher=grid, l1_weight=0.5,
                     D_range=(args.diffusion * 0.8, args.diffusion * 1.2),
                     libsize_range=(args.scale * 0.5, args.scale * 1.5))),
    ]
    for name, kw in variants:
        model, secs = fit_encoder(adata, t, steps=args.steps, finetune=args.finetune,
                                  seed=args.seed, **kw)
        xy = model.get_latent_representation()["xy_map"]
        preds[name] = xy
        results[name] = dict(rmse_gt=rmse(xy, gt), rmse_grid=rmse(xy, grid_xy), secs=secs)

    # ----- report ---------------------------------------------------------------
    print(f"{'method':<12}{'RMSE vs GT':>12}{'RMSE vs grid':>14}{'time (s)':>10}")
    for name in ["simple", "grid", "no_pretrain", "synthetic", "distill", "both"]:
        r = results[name]
        print(f"{name:<12}{r['rmse_gt']:>12.3f}{r['rmse_grid']:>14.3f}{r['secs']:>10.1f}")

    if args.no_plot:
        return
    order = ["simple", "grid", "no_pretrain", "synthetic", "distill", "both"]
    fig, axes = plt.subplots(2, len(order), figsize=(3 * len(order), 6))
    for j, name in enumerate(order):
        ax = axes[0, j]
        ax.scatter(t.x_enc, t.y_enc, s=8, marker="+", c="k", alpha=0.4)
        ax.scatter(gt[:, 0], gt[:, 1], s=6, c="0.6", label="GT")
        xy = preds[name]
        ax.scatter(xy[:, 0], xy[:, 1], s=6, c="C3", label="pred")
        ax.set_title(f"{name}\nRMSE(GT)={results[name]['rmse_gt']:.2f}")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        # GT->pred residual lines for a subsample
        sub = np.random.RandomState(0).choice(len(gt), min(40, len(gt)), replace=False)
        for i in sub:
            ax.plot([gt[i, 0], xy[i, 0]], [gt[i, 1], xy[i, 1]], c="C0", lw=0.3, alpha=0.5)
    gs = axes[1, 0].get_gridspec()
    for ax in axes[1, :]:
        ax.remove()
    axbar = fig.add_subplot(gs[1, :])
    axbar.bar([n for n in order], [results[n]["rmse_gt"] for n in order], color="C3")
    axbar.axhline(span / np.sqrt(6), ls="--", c="k", label="random guess")
    axbar.set_ylabel("RMSE vs ground truth"); axbar.legend()
    fig.tight_layout()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "encoder_ablation.png")
    fig.savefig(out, dpi=120)
    print(f"\nfigure -> {out}")


if __name__ == "__main__":
    main()
