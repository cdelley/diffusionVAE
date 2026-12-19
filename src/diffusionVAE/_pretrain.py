"""Pretraining utilities for the amortised position encoder.

Two complementary supervised signals are provided so they can be ablated:

* **synthetic** -- :func:`simulate_position_batch` draws random positions and
  generates tag counts through the physical decoder, giving ground-truth
  ``(counts, position)`` pairs with intrinsic Poisson / library-size / noise /
  diffusion-constant augmentation.
* **distillation** -- :func:`grid_distillation_targets` turns the analytic grid
  posterior of a trained grid model into a continuous Gaussian
  ``(mean, covariance)`` per cell (via :func:`fit_posterior_gaussian`), which the
  encoder can match. This needs no ground truth, so it also works on real data
  and closes the synthetic->real domain gap. The per-cell fit residual doubles
  as a multimodality diagnostic.

The actual optimisation loop lives in :meth:`DiffusionVI.pretrain_encoder`.
"""

from collections.abc import Callable

import numpy as np
import torch
from scvi import REGISTRY_KEYS
from torch.distributions import MultivariateNormal


def registered_counts(model, adata=None, indices=None) -> np.ndarray:
    """Return the counts registered by ``setup_anndata`` (``X`` or a layer) as a dense array."""
    adata = model._validate_anndata(adata)
    counts = model.get_anndata_manager(adata, required=True).get_from_registry(
        REGISTRY_KEYS.X_KEY
    )
    if indices is not None:
        counts = counts[np.asarray(indices)]
    if hasattr(counts, "toarray"):
        counts = counts.toarray()
    return np.asarray(counts)


def encoder_input(module, counts: torch.Tensor, diff_const) -> torch.Tensor:
    """Build the encoder input ``log(1 + counts)``, optionally conditioned on D.

    Mirrors the conditioning applied inside :meth:`DiffusionModuleVB.inference`
    so pretraining and inference see identical inputs.
    """
    x_ = torch.log1p(counts)
    if module.condition_on_D:
        d = torch.as_tensor(diff_const, dtype=x_.dtype, device=x_.device)
        log_d = torch.log(d.clamp_min(module.dist_eps)).reshape(1, 1).expand(x_.shape[0], 1)
        x_ = torch.cat([x_, log_d], dim=-1)
    return x_


def as_mvn(dist) -> MultivariateNormal:
    """Coerce a diagonal :class:`Normal` or a :class:`MultivariateNormal` to MVN."""
    if isinstance(dist, MultivariateNormal):
        return dist
    cov = torch.diag_embed(dist.variance)
    return MultivariateNormal(dist.mean, covariance_matrix=cov)


def bbox_of(module) -> tuple[float, float, float, float]:
    """Return ``(xmin, xmax, ymin, ymax)`` of the array spots."""
    return (
        float(module.encoding_x.min()),
        float(module.encoding_x.max()),
        float(module.encoding_y.min()),
        float(module.encoding_y.max()),
    )


@torch.no_grad()
def simulate_position_batch(
    module,
    batch_size: int,
    bbox: tuple[float, float, float, float],
    D_sampler: Callable[[], torch.Tensor],
    epsilon_sampler: Callable[[int], torch.Tensor],
    libsize_sampler: Callable[[int], torch.Tensor],
    device: torch.device | str = "cpu",
) -> dict:
    """Simulate a batch of ``(counts, true_xy)`` pairs through the physical decoder.

    A single diffusion constant is drawn per batch (so pretraining sweeps a wide
    range of D across steps); noise fractions and library sizes are drawn per
    cell. Poisson sampling inside :meth:`DiffusionModuleVB.generative` supplies
    the count noise. Returns a dict with ``counts`` (B, n_tags), ``true_xy``
    (B, 2), the scalar ``D``, ``epsilon`` (B,) and ``scale`` (B, 1).
    """
    xmin, xmax, ymin, ymax = bbox
    true_xy = torch.empty(batch_size, 2, device=device)
    true_xy[:, 0].uniform_(xmin, xmax)
    true_xy[:, 1].uniform_(ymin, ymax)

    D = torch.as_tensor(D_sampler(), dtype=torch.float32, device=device).reshape(())
    epsilon = epsilon_sampler(batch_size).to(device).reshape(batch_size)
    scale = libsize_sampler(batch_size).to(device).reshape(batch_size, 1)

    out = module.generative(
        z=true_xy,
        diff_const=D,
        noise_epsilon=epsilon,
        scale=scale,
        lambda_noise=module.normalized_noise_dist,
        precomputed_distances=None,
    )
    return {
        "counts": out["expected_counts"].to(device),
        "true_xy": true_xy,
        "D": D,
        "epsilon": epsilon,
        "scale": scale,
    }


def twoD_Gaussian(xy, amplitude, xo, yo, sigma_x, sigma_y, theta, offset):
    """Rotated 2D Gaussian (as in the scSpatialGenomics analysis code)."""
    x, y = xy
    xo = float(xo)
    yo = float(yo)
    a = (np.cos(theta) ** 2) / (2 * sigma_x**2) + (np.sin(theta) ** 2) / (2 * sigma_y**2)
    b = -(np.sin(2 * theta)) / (4 * sigma_x**2) + (np.sin(2 * theta)) / (4 * sigma_y**2)
    c = (np.sin(theta) ** 2) / (2 * sigma_x**2) + (np.cos(theta) ** 2) / (2 * sigma_y**2)
    g = offset + amplitude * np.exp(
        -(a * ((x - xo) ** 2) + 2 * b * (x - xo) * (y - yo) + c * ((y - yo) ** 2))
    )
    return g.ravel()


def fit_posterior_gaussian(logpostprob, x_test, y_test, nx, ny, depth=6):
    """Fit a continuous Gaussian to one cell's grid log-posterior.

    Reshapes the flat ``logpostprob`` to the ``(ny, nx)`` grid, fits a rotated
    2D Gaussian around the peak, and maps the fitted mean/covariance back to
    physical coordinates. Sub-grid localisation means a *coarse* grid still
    yields a continuous target.

    Returns ``(mean_xy (2,), cov (2, 2), fit_residual)``. On failure (peak too
    close to the border or non-converging fit) returns the argmax position, a
    NaN covariance, and ``inf`` residual.
    """
    import scipy.optimize as opt

    x_test = np.asarray(x_test).reshape(ny, nx)
    y_test = np.asarray(y_test).reshape(ny, nx)
    cell = np.asarray(logpostprob).reshape(ny, nx)
    iy, ix = np.unravel_index(np.argmax(cell), cell.shape)
    argmax_xy = np.array([x_test[iy, ix], y_test[iy, ix]])

    dx = (x_test.max() - x_test.min()) / max(nx - 1, 1)
    dy = (y_test.max() - y_test.min()) / max(ny - 1, 1)

    focus = cell[iy - depth : iy + depth + 1, ix - depth : ix + depth + 1]
    if focus.shape != (2 * depth + 1, 2 * depth + 1):
        return argmax_xy, np.full((2, 2), np.nan), np.inf

    gx, gy = np.meshgrid(np.arange(focus.shape[1]), np.arange(focus.shape[0]))
    p0 = [focus.max() - focus.min(), depth, depth, 1.0, 1.0, 0.0, focus.min()]
    bounds = (
        [0, depth / 2, depth / 2, 0.1, 0.1, -np.pi / 4, -np.inf],
        [np.inf, depth * 1.5, depth * 1.5, depth, depth, np.pi / 4, 0],
    )
    try:
        popt, _ = opt.curve_fit(
            twoD_Gaussian, (gx, gy), focus.ravel(), p0=p0, bounds=bounds, maxfev=5000
        )
    except (RuntimeError, ValueError):
        return argmax_xy, np.full((2, 2), np.nan), np.inf

    _, xo, yo, sigma_x, sigma_y, theta, _ = popt
    mean_x = x_test.min() + ((ix - depth) + xo) * dx
    mean_y = y_test.min() + ((iy - depth) + yo) * dy

    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    cov_pix = rot @ np.diag([sigma_x**2, sigma_y**2]) @ rot.T
    scale_mat = np.diag([dx, dy])
    cov = scale_mat @ cov_pix @ scale_mat

    fitted = twoD_Gaussian((gx, gy), *popt).reshape(focus.shape)
    residual = float(np.sqrt(np.mean((focus - fitted) ** 2)))
    return np.array([mean_x, mean_y]), cov, residual


def refine_positions_gaussian(logpostprob, x_test, y_test, depth=6):
    """Sub-grid (super-resolution) position + uncertainty by Laplace/Gaussian peak fit.

    Fits a local 2D Gaussian to each cell's grid log-posterior peak (see
    :func:`fit_posterior_gaussian`) and returns the fitted peak (a sub-grid MAP),
    the positional uncertainty (root-trace of the fitted covariance), and the fit
    residual. Cells whose fit fails (border peak / non-convergent) fall back to the
    grid argmax with a NaN uncertainty, flagging them via a non-finite residual.

    Parameters
    ----------
    logpostprob
        Per-cell grid log-posterior, shape ``(n_cells, n_grid)``.
    x_test, y_test
        Flat grid coordinates (``module.x_test`` / ``module.y_test``).
    depth
        Half-width of the fit window; auto-clamped to fit the grid.

    Returns
    -------
    xy : ndarray ``(n_cells, 2)`` — fitted peak positions.
    err : ndarray ``(n_cells,)`` — positional uncertainty (NaN where the fit failed).
    residual : ndarray ``(n_cells,)`` — fit residual (inf where the fit failed).
    """
    logpostprob = np.asarray(logpostprob)
    x_test = np.asarray(x_test)
    y_test = np.asarray(y_test)
    nx = len(np.unique(x_test))
    ny = len(np.unique(y_test))
    depth = max(2, min(depth, (min(nx, ny) - 1) // 2))

    n = logpostprob.shape[0]
    xy = np.empty((n, 2))
    err = np.empty(n)
    residual = np.empty(n)
    for i, row in enumerate(logpostprob):
        m, cov, r = fit_posterior_gaussian(row, x_test, y_test, nx, ny, depth=depth)
        xy[i] = m
        err[i] = np.sqrt(np.trace(cov)) if np.isfinite(cov).all() else np.nan
        residual[i] = r
    return xy, err, residual


def grid_distillation_targets(
    model, adata=None, indices=None, method="moments", depth=6, batch_size=None
) -> dict:
    """Turn a trained grid model's posterior into per-cell Gaussian targets.

    Runs the grid model to obtain the per-cell log-posterior over the lattice
    and reduces it to a ``(mean, covariance)`` per cell that the student encoder
    can be distilled against, plus the aligned count matrix.

    Parameters
    ----------
    method
        ``"moments"`` (default) uses the exact posterior mean and covariance over
        the grid -- accurate, sub-grid, and robust. ``"gaussian_fit"`` fits a
        rotated 2D Gaussian to the posterior peak (see
        :func:`fit_posterior_gaussian`); its per-cell ``fit_residual`` doubles as
        a multimodality diagnostic (large => poor single-Gaussian fit) but it is
        unreliable on coarse grids, so prefer ``"moments"`` for distillation.
    depth
        Half-width of the fit window for ``method="gaussian_fit"``.

    Returns ``{counts (N, n_tags), mean_xy (N, 2), cov (N, 2, 2),
    fit_residual (N,), diff_const}``.
    """
    module = model.module
    if module.position_inference != "grid":
        raise ValueError("grid_distillation_targets requires a grid-mode teacher model.")

    adata = model._validate_anndata(adata)
    latents = model.get_latent_representation(
        adata=adata, indices=indices, logpostprob_output=True, batch_size=batch_size
    )
    logpostprob = latents["logpostprob"]  # (N, n_grid)
    diff_const = float(np.ravel(latents["diffusion_constant"])[0])

    x_test = module.x_test.cpu().numpy()
    y_test = module.y_test.cpu().numpy()

    counts = registered_counts(model, adata, indices)

    if method == "moments":
        xy = np.stack([x_test, y_test], axis=1)              # (n_grid, 2)
        post = np.exp(logpostprob)                            # (N, n_grid)
        post /= post.sum(1, keepdims=True)
        means = post @ xy                                    # (N, 2)
        diff = xy[None] - means[:, None]                     # (N, n_grid, 2)
        covs = np.einsum("ng,ngi,ngj->nij", post, diff, diff)  # (N, 2, 2)
        residuals = np.sqrt(np.einsum("nii->n", covs))       # posterior spread
    elif method == "gaussian_fit":
        nx = len(np.unique(x_test))
        ny = len(np.unique(y_test))
        depth = max(2, min(depth, (min(nx, ny) - 1) // 2))
        means, covs, residuals = [], [], []
        for row in logpostprob:
            m, c, r = fit_posterior_gaussian(row, x_test, y_test, nx, ny, depth=depth)
            means.append(m)
            covs.append(c)
            residuals.append(r)
        means, covs, residuals = np.stack(means), np.stack(covs), np.array(residuals)
    else:
        raise ValueError(f"method must be 'moments' or 'gaussian_fit', got {method!r}")

    return {
        "counts": torch.tensor(counts, dtype=torch.float32),
        "mean_xy": torch.tensor(np.asarray(means), dtype=torch.float32),
        "cov": torch.tensor(np.asarray(covs), dtype=torch.float32),
        "fit_residual": np.asarray(residuals),
        "diff_const": diff_const,
    }


def make_default_samplers(model, D_range=None, epsilon_range=None, libsize_range=None):
    """Build ``(D_sampler, epsilon_sampler, libsize_sampler)`` for pretraining.

    Defaults: D from the module's diffusion prior, epsilon from its noise prior,
    library size resampled from the real data's per-cell totals (matching the
    observed depth distribution). Ranges override with uniform sampling.
    """
    module = model.module

    def _uniform(shape, lo, hi):
        # torch.uniform_ is undefined (returns NaN) when lo == hi.
        if hi <= lo:
            return torch.full(shape, float(lo))
        return torch.empty(shape).uniform_(lo, hi)

    if D_range is None:
        def D_sampler():
            return module.prior_diffusion.sample()
    else:
        def D_sampler():
            return _uniform((), *D_range)

    if epsilon_range is None:
        def epsilon_sampler(n):
            return module.prior_noise.sample((n,))
    else:
        def epsilon_sampler(n):
            return _uniform((n,), *epsilon_range)

    if libsize_range is None:
        totals = registered_counts(model).sum(axis=1).astype(np.float32)
        def libsize_sampler(n):
            return torch.tensor(np.random.choice(totals, size=n))
    else:
        def libsize_sampler(n):
            return _uniform((n,), *libsize_range)

    return D_sampler, epsilon_sampler, libsize_sampler
