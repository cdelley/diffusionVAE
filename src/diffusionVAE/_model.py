from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
import torch
from anndata import AnnData
from scvi import REGISTRY_KEYS
from scvi.data import AnnDataManager
from scvi.data.fields import (
    CategoricalJointObsField,
    CategoricalObsField,
    LayerField,
    NumericalJointObsField,
    NumericalObsField,
)
from scvi.model.base import BaseModelClass, UnsupervisedTrainingMixin, VAEMixin
from torch.distributions import MultivariateNormal, kl_divergence

from ._module import DiffusionModuleVB, NoiseModel
from ._pretrain import as_mvn as _as_mvn
from ._pretrain import (
    bbox_of,
    encoder_input,
    grid_distillation_targets,
    make_default_samplers,
    refine_positions_gaussian,
    registered_counts,
    simulate_position_batch,
)


class DiffusionVI(VAEMixin, UnsupervisedTrainingMixin, BaseModelClass):
    """Diffusion Model implementation.

    Implements a Variational Inference model for spatial single-cell experiments
    using diffusion-based spatial encoding.

    Parameters
    ----------
    adata : AnnData
        Annotated data matrix.
    spot_encoding : Iterable
        Encoding of the spots in the spatial array.
    spot_xpos : Iterable
        X positions of the spots.
    spot_ypos : Iterable
        Y positions of the spots.
    layer_dims : List[int], default=[96, 10]
        Dimensions of the layers in the neural network.
    grid_oversampling : float, default=1.0
        Oversampling rate for the grid used in spatial encoding.
    method : Optional[Literal["VB", "MLE"]], default="MLE"
        Method for inference, either 'VB' (Variational Bayes) or
        'MLE' (Maximum Likelihood Estimation).
    module_kwargs : dict
        Additional keyword arguments for the diffusion module.
    """

    def __init__(
        self,
        adata: AnnData,
        spot_encoding: Iterable,
        spot_xpos: Iterable,
        spot_ypos: Iterable,
        layer_dims: list[int] = None,
        grid_oversampling: float = 1.0,
        grid_x_offset: float = 0.0,
        grid_y_offset: float = 0.0,
        method: Literal["VB", "MLE"] | None = "MLE",
        position_inference: Literal["grid", "encoder"] = "grid",
        condition_on_D: bool = True,
        full_cov: bool = False,
         **module_kwargs,
    ):
        if layer_dims is None:
            layer_dims = [96, 10]
        super().__init__(adata)

        # params
        self.method = method
        self.position_inference = position_inference
        self.spot_encoding = spot_encoding
        self.spot_xpos = spot_xpos
        self.spot_ypos = spot_ypos

        # the counts registered by setup_anndata (adata.X or the chosen layer)
        counts = self.adata_manager.get_from_registry(REGISTRY_KEYS.X_KEY)
        noise_dist = NoiseModel.get_average(counts)

        self.module = DiffusionModuleVB(
            n_input=self.summary_stats.n_vars,
            layer_dims = layer_dims,
            encodings = spot_encoding,
            encoding_x = spot_xpos,
            encoding_y = spot_ypos,
            grid_approximation = True,
            grid_oversampling = grid_oversampling,
            grid_x_offset = grid_x_offset,
            grid_y_offset = grid_y_offset,
            normalized_noise_dist = noise_dist,
            method = method,
            position_inference = position_inference,
            condition_on_D = condition_on_D,
            full_cov = full_cov,
            **module_kwargs,
        )
        self._model_summary_string = (
            f"Diffusion Model with the following params: \nn_latent: {np.sum(layer_dims)}"
        )
        self.init_params_ = self._get_init_params(locals())

    @classmethod
    def setup_anndata(
        cls,
        adata: AnnData,
        batch_key: str | None = None,
        layer: str | None = None,
        **kwargs,
    ) -> AnnData | None:
        """
        Prepares an AnnData object for use with the DiffusionVI model.

        Parameters
        ----------
        adata : AnnData
            Annotated data matrix to be set up.
        batch_key : Optional[str]
            Key in adata.obs to be used as batch information.
        layer : Optional[str]
            Specifies which layer of the AnnData object to use.
        **kwargs
            Additional keyword arguments passed to the setup method.

        Returns
        -------
        Optional[AnnData]
            The prepared AnnData object, if applicable.
        """
        setup_method_args = cls._get_setup_method_args(**locals())
        anndata_fields = [
            LayerField(REGISTRY_KEYS.X_KEY, layer, is_count_data=True),
            CategoricalObsField(REGISTRY_KEYS.BATCH_KEY, batch_key),
            # Dummy fields required for VAE class.
            CategoricalObsField(REGISTRY_KEYS.LABELS_KEY, None),
            NumericalObsField(REGISTRY_KEYS.SIZE_FACTOR_KEY, None, required=False),
            CategoricalJointObsField(REGISTRY_KEYS.CAT_COVS_KEY, None),
            NumericalJointObsField(REGISTRY_KEYS.CONT_COVS_KEY, None),
        ]
        adata_manager = AnnDataManager(
            fields=anndata_fields, setup_method_args=setup_method_args
        )
        adata_manager.register_fields(adata, **kwargs)
        cls.register_manager(adata_manager)

    @torch.inference_mode()
    def get_latent_representation(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        give_mean: bool = True,
        mc_samples: int = 5000,
        batch_size: int | None = None,
        return_dist: bool = False,
        set_diff_const: float | None = None,
        set_noise_epsilon: float | None = None,
        logpostprob_output: bool = False,
        refine: Literal["gaussian", "local_grid"] | None = None,
        refine_depth: int = 6,
        refine_window: float = 2.0,
        refine_res: int = 27,
        refine_window_units: Literal["coarse", "physical"] = "coarse",
    ) -> dict:
        """
        Computes the latent representation of cells.

        Parameters
        ----------
        adata : Optional[AnnData]
            Annotated data matrix. If None, uses the AnnData object used to initialize the model.
        indices : Optional[Sequence[int]]
            Indices of the cells to be used. If None, all cells are used.
        give_mean : bool, default=True
            If True, returns the mean of the distribution, otherwise samples from the distribution.
        mc_samples : int, default=5000
            Number of Monte Carlo samples for distributions without a closed-form mean.
        batch_size : Optional[int]
            Batch size for data loading. If None, uses the default scvi setting.
        return_dist : bool, default=False
            If True, returns the distribution's mean and variance. Ignores `give_mean` and
            `mc_samples`.
        set_diff_const : Optional[float]
            Sets a specific diffusion constant.
        set_noise_epsilon : Optional[float]
            Sets a specific noise epsilon.
        logpostprob_output: bool = False
            if the logpostprob distribution over the array should be returned for each cell.
            Defaults to False
            as this array is n-grid-points * n-cells and can get large.
        refine : Optional[Literal["gaussian", "local_grid"]]
            Sub-grid "super-resolution" refinement of the coarse position (grid mode only):
            ``"gaussian"`` fits a local 2D Gaussian to the posterior peak (Laplace; cheap
            but assumes a locally Gaussian peak). ``"local_grid"`` re-evaluates the *exact*
            diffusion+noise posterior on a fine per-cell grid around the coarse estimate
            (no shape assumption; cost ``batch x refine_res^2 x n_spots`` per batch,
            independent of the effective resolution).
        refine_depth : int, default=6
            (gaussian) Half-width in grid points of the fit window; auto-clamped.
        refine_window : float, default=2.0
            (local_grid) Half-width of the local window (units set by refine_window_units).
        refine_res : int, default=27
            (local_grid) Local grid points per axis.
        refine_window_units : Literal["coarse", "physical"], default="coarse"
            (local_grid) ``"coarse"`` measures refine_window in coarse-grid spacings
            (auto-scales to contain the peak); ``"physical"`` uses absolute coordinate
            units (e.g. spot pitches) for resolution-consistent refinement.

        Returns
        -------
        'latents' Dict containing the posterior parameters:
            latents['diffusion_constant']   The global diffusion constant estimate
            latents['noise_epsilon']        The cell wise noise epsilon estimate
            latents['xy_map']               Posterior-mean xy position over the grid.
                Despite the name this is NOT the maximum a posteriori (MAP) estimate.
            latents['xy_err']               Posterior spread around xy_map in coordinate
                units: sqrt(Var[x] + Var[y]) under the grid posterior. It is a model-based
                quantity, not a calibrated error bar or a confidence radius.
            latents['xy_mle']               Posterior-mode xy position (the most probable
                grid point). The position prior is uniform over the grid, so this is also
                the maximum-likelihood grid point given the fitted diffusion constant and
                noise fraction.
            Optional: latents['logpostprob'] The log posterior probability distribution for
                each cell across all xy
            If refine=="gaussian":
            latents['xy_refine']            Sub-grid Gaussian-peak position estimate
            latents['xy_refine_err']        Its positional uncertainty (NaN if fit failed)
            latents['xy_refine_res']        Fit residual (inf if fit failed)
            If refine=="local_grid":
            latents['xy_refine']            Posterior mean on a fine grid in a window around
                the posterior mode (xy_mle)
            latents['xy_refine_err']        Posterior spread within that window, defined
                like xy_err
            latents['xy_refine_res']        Posterior mass on the window boundary (high =>
                the window is too small)

        Notes
        -----
        With ``position_inference="encoder"`` there is no grid posterior: ``xy_map`` and
        ``xy_mle`` are both the mean of the encoder's Gaussian, ``xy_err`` is the root of
        its summed variances, and ``refine`` is ignored.
        """
        self._check_if_trained(warn=True)
        # Deterministic inference: disable dropout / use running BN stats regardless
        # of the module's current train/eval state (e.g. a freshly rebuilt model).
        self.module.eval()

        adata = self._validate_anndata(adata)
        dataloader = self._make_data_loader(
            adata=adata, indices=indices, batch_size=batch_size
        )

        if self.module.position_inference == "encoder":
            return self._encoder_latent_representation(
                dataloader, give_mean, mc_samples, set_diff_const, set_noise_epsilon
            )

        latents = {
            'diffusion_constant': [],
            'noise_epsilon': [],
            'xy_map': [],
            'xy_err': [],
            'xy_mle': [],
            'diffusion_dist_params': [],
            'noise_dist_params': [],
            'logpostprob': [],
            'xy_refine': [],
            'xy_refine_err': [],
            'xy_refine_res': [],
        }
        for tensors in dataloader:
            inference_inputs = self.module._get_inference_input(tensors)
            inference_outputs = self.module.inference(**inference_inputs)

            generative_input = self.module._get_generative_input(tensors, inference_outputs)
            scale = generative_input['scale']
            noise_dist = generative_input['lambda_noise']

            xy = inference_outputs['z']
            if self.method == "VB":
                diff_const = inference_outputs["diff_dist"].sample([mc_samples])
                noise_epsilon = inference_outputs["noise_epsilon_dist"].sample([mc_samples])

                mean_diff_const = diff_const.mean(dim=0)
                mean_noise_epsilon = noise_epsilon.mean(dim=0)

            elif self.method == "MLE":
                mean_diff_const = inference_outputs["diff_const"]
                mean_noise_epsilon = inference_outputs["noise_epsilon"]

            if set_diff_const is not None:
                mean_diff_const = mean_diff_const * 0 + set_diff_const
            if set_noise_epsilon is not None:
                mean_noise_epsilon = mean_noise_epsilon * 0 + set_noise_epsilon

            # currently we always use the mean of the latent parameters and
            # not fully propagate their uncertainty into cell position inference
            observed_counts = tensors[REGISTRY_KEYS.X_KEY]
            generative_outputs = self.module.generative(
                xy,
                mean_diff_const,
                mean_noise_epsilon,
                scale,
                noise_dist,
                generative_input['precomputed_distances'],
                sample_counts=False,
            )
            expected_counts_dist = generative_outputs["expected_counts_dist"]
            device = generative_outputs["lambda_scaled"].device

            # calculate log likelihood of the tag counts to get the positions
            observed_counts = observed_counts.to(device)
            xy =  xy.to(device)
            llik, logpostprob = self.module.post_prob(observed_counts, expected_counts_dist)
            x_map, y_map, xy_err = self.module.position_and_variance(logpostprob, xy)
            x_mle, y_mle = self.module.MLE_position_estimate(logpostprob, xy)

            if refine == "gaussian":
                # sub-grid MAP + uncertainty via local 2D-Gaussian (Laplace) peak fit
                rx, rerr, rres = refine_positions_gaussian(
                    logpostprob.cpu().numpy(),
                    self.module.x_test.cpu().numpy(),
                    self.module.y_test.cpu().numpy(),
                    depth=refine_depth,
                )
                latents['xy_refine'].append(rx)
                latents['xy_refine_err'].append(rerr)
                latents['xy_refine_res'].append(rres)
            elif refine == "local_grid":
                # coarse-to-fine: exact posterior on a per-cell fine local grid
                init_xy = torch.stack([x_mle, y_mle], dim=1)
                rxy, rerr, redge = self.module.local_grid_refine(
                    init_xy, observed_counts, mean_diff_const, mean_noise_epsilon,
                    scale, noise_dist, window=refine_window, res=refine_res,
                    window_units=refine_window_units,
                )
                latents['xy_refine'].append(rxy.cpu().numpy())
                latents['xy_refine_err'].append(rerr.cpu().numpy())
                latents['xy_refine_res'].append(redge.cpu().numpy())

            if not give_mean and self.method == "VB":
                out_diff_const = diff_const
                out_noise_epsilon = noise_epsilon
            else:
                out_diff_const = mean_diff_const
                out_noise_epsilon = mean_noise_epsilon

            latents['diffusion_constant'].append(out_diff_const.cpu().numpy())
            latents['noise_epsilon'].append(out_noise_epsilon.cpu().numpy())
            latents['xy_map'].append(torch.stack([x_map, y_map]).cpu().numpy())
            latents['xy_err'].append(xy_err.cpu().numpy())
            latents['xy_mle'].append(torch.stack([x_mle, y_mle]).cpu().numpy())
            if logpostprob_output:
                latents['logpostprob'].append(logpostprob.cpu().numpy())
            if self.method == "VB":
                latents['diffusion_dist_params'].append(inference_outputs["diff_params"].cpu().numpy())
                latents['noise_dist_params'].append(inference_outputs["noise_params"].cpu().numpy())

        latents['diffusion_constant'] = np.array(latents['diffusion_constant']).mean(axis=0)
        latents['noise_epsilon'] = np.concatenate(latents['noise_epsilon'], axis=-1)
        latents['xy_map'] = np.concatenate(latents['xy_map'], axis=-1).T
        latents['xy_err'] = np.concatenate(latents['xy_err'], axis=-1)
        latents['xy_mle'] = np.concatenate(latents['xy_mle'], axis=-1).T
        if logpostprob_output:
            latents['logpostprob'] = np.concatenate(latents['logpostprob'], axis=0)
        if refine in ("gaussian", "local_grid"):
            latents['xy_refine'] = np.concatenate(latents['xy_refine'], axis=0)
            latents['xy_refine_err'] = np.concatenate(latents['xy_refine_err'], axis=0)
            latents['xy_refine_res'] = np.concatenate(latents['xy_refine_res'], axis=0)
        if self.method == "VB":
            latents['diffusion_dist_params'] = np.array(
                latents['diffusion_dist_params']
            ).mean(axis=0)
            latents['noise_dist_params'] = np.concatenate(latents['noise_dist_params'], axis=0)
        return latents

    @torch.inference_mode()
    def _encoder_latent_representation(
        self, dataloader, give_mean, mc_samples, set_diff_const, set_noise_epsilon
    ):
        """Read positions straight from the amortised encoder (no grid marginalisation)."""
        xy_map, xy_err, diff_const_l, noise_eps_l = [], [], [], []
        for tensors in dataloader:
            out = self.module.inference(**self.module._get_inference_input(tensors))
            z_dist = out["z_dist"]

            if self.method == "VB":
                mean_diff_const = out["diff_dist"].sample([mc_samples]).mean(0)
                mean_noise_epsilon = out["noise_epsilon_dist"].sample([mc_samples]).mean(0)
            else:
                mean_diff_const = out["diff_const"]
                mean_noise_epsilon = out["noise_epsilon"]
            if set_diff_const is not None:
                mean_diff_const = mean_diff_const * 0 + set_diff_const
            if set_noise_epsilon is not None:
                mean_noise_epsilon = mean_noise_epsilon * 0 + set_noise_epsilon

            xy_map.append(z_dist.mean.cpu().numpy())
            xy_err.append(z_dist.variance.sum(-1).sqrt().cpu().numpy())
            diff_const_l.append(np.atleast_1d(np.asarray(mean_diff_const.cpu())))
            noise_eps_l.append(np.asarray(mean_noise_epsilon.cpu()).ravel())

        xy_map = np.concatenate(xy_map, axis=0)
        return {
            'diffusion_constant': float(np.mean(np.concatenate(diff_const_l))),
            'noise_epsilon': np.concatenate(noise_eps_l),
            'xy_map': xy_map,
            'xy_err': np.concatenate(xy_err),
            'xy_mle': xy_map,
        }

    def pretrain_encoder(
        self,
        signal: Literal["synthetic", "distill", "both"] = "synthetic",
        teacher_model: "DiffusionVI | None" = None,
        n_steps: int = 2000,
        batch_size: int = 256,
        lr: float = 1e-3,
        loss: Literal["gaussian_nll", "mse"] = "gaussian_nll",
        l1_weight: float = 0.0,
        D_range: tuple[float, float] | None = None,
        epsilon_range: tuple[float, float] | None = None,
        libsize_range: tuple[float, float] | None = None,
        teacher_batch_size: int | None = None,
        distill_indices: "Sequence[int] | None" = None,
        distill_method: Literal["moments", "gaussian_fit"] = "moments",
        distill_mean_weight: float = 1.0,
        device: str | None = None,
        log_every: int = 100,
    ) -> dict:
        """Supervised pretraining of the position encoder (before ELBO fine-tuning).

        Optimises only the position encoder via a plain Adam loop, freezing the
        rest of the module and restoring requires-grad afterwards so the standard
        :meth:`train` can fine-tune the whole model.

        Parameters
        ----------
        signal
            ``"synthetic"`` regresses encoder output to ground-truth positions of
            decoder-simulated cells; ``"distill"`` matches the per-cell Gaussian
            distilled from ``teacher_model``'s grid posterior; ``"both"`` sums them.
        teacher_model
            A trained grid-mode :class:`DiffusionVI` (required for distillation).
        loss
            ``"gaussian_nll"`` (calibrated) or ``"mse"`` (point) for the synthetic term.
        l1_weight
            Optional L1 stabiliser on the predicted mean for the synthetic term.
        D_range, epsilon_range, libsize_range
            Override the augmentation samplers (else priors / empirical depth).
        teacher_batch_size
            Minibatch size for the teacher's grid inference when distilling. Lower
            it to bound VRAM on fine grids (grid memory is batch x n_grid x n_tags).
        distill_indices
            Optional subset of cells to compute the distillation targets on (bounds
            memory on large datasets with fine grids). The encoder still generalises
            to all cells at inference.
        distill_method
            How to reduce the teacher's grid posterior to a Gaussian target:
            ``"moments"`` (posterior mean+covariance, robust) or ``"gaussian_fit"``
            (local 2D-Gaussian fit to the peak = Laplace/MAP, sub-grid super-resolution).
        distill_mean_weight
            Weight of the direct mean-MSE term added to the distillation KL. Keeps
            fringe means unbiased (KL alone shrinks them toward centre). 0 disables.

        Returns
        -------
        dict
            ``{"loss": [...], "rmse": [...]}`` training history. Despite its name, ``rmse``
            is the mean distance to the true positions when ``signal`` includes
            ``"synthetic"``; with ``signal="distill"`` it is the root-mean-square distance
            between the student and teacher means.
        """
        if self.module.position_inference != "encoder":
            raise ValueError("pretrain_encoder requires position_inference='encoder'.")
        if signal in ("distill", "both") and teacher_model is None:
            raise ValueError(f"signal={signal!r} requires a grid-mode teacher_model.")

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        module = self.module.to(device)

        # Freeze all but the position encoder; remember state to restore later.
        enc_ids = {id(p) for p in module.position_encoder.parameters()}
        if module.full_cov:
            enc_ids |= {id(p) for p in module.position_chol_head.parameters()}
        saved = {id(p): p.requires_grad for p in module.parameters()}
        for p in module.parameters():
            p.requires_grad_(id(p) in enc_ids)
        optimizer = torch.optim.Adam(
            [p for p in module.parameters() if p.requires_grad], lr=lr
        )

        bbox = bbox_of(module)
        D_sampler, eps_sampler, lib_sampler = make_default_samplers(
            self, D_range, epsilon_range, libsize_range
        )

        d_counts = d_mean = d_cov = d_D = None
        if signal in ("distill", "both"):
            targets = grid_distillation_targets(
                teacher_model, indices=distill_indices, method=distill_method,
                batch_size=teacher_batch_size,
            )
            ok = torch.tensor(np.isfinite(targets["fit_residual"]))
            d_counts = targets["counts"][ok].to(device)
            d_mean = targets["mean_xy"][ok].to(device)
            jitter = 1e-4 * torch.eye(2, device=device)
            d_cov = targets["cov"][ok].to(device) + jitter
            d_D = targets["diff_const"]

        history = {"loss": [], "rmse": []}
        module.train()
        for step in range(n_steps):
            optimizer.zero_grad()
            total = torch.zeros((), device=device)
            rmse = None

            if signal in ("synthetic", "both"):
                batch = simulate_position_batch(
                    module, batch_size, bbox, D_sampler, eps_sampler, lib_sampler, device
                )
                z_dist, _ = module._encode_position(
                    encoder_input(module, batch["counts"], batch["D"])
                )
                mvn = _as_mvn(z_dist)
                if loss == "mse":
                    term = ((mvn.mean - batch["true_xy"]) ** 2).sum(-1).mean()
                else:
                    term = -mvn.log_prob(batch["true_xy"]).mean()
                if l1_weight:
                    term = term + l1_weight * (mvn.mean - batch["true_xy"]).abs().mean()
                total = total + term
                rmse = ((mvn.mean - batch["true_xy"]) ** 2).sum(-1).sqrt().mean().item()

            if signal in ("distill", "both"):
                idx = torch.randint(0, d_counts.shape[0], (batch_size,), device=device)
                z_dist, _ = module._encode_position(
                    encoder_input(module, d_counts[idx], d_D)
                )
                student = _as_mvn(z_dist)
                teacher = MultivariateNormal(d_mean[idx], covariance_matrix=d_cov[idx])
                # KL alone weights the mean error by the inverse student covariance,
                # so uncertain (fringe) cells are under-fit and drift toward centre.
                # Add a direct mean-MSE term to keep the means unbiased while the KL
                # still calibrates the covariance.
                mean_mse = ((student.mean - d_mean[idx]) ** 2).sum(-1).mean()
                total = (
                    total
                    + kl_divergence(teacher, student).mean()
                    + distill_mean_weight * mean_mse
                )
                if rmse is None:
                    rmse = mean_mse.sqrt().item()

            total.backward()
            optimizer.step()
            history["loss"].append(float(total))
            history["rmse"].append(rmse)
            if log_every and (step % log_every == 0 or step == n_steps - 1):
                print(
                    f"[pretrain {signal}] step {step}: "
                    f"loss={float(total):.4f} rmse={rmse:.4f}"
                )

        for p in module.parameters():
            p.requires_grad_(saved[id(p)])
        module.eval()
        return history

    def get_split_half_error(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        seed: int = 0,
        position_key: str = "xy_refine",
        batch_size: int | None = None,
        **latent_kwargs,
    ) -> dict:
        """Estimate each cell's localisation precision empirically by splitting its counts.

        Each cell's tag counts are split at random into two halves (each count goes to
        either half with probability 1/2, i.e. a binomial split), and each half is
        localised separately with the trained model. The two halves are independent
        samples of the same cell, so the distance between their estimates measures how
        much the estimate moves with counting noise. Half that distance is returned as
        the per-cell split-half error, an estimate of the full-count error: each half
        has about half the counts, so its error is about sqrt(2) times larger, and the
        difference of two such errors is about twice the full-count error.

        This measures precision (reproducibility), not accuracy: an error shared by both
        halves, such as a wrong diffusion constant or a distorted array, does not show up.

        The diffusion constant is kept as trained; the per-cell noise fraction is
        predicted again from each half.

        Parameters
        ----------
        adata
            AnnData with integer counts. If None, uses the AnnData the model was set up with.
        indices
            Indices of the cells to use. If None, all cells are used.
        seed
            Seed for the random split.
        position_key
            Position estimate to compare, a key of :meth:`get_latent_representation`.
            The default ``"xy_refine"`` uses ``refine="local_grid"`` unless ``latent_kwargs``
            sets ``refine``. Avoid ``"xy_map"`` and ``"xy_mle"`` on a coarse grid: when the
            posterior is concentrated, both halves land on the same grid point and the
            error comes out near zero, however large the true error.
        batch_size
            Minibatch size for inference.
        **latent_kwargs
            Passed to :meth:`get_latent_representation` for both halves, e.g.
            ``refine="local_grid"``.

        Returns
        -------
        dict
            ``split_half_error`` (n_cells,): half the distance between the two estimates,
            in array coordinate units. ``xy_half1`` and ``xy_half2`` (n_cells, 2): the
            two estimates.
        """
        if position_key == "xy_refine":
            latent_kwargs.setdefault("refine", "local_grid")
        adata = self._validate_anndata(adata)
        counts = registered_counts(self, adata, indices)
        if not np.array_equal(counts, np.round(counts)) or (counts < 0).any():
            raise ValueError("split-half needs non-negative integer counts.")
        rng = np.random.default_rng(seed)
        half1 = rng.binomial(counts.astype(np.int64), 0.5)
        halves = (half1, counts.astype(np.int64) - half1)

        registry = self.adata_manager.data_registry[REGISTRY_KEYS.X_KEY]
        obs = adata.obs if indices is None else adata.obs.iloc[np.asarray(indices)]
        positions = []
        for half in halves:
            # A new AnnData, so scvi-tools registers it afresh and localises these counts.
            half_adata = AnnData(
                X=half.astype(np.float32), obs=obs.copy(), var=adata.var.copy()
            )
            if registry.attr_name == "layers":
                half_adata.layers[registry.attr_key] = half_adata.X.copy()
            latents = self.get_latent_representation(
                adata=half_adata, batch_size=batch_size, **latent_kwargs
            )
            if position_key not in latents or len(latents[position_key]) == 0:
                raise KeyError(
                    f"get_latent_representation returned no {position_key!r}; "
                    "for 'xy_refine' pass refine='local_grid' or refine='gaussian'."
                )
            positions.append(np.asarray(latents[position_key]))

        distance = np.linalg.norm(positions[0] - positions[1], axis=1)
        return {
            "split_half_error": distance / 2,
            "xy_half1": positions[0],
            "xy_half2": positions[1],
        }

    def get_simple_position_estimate(
        self,
        adata: AnnData | None = None,
        indices: Sequence[int] | None = None,
        batch_size: int | None = None,
    ):
        """Derive a simplistic position estimate.

        Provides a simple position estimate by mapping the count vector against the tag encoding
        scheme. Each cell is assigned to the position of the array spot which is encoded by the
        two most abundant tags on the cell. If the pair of two highest tags isn't encoded np.nan
        is assigned. This uses no trained parameters, so it can be called before :meth:`train`.

        Parameters
        ----------
        adata : Optional[AnnData]
            Annotated data matrix. If None, uses the AnnData object used to initialize the model.
        indices : Optional[Sequence[int]]
            Indices of the cells to be used. If None, all cells are used.
        batch_size : Optional[int]
            Batch size for data loading. If None, uses the default scvi setting.

        Returns
        -------
        np.ndarray
            2D Array of estimated positions.
        """
        adata = self._validate_anndata(adata)
        dataloader = self._make_data_loader(
            adata=adata, indices=indices, batch_size=batch_size
        )

        len_spot_encoding = len(self.spot_encoding[0])
        spots = [set(t) for t in self.spot_encoding]

        pos_x = []
        pos_y = []
        assigned, failed = 0, 0
        for tensors in dataloader:
            observed_counts = tensors[REGISTRY_KEYS.X_KEY].numpy()
            for vec in observed_counts:
                srt_idx = np.argsort(vec)
                try:
                    pos = spots.index(set(srt_idx[-len_spot_encoding:]))
                    pos_x.append(self.spot_xpos[pos])
                    pos_y.append(self.spot_ypos[pos])
                    assigned += 1
                except ValueError:
                    pos_x.append(np.nan)
                    pos_y.append(np.nan)
                    failed += 1
        print(f'assigned {assigned} cells to position, {failed} cells failed')
        return np.array([pos_x, pos_y]).T

    @staticmethod
    def optimizer_creator(module_parts: dict[str, Any]) -> dict[str, torch.optim.Optimizer]:
        """Create per-component optimisers with differentiated learning rates.

        Intended to allow slower updates for the noise encoder and faster
        updates for the diffusion constant, decoupling their convergence
        dynamics. Not currently wired into the training loop.

        Parameters
        ----------
        module_parts
            Mapping from component name to its parameter group or module.
            Expected keys: ``"noise_encoder"``, ``"diff_const"``.

        Returns
        -------
        dict
            Mapping from component name to its :class:`torch.optim.Adam`
            optimiser.
        """
        learning_rates = {
            'noise_encoder': 0.00001,
            'diff_const': 0.1
        }

        optimizers = {}
        for part_name, part_params in module_parts.items():
            if part_name == 'noise_encoder':
                optimizer = torch.optim.Adam(
                    part_params.parameters(),
                    lr=learning_rates['noise_encoder']
                )
            elif part_name == 'diff_const':
                optimizer = torch.optim.Adam([part_params], lr=learning_rates['diff_const'])
            else:
                optimizer = torch.optim.Adam(part_params, lr=0.001)  # Default optimizer
            optimizers[part_name] = optimizer

        return optimizers
