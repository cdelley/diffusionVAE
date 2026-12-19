from collections.abc import Callable, Iterable
from typing import (
    Literal,
)

import matplotlib.pyplot as plt
import numpy as np
import torch
from scvi import REGISTRY_KEYS
from scvi.module.base import BaseModuleClass, LossOutput, auto_move_data
from torch import nn
from torch.distributions import (
    Beta,
    Gamma,
    LogNormal,
    MultivariateNormal,
    Normal,
    kl_divergence,
)

from ._base_components import flexFCLayers


def _kl_lognormal_gamma(q: LogNormal, p: Gamma) -> torch.Tensor:
    """Closed-form KL(q || p) for a LogNormal q and a Gamma p (torch has no rule for it).

    With q = LogNormal(mu, s) and p = Gamma(a, b) (b is the rate),
    ``E_q[log x] = mu`` and ``E_q[x] = exp(mu + s^2 / 2)``, so
    ``KL = -H(q) - E_q[log p(x)]
         = -a mu - 1/2 - log s - log(2 pi)/2 - a log b + lgamma(a) + b exp(mu + s^2 / 2)``.
    """
    mu, s = q.loc, q.scale
    a, b = p.concentration, p.rate
    return (
        -a * mu
        - 0.5
        - torch.log(s)
        - 0.5 * np.log(2 * np.pi)
        - a * torch.log(b)
        + torch.lgamma(a)
        + b * torch.exp(mu + 0.5 * s**2)
    )


def _kl(q, p) -> torch.Tensor:
    """KL(q || p), adding the LogNormal-to-Gamma case that torch does not provide."""
    if isinstance(q, LogNormal) and isinstance(p, Gamma):
        return _kl_lognormal_gamma(q, p)
    return kl_divergence(q, p)


class Encoder(nn.Module):
    """Encode data of ``n_input`` dimensions into a latent space of ``n_output`` dimensions.

    Uses a fully-connected neural network built from :class:`flexFCLayers`.

    Parameters
    ----------
    n_input
        Dimensionality of the input (data space).
    n_output
        Dimensionality of the output (latent space).
    n_cat_list
        A list containing, for each category of interest, the number of
        categories. Each category is included via one-hot encoding.
    hidden_dims
        Number of nodes in each hidden layer. The last element is the output
        dimension of the encoder body; mean and variance heads project from
        that dimension to ``n_output``.
    dropout_rate
        Dropout rate applied to each hidden layer.
    distribution
        Latent distribution. ``"normal"`` uses a diagonal Gaussian; ``"ln"``
        applies a softmax transformation (log-normal).
    var_eps
        Minimum value for the variance, used for numerical stability.
    var_activation
        Callable that ensures positivity of the variance. Defaults to
        :func:`torch.exp`.
    return_dist
        If ``True``, ``forward`` returns the distribution object directly
        instead of ``(mean, var, sample)``.
    **kwargs
        Additional keyword arguments forwarded to :class:`flexFCLayers`.
    """

    def __init__(
        self,
        n_input: int,
        n_output: int,
        n_cat_list: Iterable[int] = None,
        hidden_dims: list[int] = None,
        dropout_rate: float = 0.1,
        distribution: str = "normal",
        var_eps: float = 1e-4,
        var_activation: Callable | None = None,
        return_dist: bool = False,
        **kwargs,
    ):
        if hidden_dims is None:
            hidden_dims = [128]
        super().__init__()

        self.distribution = distribution
        self.var_eps = var_eps
        self.return_dist = return_dist

        self.z_encoder = flexFCLayers(
            n_in=n_input,
            n_out=hidden_dims[-1],
            n_cat_list=n_cat_list,
            hidden_dims=hidden_dims[:-1],
            dropout_rate=dropout_rate,
            **kwargs,
        )
        self.mean_encoder = nn.Linear(hidden_dims[-1], n_output)
        self.var_encoder = nn.Linear(hidden_dims[-1], n_output)

        if distribution == "ln":
            self.z_transformation = nn.Softmax(dim=-1)
        else:
            self.z_transformation = Encoder._identity
        self.var_activation = torch.exp if var_activation is None else var_activation

    def forward(self, x: torch.Tensor, *cat_list: int):
        r"""Encode a batch of observations into latent parameters.

        Encodes ``x`` through the encoder network, then projects to a mean
        :math:`q_m` and variance :math:`q_v`, and draws a reparameterised
        sample from :math:`\mathcal{N}(q_m, \mathbf{I} q_v)`.

        Parameters
        ----------
        x
            Input tensor with shape ``(batch_size, n_input)``.
        *cat_list
            Category membership indices for each covariate group.

        Returns
        -------
        tuple of torch.Tensor
            ``(q_m, q_v, latent)`` — mean, variance, and reparameterised
            sample, each with shape ``(batch_size, n_output)``. If
            ``return_dist=True``, returns ``(dist, latent)`` instead.
        """
        q = self.z_encoder(x, *cat_list)
        q_m = self.mean_encoder(q)
        q_v = self.var_activation(self.var_encoder(q)) + self.var_eps
        dist = Normal(q_m, q_v.sqrt())
        latent = self.z_transformation(dist.rsample())
        if self.return_dist:
            return dist, latent
        return q_m, q_v, latent

    @staticmethod
    def _identity(x):
        return x


class DiffusionDecoder(nn.Module):
    """Diffusion-based generative decoder mapping cell positions to expected tag counts.

    Models the emission of molecules from array spots via 2-D Fick-law diffusion.
    For each candidate cell position ``z = (x, y)``, the decoder computes an
    expected tag-count rate vector over all tags.

    Parameters
    ----------
    encodings
        List of ``(label_a, label_b)`` tuples specifying which two tags label
        each spot. Length equals the number of spots.
    encoding_x
        x-coordinates of the array spots, shape ``(n_spots,)``.
    encoding_y
        y-coordinates of the array spots, shape ``(n_spots,)``.
    rel_tag_concentration
        Relative concentration of tags (reserved for future use).
    rel_spot_concentration
        Relative concentration of spots. A scalar sets a uniform concentration
        across all spots; an array allows per-spot weighting.
        Not yet implemented — stored but not applied during forward pass.
    """

    def __init__(
        self,
        encodings: list,
        encoding_x: torch.Tensor,
        encoding_y: torch.Tensor,
        rel_tag_concentration: float | torch.Tensor = 1.0,
        rel_spot_concentration: float | torch.Tensor = 1.0,
        **kwargs,
    ):
        super().__init__()

        # Buffers so the spot geometry follows the module across devices (needed in
        # encoder mode / local_grid refine, which compute distances on the fly).
        # persistent=False: they are rebuilt from `encodings` in __init__, so they
        # are kept OUT of the state_dict -- otherwise adding them broke loading of
        # models saved before this change (missing keys) and vice versa.
        self.register_buffer(
            "encoding_x", encoding_x.clone().detach().float(), persistent=False
        )
        self.register_buffer(
            "encoding_y", encoding_y.clone().detach().float(), persistent=False
        )

        # Map each tag label to the list of spot indices that carry it.
        self.encoding_map = dict.fromkeys(np.sort(np.ravel(encodings)))
        for i, k in enumerate(self.encoding_map.keys()):
            self.encoding_map[k] = [i for (i, t) in enumerate(encodings) if k in t]
        self.n_labels = len(self.encoding_map)
        self.n_spots = len(encodings)

        if isinstance(rel_spot_concentration, int | float):
            self.rel_spot_concentration = (
                torch.ones(self.n_spots, dtype=torch.float32) * rel_spot_concentration
            )
        else:
            self.rel_spot_concentration = rel_spot_concentration

    def forward(
        self,
        z: None | torch.Tensor,
        diffusion_constant: float,
        precomputed_distances: None | torch.Tensor = None,
        *cat_list: int,
    ):
        """Compute expected tag-count rates for candidate cell positions.

        Parameters
        ----------
        z
            Candidate cell positions, shape ``(n_positions, 2)``, where
            columns are x and y coordinates.
        diffusion_constant
            Diffusion constant :math:`D` controlling the spread of signal.
        precomputed_distances
            Optional precomputed squared distances between candidate positions
            and spots, shape ``(n_positions, n_spots)``. Computed on the fly
            from ``z`` when ``None``.
        *cat_list
            Unused; retained for interface compatibility.

        Returns
        -------
        torch.Tensor
            Expected tag-count rate per candidate position per tag,
            shape ``(n_positions, n_tags)``.
        """
        rate_per_spot = self.diffusion_kernel(z, diffusion_constant, precomputed_distances)
        rate_per_tag = self.label_transfer_rate(rate_per_spot)
        return rate_per_tag

    def diffusion_kernel(
        self,
        z,
        diffusion_constant,
        precomputed_distances=None,
        underflow_nu=1e-12,
    ):
        """Compute the 2-D Fick-law diffusion kernel rates for each spot.

        Parameters
        ----------
        z
            Candidate positions, shape ``(n_positions, 2)``.
        diffusion_constant
            Diffusion constant :math:`D`.
        precomputed_distances
            Precomputed squared distances, shape ``(n_positions, n_spots)``.
            Computed from ``z`` when ``None``.
        underflow_nu
            Small constant added to every kernel value to prevent numerical
            underflow.

        Returns
        -------
        torch.Tensor
            Diffusion kernel values per position per spot,
            shape ``(n_positions, n_spots)``.
        """
        if precomputed_distances is None:
            distances = self.rel_distances(z)
        else:
            distances = precomputed_distances.to(diffusion_constant.device)

        norm = 1 / (2 * torch.pi * diffusion_constant)
        kernel = norm * torch.exp(-distances / (2 * diffusion_constant))
        rate_per_spot = kernel + underflow_nu

        return rate_per_spot

    def rel_distances(self, z):
        """Compute squared Euclidean distances between spots and candidate positions.

        Parameters
        ----------
        z
            Candidate positions, shape ``(n_positions, 2)``.

        Returns
        -------
        torch.Tensor
            Squared distances, shape ``(n_positions, n_spots)``.
        """
        distances = (
            (self.encoding_x[None, :] - z[:, 0][:, None]) ** 2
            + (self.encoding_y[None, :] - z[:, 1][:, None]) ** 2
        )
        return distances

    def label_transfer_rate(self, scaled_kernel):
        """Aggregate per-spot rates to per-tag rates.

        Each tag may appear in multiple spots; this method sums the diffusion
        kernel contribution across all spots that carry a given tag, reducing
        the ``(n_positions, n_spots)`` tensor to ``(n_positions, n_tags)``.

        Parameters
        ----------
        scaled_kernel
            Per-spot diffusion kernel values, shape ``(n_positions, n_spots)``.

        Returns
        -------
        torch.Tensor
            Per-tag rates, shape ``(n_positions, n_tags)``.
        """
        exposure = torch.zeros(
            (scaled_kernel.shape[0], self.n_labels),
            dtype=torch.float32,
            device=self.encoding_x.device,
        )
        for label, pos in self.encoding_map.items():
            exposure[:, label] = scaled_kernel[:, pos].sum(axis=1)
        return exposure


class NoiseModel(nn.Module):
    """Global background noise model based on the mean tag profile.

    Represents ambient noise as a fixed, normalised tag-count profile derived
    from the mean over all droplets. The noise contribution is then mixed with
    the diffusion signal at a per-cell noise fraction.
    """

    @staticmethod
    def get_average(tag_counts: list[float]):
        """Compute the normalised mean tag profile from a count matrix.

        Parameters
        ----------
        tag_counts
            Count matrix of shape ``(n_droplets, n_tags)``, dense or sparse.

        Returns
        -------
        numpy.ndarray
            Normalised mean tag profile, shape ``(n_tags,)``, scaled by
            ``1 / n_tags`` to preserve relative tag magnitudes.
        """
        if hasattr(tag_counts, "toarray"):
            # A sparse matrix's mean is a (1, n_tags) matrix, which broadcast the noise
            # term into a wrong shape and silently corrupted positions. Flatten it and
            # keep the dtype np.mean gives for dense input (float32 stays float32).
            dtype = np.mean(np.zeros(1, dtype=tag_counts.dtype)).dtype
            mean_count = np.asarray(tag_counts.mean(axis=0)).ravel().astype(dtype)
        else:
            mean_count = np.mean(tag_counts, axis=0)
        normalized_mean_count = mean_count / tag_counts.shape[1]
        return normalized_mean_count


class DiffusionModuleVB(BaseModuleClass):
    """Probabilistic module for diffusion-based spatial single-cell inference.

    Implements the generative model and inference network for
    :class:`~diffusionVAE.DiffusionVI`. Cell positions are inferred over a
    fixed grid of candidate positions; the likelihood of each cell's
    tag-count vector is evaluated analytically at every grid point, and
    posterior position estimates are derived from the resulting distribution.

    Two inference modes are supported:

    - ``"MLE"`` — A single global diffusion constant is optimised directly.
      Per-cell noise fractions are predicted by a neural network.
    - ``"VB"`` — The diffusion constant is treated as a latent variable with
      a ``LogNormal`` variational posterior; the noise fraction has a ``Beta``
      prior and posterior. The KL divergence to the default ``Gamma`` prior is
      computed in closed form (:func:`_kl_lognormal_gamma`); other priors need a
      KL rule registered in torch.

    Parameters
    ----------
    n_input
        Number of input features (tags).
    encodings
        List of ``(label_a, label_b)`` tuples mapping each array spot to its
        two tag labels.
    encoding_x
        x-coordinates of the array spots.
    encoding_y
        y-coordinates of the array spots.
    n_cat_list
        Number of categories per covariate, passed to the auxiliary encoder.
    layer_dims
        Node counts for all auxiliary encoder layers, including the output
        layer. For example, ``[64, 12]`` gives one hidden layer of 64 nodes
        and an output dimension of 12.
    grid_approximation
        If ``True``, marginalise cell positions over a regular grid rather
        than sampling. Must be ``True`` for the current implementation.
    grid_oversampling
        Number of grid points per spatial axis relative to the number of
        unique spot coordinates on that axis. Values > 1 produce a finer
        grid than the array itself.
    grid_x_offset
        Translational offset applied to all grid x-coordinates.
    grid_y_offset
        Translational offset applied to all grid y-coordinates.
    normalized_noise_dist
        Normalised background tag profile, shape ``(n_input,)``. Defaults to
        a uniform profile when ``None``.
    method
        Inference mode: ``"MLE"`` or ``"VB"``.
    dist_eps
        Small positive constant added to distribution parameters to ensure
        strict positivity.
    loss_aggregation
        Aggregation function applied across cells when computing the scalar
        loss. Defaults to :func:`torch.mean`.
    prior_diff_const
        Prior distribution over the diffusion constant. Used as the KL
        target in VB mode and for log-probability regularisation in MLE mode.
    prior_noise_const
        Prior distribution over the per-cell noise fraction.
    """

    def __init__(
        self,
        n_input: int,
        encodings: Iterable[int],
        encoding_x: Iterable[int],
        encoding_y: Iterable[int],
        n_cat_list: Iterable[int] = None,
        layer_dims: list[int] = None,
        grid_approximation: bool = True,
        grid_oversampling: float = 1.0,
        grid_x_offset: float = 0.0,
        grid_y_offset: float = 0.0,
        normalized_noise_dist: Iterable[float] = None,
        method: Literal["VB", "MLE"] | None = "MLE",
        position_inference: Literal["grid", "encoder"] = "grid",
        condition_on_D: bool = True,
        full_cov: bool = False,
        dist_eps: float = 1e-8,
        loss_aggregation: Callable | None = None,
        prior_diff_const: torch.distributions.Distribution | None = Gamma(10, 20),
        prior_noise_const: torch.distributions.Distribution | None = Beta(1.0, 1.0),
    ):
        if layer_dims is None:
            layer_dims = [64, 12]
        super().__init__()

        self.grid_approximation = grid_approximation
        self.method = method
        self.position_inference = position_inference
        self.condition_on_D = condition_on_D
        self.full_cov = full_cov
        self.dist_eps = dist_eps
        self.encoding_x = torch.Tensor(encoding_x)
        self.encoding_y = torch.Tensor(encoding_y)

        self.prior_diffusion = prior_diff_const
        self.prior_noise = prior_noise_const

        self.auxilary_encoder = flexFCLayers(
            n_in=n_input,
            n_out=layer_dims[-1],
            hidden_dims=layer_dims[:-1],
            n_cat_list=n_cat_list,
            dropout_rate=0.1,
            use_batch_norm=True,
            use_layer_norm=False,
            use_activation=True,
            bias=True,
            inject_covariates=True,
            activation_fn=nn.ReLU,
        )

        self.exp_transform = torch.exp
        self.sigmoid_transform = torch.nn.Sigmoid()
        self.loss_aggregation = torch.mean if loss_aggregation is None else loss_aggregation

        if method == "VB":
            self.diff_params = nn.Parameter(torch.rand(2), requires_grad=True)
            self.noise_encoder = nn.Linear(layer_dims[-1], 2)

        elif method == "MLE":
            self.diff_const = nn.Parameter(torch.rand(1), requires_grad=True)
            self.noise_encoder = nn.Linear(layer_dims[-1], 1)

        else:
            raise ValueError(
                f"Unsupported inference method '{method}'. Choose 'VB' or 'MLE'."
            )

        self.diffusion_decoder = DiffusionDecoder(
            encodings=encodings,
            encoding_x=self.encoding_x,
            encoding_y=self.encoding_y,
        )

        if grid_approximation:
            self.xy_grid = self.make_grid(
                grid_oversampling,
                self.encoding_x,
                self.encoding_y,
                grid_x_offset,
                grid_y_offset,
            )
            self.precomputed_distances = self.diffusion_decoder.rel_distances(self.xy_grid)

        if normalized_noise_dist is None:
            self.normalized_noise_dist = torch.ones(n_input) / n_input
        else:
            _sum_noise = torch.tensor(normalized_noise_dist).sum()
            self.normalized_noise_dist = torch.tensor(normalized_noise_dist) / _sum_noise

        if position_inference == "encoder":
            # Amortised NN position encoder mapping tag counts -> 2D position.
            # Reuses the generic Encoder (diagonal Gaussian head); full_cov adds a
            # Cholesky head on the same encoder body for a rotated covariance.
            self.position_encoder = Encoder(
                n_input=n_input + int(condition_on_D),
                n_output=2,
                hidden_dims=layer_dims,
                return_dist=True,
            )
            if full_cov:
                self.position_chol_head = nn.Linear(layer_dims[-1], 3)

            # Broad spatial prior over z, spanning the array bounding box.
            center = torch.tensor(
                [
                    (self.encoding_x.min() + self.encoding_x.max()) / 2,
                    (self.encoding_y.min() + self.encoding_y.max()) / 2,
                ]
            )
            span = torch.tensor(
                [
                    (self.encoding_x.max() - self.encoding_x.min()),
                    (self.encoding_y.max() - self.encoding_y.min()),
                ]
            ).clamp_min(dist_eps)
            self.register_buffer("position_center", center)
            self.register_buffer("position_span", span)
            # Half-span: the encoder predicts in a normalised O(1) space and is
            # affine-mapped to physical coordinates (z = center + z_norm * scale).
            # Without this the raw targets span the whole array (e.g. +/-64), and
            # the Gaussian-NLL just inflates variance instead of fitting the mean.
            self.register_buffer("position_scale", span / 2)

    def load_state_dict(self, state_dict, *args, **kwargs):
        """Tolerate cross-version checkpoints for the non-persistent geometry buffers.

        ``encoding_x`` / ``encoding_y`` are rebuilt from ``encodings`` in ``__init__``
        and registered ``persistent=False``, so they are absent from this module's
        state_dict. Older checkpoints may either lack them (pre-buffer) or include
        them (brief persistent-buffer era); drop any such incoming keys so both load.
        """
        state_dict = {
            k: v
            for k, v in state_dict.items()
            if not (k.endswith("encoding_x") or k.endswith("encoding_y"))
        }
        return super().load_state_dict(state_dict, *args, **kwargs)

    def _get_inference_input(self, tensors):
        """Extract inference inputs from the minibatch tensor dictionary.

        Parameters
        ----------
        tensors
            Dictionary of tensors produced by the data loader.

        Returns
        -------
        dict
            ``{"x": raw_counts}`` where ``x`` has shape
            ``(batch_size, n_input)``.
        """
        x = tensors[REGISTRY_KEYS.X_KEY]
        return {"x": x}

    @auto_move_data
    def inference(self, x):
        """Run the amortised inference network.

        Encodes log-normalised counts to predict per-cell noise parameters
        and (in VB mode) diffusion constant parameters. Cell positions are
        not inferred here; they are marginalised over the precomputed grid.

        Parameters
        ----------
        x
            Raw count tensor, shape ``(batch_size, n_input)``.

        Returns
        -------
        dict
            MLE mode: ``{"noise_epsilon", "diff_const", "z"}``.
            VB mode additionally contains ``{"diff_params", "noise_params",
            "diff_dist", "noise_epsilon_dist"}``.
        """
        x_ = torch.log(1 + x)
        aux_latents = self.auxilary_encoder(x_)
        noise_params = self.noise_encoder(aux_latents)

        if self.method == "VB":
            diff_const_conc = self.diff_params[0]
            diff_const_rate = self.exp_transform(self.diff_params[1]) + self.dist_eps
            diff_params = torch.tensor([diff_const_conc, diff_const_rate])
            diff_dist = LogNormal(diff_const_conc, diff_const_rate)
            diff_const = diff_dist.rsample()

            noise_params = self.exp_transform(noise_params) + self.dist_eps
            noise_epsilon_dist = Beta(noise_params[:, 0], noise_params[:, 1])
            noise_epsilon = noise_epsilon_dist.rsample()

            out_dict = {
                "noise_epsilon": noise_epsilon,
                "diff_const": diff_const,
                "diff_params": diff_params,
                "noise_params": noise_params,
                "diff_dist": diff_dist,
                "noise_epsilon_dist": noise_epsilon_dist,
            }

        elif self.method == "MLE":
            diff_const = self.exp_transform(self.diff_const)[0]
            noise_epsilon = self.sigmoid_transform(noise_params.ravel())

            out_dict = {
                "noise_epsilon": noise_epsilon,
                "diff_const": diff_const,
            }

        # Resolve the candidate cell positions z: either the fixed grid
        # (marginalised by post_prob) or the amortised encoder posterior.
        if self.position_inference == "encoder":
            enc_in = x_
            if self.condition_on_D:
                log_d = (
                    torch.log(diff_const.clamp_min(self.dist_eps))
                    .reshape(1, 1)
                    .expand(x_.shape[0], 1)
                )
                enc_in = torch.cat([x_, log_d], dim=-1)
            z_dist, z = self._encode_position(enc_in)
            out_dict["z"] = z
            out_dict["z_dist"] = z_dist
        else:
            if not self.grid_approximation:
                raise NotImplementedError(
                    "grid position inference requires grid_approximation=True."
                )
            out_dict["z"] = self.xy_grid

        return out_dict

    def _encode_position(self, enc_in):
        """Encode counts (optionally with log D) to a 2D position distribution.

        The encoder predicts in a normalised O(1) space; the returned ``z_dist``
        is affine-mapped to physical coordinates (``center + z_norm * scale``) so
        it is well-conditioned regardless of the array size. ``z_dist`` is a
        diagonal :class:`Normal` (default) or a full-covariance
        :class:`MultivariateNormal` when ``full_cov=True``; ``z`` is a
        reparameterised physical-space sample of shape ``(batch_size, 2)``.
        """
        center, scale = self.position_center, self.position_scale
        if not self.full_cov:
            dist_norm, _ = self.position_encoder(enc_in)
            z_dist = Normal(center + dist_norm.mean * scale, dist_norm.stddev * scale)
            return z_dist, z_dist.rsample()

        body = self.position_encoder.z_encoder(enc_in)
        mean = center + self.position_encoder.mean_encoder(body) * scale
        raw = self.position_chol_head(body)
        l_diag = nn.functional.softplus(raw[:, :2]) + self.dist_eps
        scale_tril = torch.zeros(enc_in.shape[0], 2, 2, device=enc_in.device)
        scale_tril[:, 0, 0] = l_diag[:, 0]
        scale_tril[:, 1, 1] = l_diag[:, 1]
        scale_tril[:, 1, 0] = raw[:, 2]
        scale_tril = scale_tril * scale.view(1, 2, 1)  # rows scaled per axis
        z_dist = MultivariateNormal(mean, scale_tril=scale_tril)
        return z_dist, z_dist.rsample()

    def position_prior(self):
        """Build the spatial prior over z on the module's current device."""
        if self.full_cov:
            cov = torch.diag(self.position_span**2)
            return MultivariateNormal(self.position_center, covariance_matrix=cov)
        return Normal(self.position_center, self.position_span)

    def _get_generative_input(self, tensors, inference_outputs):
        """Prepare inputs for the generative model from inference outputs.

        Parameters
        ----------
        tensors
            Minibatch tensor dictionary.
        inference_outputs
            Output dictionary from :meth:`inference`.

        Returns
        -------
        dict
            Keys: ``z``, ``scale`` (total UMIs per cell, shape
            ``(batch_size, 1)``), ``noise_epsilon``, ``diff_const``,
            ``lambda_noise``, ``precomputed_distances``.
        """
        z = inference_outputs["z"]
        noise_epsilon = inference_outputs["noise_epsilon"]
        diff_const = inference_outputs["diff_const"]
        x = tensors[REGISTRY_KEYS.X_KEY]

        scale = torch.sum(x, dim=1, keepdim=True)
        lambda_noise = self.normalized_noise_dist
        use_grid = self.grid_approximation and self.position_inference == "grid"
        precomputed_distances = self.precomputed_distances if use_grid else None

        return {
            "z": z,
            "scale": scale,
            "noise_epsilon": noise_epsilon,
            "diff_const": diff_const,
            "lambda_noise": lambda_noise,
            "precomputed_distances": precomputed_distances,
            # the loss uses the Poisson distribution, not a sample from it
            "sample_counts": False,
        }

    @auto_move_data
    def generative(
        self,
        z,
        diff_const,
        noise_epsilon,
        scale,
        lambda_noise,
        precomputed_distances,
        sample_counts: bool = True,
        **kwargs
    ):
        """Run the generative model.

        Computes expected tag counts for each candidate position by combining
        the diffusion signal and the background noise model, then drawing
        Poisson samples.

        Parameters
        ----------
        z
            Grid or latent cell positions, shape ``(n_positions, 2)``.
        diff_const
            Diffusion constant, scalar or shape ``(batch_size,)``.
        noise_epsilon
            Per-cell noise fraction, shape ``(batch_size,)``.
        scale
            Total UMI count per cell used to rescale the rate,
            shape ``(batch_size, 1)``.
        lambda_noise
            Normalised background tag profile, shape ``(n_tags,)``.
        precomputed_distances
            Precomputed squared distances ``(n_positions, n_spots)`` or
            ``None``.
        sample_counts
            If ``False``, skip the Poisson draw and return ``expected_counts=None``.
            Training and position inference use only the distribution, and the
            draw over the whole grid costs more than the rest of a training step.

        Returns
        -------
        dict
            Contains ``lambda_signal``, ``lambda_noise``, ``lambda_combined``,
            ``lambda_scaled``, ``expected_counts_dist``, ``expected_counts``.
        """
        lambda_signal = self.diffusion_decoder(
            z=z,
            diffusion_constant=diff_const,
            precomputed_distances=precomputed_distances,
        )

        if self.grid_approximation and self.position_inference == "grid":
            # Grid marginalisation: broadcast a (n_grid, n_tags) signal over the batch.
            scale = scale.unsqueeze(1)
            noise_epsilon = noise_epsilon.unsqueeze(1).unsqueeze(2)
            lambda_signal = lambda_signal.unsqueeze(0)
            lambda_signal = lambda_signal.to(noise_epsilon.device)
            lambda_noise = lambda_noise.unsqueeze(0).unsqueeze(1)
            lambda_noise = lambda_noise.to(noise_epsilon.device)
        elif self.position_inference == "encoder":
            # Per-cell positions: z is (batch, 2) -> lambda_signal is (batch, n_tags).
            noise_epsilon = noise_epsilon.unsqueeze(1)
            lambda_noise = lambda_noise.unsqueeze(0).to(noise_epsilon.device)
            lambda_signal = lambda_signal.to(noise_epsilon.device)
        # else: legacy per-cell path (e.g. make_test_data) relies on plain broadcasting.

        lambda_combined = lambda_signal * (1 - noise_epsilon) + lambda_noise * noise_epsilon

        # Renormalise so the combined rate integrates to the observed library size.
        # The diffusion kernel magnitude is not constrained to sum to 1 — it encodes
        # the absolute emission rate, which depends on position and diffusion constant.
        lambda_scaled = lambda_combined / lambda_combined.sum(axis=-1, keepdims=True) * scale

        # Floor the rate: with amortised per-cell positions an early z can predict a
        # near-zero rate for an observed tag, whose Poisson gradient (obs / rate) would
        # explode. clamp_min caps this (zero gradient below the floor) without
        # affecting the grid path, where rates are well away from the floor.
        lambda_scaled = lambda_scaled.clamp_min(self.dist_eps)

        expected_counts_dist = torch.distributions.Poisson(lambda_scaled)
        expected_counts = expected_counts_dist.sample() if sample_counts else None

        return {
            "lambda_signal": lambda_signal,
            "lambda_noise": lambda_noise,
            "lambda_combined": lambda_combined,
            "lambda_scaled": lambda_scaled,
            "expected_counts_dist": expected_counts_dist,
            "expected_counts": expected_counts,
        }

    def loss(
        self,
        tensors,
        inference_outputs,
        generative_outputs,
    ):
        """Compute the training loss.

        In VB mode, the loss is the negative ELBO (reconstruction term minus
        KL divergences for the diffusion constant and noise fraction). In MLE
        mode, the loss is the negative joint log-probability of observations
        and latent variables under their priors.

        Parameters
        ----------
        tensors
            Minibatch tensor dictionary.
        inference_outputs
            Output of :meth:`inference`.
        generative_outputs
            Output of :meth:`generative`.

        Returns
        -------
        LossOutput
            scvi-tools loss container with the scalar loss and per-cell
            reconstruction losses. Extra metrics include the current
            diffusion constant and noise-fraction statistics.
        """
        observed_counts = tensors[REGISTRY_KEYS.X_KEY]
        expected_counts_dist = generative_outputs["expected_counts_dist"]
        diff_const = inference_outputs["diff_const"]
        noise_epsilon = inference_outputs["noise_epsilon"].cpu()

        if self.position_inference == "encoder":
            # Per-cell Poisson reconstruction + KL of the position posterior to the
            # spatial prior + the existing D / epsilon regularisers.
            recon_per_cell = -expected_counts_dist.log_prob(observed_counts).sum(-1)
            recon = self.loss_aggregation(recon_per_cell)

            kl_z = kl_divergence(inference_outputs["z_dist"], self.position_prior())
            if kl_z.dim() > 1:
                kl_z = kl_z.sum(-1)

            if self.method == "VB":
                kl_diff = _kl(inference_outputs["diff_dist"], self.prior_diffusion)
                kl_noise = kl_divergence(
                    inference_outputs["noise_epsilon_dist"], self.prior_noise
                )
                kl_param = self.loss_aggregation(kl_noise) + kl_diff
            else:
                kl_param = -(
                    self.loss_aggregation(self.prior_diffusion.log_prob(diff_const))
                    + self.loss_aggregation(self.prior_noise.log_prob(noise_epsilon))
                )

            loss = recon + self.loss_aggregation(kl_z) + kl_param
            return LossOutput(
                loss=loss,
                reconstruction_loss=recon_per_cell,
                kl_local=kl_z,
                extra_metrics={
                    "diff_const": diff_const,
                    "noise_epsilon": noise_epsilon.mean(),
                    "kl_z": self.loss_aggregation(kl_z),
                },
            )

        llik, logpostprob = self.post_prob(observed_counts, expected_counts_dist)
        E_loglik_post_per_cell = self.E_loglik_post(llik, logpostprob)
        E_loglik_post = self.loss_aggregation(E_loglik_post_per_cell)

        if self.method == "VB":
            diff_dist = inference_outputs["diff_dist"]
            noise_epsilon_dist = inference_outputs["noise_epsilon_dist"]

            kl_divergence_diffusion = _kl(diff_dist, self.prior_diffusion)
            kl_divergence_noise = kl_divergence(noise_epsilon_dist, self.prior_noise)
            kl_divergence_complete = (
                self.loss_aggregation(kl_divergence_noise) + kl_divergence_diffusion
            )
            elbo = E_loglik_post - kl_divergence_complete
            loss = -elbo
            loss_out = LossOutput(
                loss=loss,
                reconstruction_loss=E_loglik_post_per_cell,
                kl_local=kl_divergence_noise,
                kl_global=kl_divergence_complete,
                extra_metrics={
                    "noise_epsilon": noise_epsilon.mean(),
                    "noise_epsilon_95": torch.quantile(noise_epsilon, 0.95),
                    "noise_epsilon_05": torch.quantile(noise_epsilon, 0.05),
                    "noise_params0": inference_outputs["noise_params"].mean(axis=0)[0],
                    "noise_params1": inference_outputs["noise_params"].mean(axis=0)[1],
                    "diff_const": diff_const,
                    "diff_params0": inference_outputs["diff_params"][0],
                    "diff_params1": inference_outputs["diff_params"][1],
                },
            )

        elif self.method == "MLE":
            log_prob_diff_const = self.loss_aggregation(self.prior_diffusion.log_prob(diff_const))
            log_prob_noise_e = self.loss_aggregation(self.prior_noise.log_prob(noise_epsilon))

            loss = -(E_loglik_post + log_prob_diff_const + log_prob_noise_e)
            loss_out = LossOutput(
                loss=loss,
                reconstruction_loss=E_loglik_post_per_cell,
                extra_metrics={
                    "diff_const": diff_const,
                    "noise_epsilon": noise_epsilon.mean(),
                    "noise_epsilon_95": torch.quantile(noise_epsilon, 0.95),
                    "noise_epsilon_05": torch.quantile(noise_epsilon, 0.05),
                },
            )

        return loss_out

    def post_prob(self, observed_counts, expected_counts_dist):
        """Compute log-likelihoods and normalised log-posterior probabilities.

        For each cell, evaluates the Poisson log-likelihood of its observed
        count vector at every grid position, then normalises to obtain
        log-posterior probabilities (assuming a uniform position prior).

        Parameters
        ----------
        observed_counts
            Observed tag-count matrix, shape ``(batch_size, n_tags)``.
        expected_counts_dist
            Poisson distribution over ``(batch_size, n_positions, n_tags)``.

        Returns
        -------
        loglik : torch.Tensor
            Sum log-likelihood per cell per position,
            shape ``(batch_size, n_positions)``.
        logpostprob : torch.Tensor
            Log-normalised posterior probability per cell per position,
            shape ``(batch_size, n_positions)``.
        """
        observed_counts = observed_counts.unsqueeze(1)
        logpmf = expected_counts_dist.log_prob(observed_counts)
        loglik = logpmf.sum(axis=-1)
        logpostprob = loglik - torch.logsumexp(loglik, axis=1, keepdims=True)
        return loglik, logpostprob

    def position_and_variance(self, logpostprob, xy_coords):
        """Compute the posterior-mean position and positional uncertainty.

        Returns the expected (x, y) position under the posterior distribution
        and the root-sum-of-variances positional uncertainty.

        Parameters
        ----------
        logpostprob
            Log-posterior probabilities, shape ``(batch_size, n_positions)``.
        xy_coords
            Grid coordinates, shape ``(n_positions, 2)``.

        Returns
        -------
        exp_pos_x : torch.Tensor
            Posterior-mean x coordinate per cell, shape ``(batch_size,)``.
        exp_pos_y : torch.Tensor
            Posterior-mean y coordinate per cell, shape ``(batch_size,)``.
        exp_err : torch.Tensor
            Posterior spread ``sqrt(Var[x] + Var[y])`` per cell, in coordinate
            units (not a calibrated error bar), shape ``(batch_size,)``.
        """
        postprob = torch.exp(logpostprob)
        exp_pos_x = torch.sum(xy_coords[:, 0] * postprob, axis=-1, keepdims=True)
        exp_pos_y = torch.sum(xy_coords[:, 1] * postprob, axis=-1, keepdims=True)

        exp_var_x = torch.sum(((xy_coords[:, 0] - exp_pos_x) ** 2) * postprob, axis=-1)
        exp_var_y = torch.sum(((xy_coords[:, 1] - exp_pos_y) ** 2) * postprob, axis=-1)

        exp_err = torch.sqrt(exp_var_x + exp_var_y)
        return exp_pos_x.ravel(), exp_pos_y.ravel(), exp_err

    def MLE_position_estimate(self, logpostprob, xy_coords):
        """Return the posterior-mode position (most probable grid point) for each cell.

        The position prior is uniform over the grid, so the mode coincides with the
        maximum-likelihood grid point, given the fitted diffusion constant and noise
        fraction.

        Parameters
        ----------
        logpostprob
            Log-posterior probabilities, shape ``(batch_size, n_positions)``.
        xy_coords
            Grid coordinates, shape ``(n_positions, 2)``.

        Returns
        -------
        mle_pos_x : torch.Tensor
            Posterior-mode x coordinate per cell, shape ``(batch_size,)``.
        mle_pos_y : torch.Tensor
            Posterior-mode y coordinate per cell, shape ``(batch_size,)``.
        """
        mle_pos_x = xy_coords[logpostprob.argmax(axis=-1), 0]
        mle_pos_y = xy_coords[logpostprob.argmax(axis=-1), 1]
        return mle_pos_x, mle_pos_y

    @torch.inference_mode()
    def local_grid_refine(
        self,
        init_xy,
        observed_counts,
        diff_const,
        noise_epsilon,
        scale,
        lambda_noise,
        window=2.0,
        res=27,
        window_units="coarse",
    ):
        """Coarse-to-fine refinement: evaluate the exact posterior on a per-cell fine grid.

        Around each cell's initial (coarse) position estimate, build a small
        ``res x res`` grid of half-width ``window`` and evaluate the exact diffusion
        + noise Poisson log-posterior on it. Returns the local posterior mean (a
        sub-grid position, no Gaussian-shape assumption), its uncertainty, and the
        boundary posterior mass (an "enlarge the window" flag). Cost is
        ``batch x res^2 x n_spots`` per batch, independent of the effective resolution.

        Parameters
        ----------
        init_xy
            Initial per-cell positions, shape ``(batch, 2)`` (e.g. the coarse MLE).
        observed_counts
            Observed tag counts, shape ``(batch, n_tags)``.
        diff_const, noise_epsilon, scale, lambda_noise
            Same quantities used by :meth:`generative` (diffusion constant, per-cell
            noise fraction ``(batch,)``, library size ``(batch, 1)``, background
            profile ``(n_tags,)``).
        window
            Half-width of the local window.
        res
            Number of local grid points per axis.
        window_units
            ``"coarse"`` (default): ``window`` is in coarse-grid spacings, so the
            window auto-scales to contain the peak given the coarse init error, but
            its physical size (and hence the estimate) depends on the base grid.
            ``"physical"``: ``window`` is in absolute coordinate units (e.g. spot
            pitches), so the refinement is resolution-consistent across base grids;
            ensure it is >= the coarse spacing or the peak may fall outside (watch
            ``edge_mass``).

        Returns
        -------
        xy : ``(batch, 2)`` local posterior-mean position.
        err : ``(batch,)`` positional uncertainty (root-sum of local variances).
        edge_mass : ``(batch,)`` posterior mass on the window boundary (high => the
            window is too small / the initial estimate was off).
        """
        device = observed_counts.device
        b = observed_counts.shape[0]
        init_xy = init_xy.to(device)
        ex = self.diffusion_decoder.encoding_x.to(device)
        ey = self.diffusion_decoder.encoding_y.to(device)

        # coarse-grid spacing (per axis) that `window` is expressed in
        x_test, y_test = self.x_test, self.y_test
        nx = len(torch.unique(x_test))
        ny = len(torch.unique(y_test))
        dx = (x_test.max() - x_test.min()) / max(nx - 1, 1)
        dy = (y_test.max() - y_test.min()) / max(ny - 1, 1)

        if window_units == "physical":
            hw_x = hw_y = float(window)
        elif window_units == "coarse":
            hw_x, hw_y = window * dx.to(device), window * dy.to(device)
        else:
            raise ValueError(f"window_units must be 'coarse' or 'physical', got {window_units!r}")

        offs = torch.linspace(-1.0, 1.0, res, device=device)
        lx = init_xy[:, 0:1] + offs[None, :] * hw_x   # (b, res)
        ly = init_xy[:, 1:2] + offs[None, :] * hw_y   # (b, res)
        gx = lx[:, :, None].expand(b, res, res)
        gy = ly[:, None, :].expand(b, res, res)
        local = torch.stack([gx.reshape(b, -1), gy.reshape(b, -1)], dim=-1)  # (b, L, 2)

        dist = (local[:, :, 0:1] - ex[None, None, :]) ** 2 + (
            local[:, :, 1:2] - ey[None, None, :]
        ) ** 2  # (b, L, n_spots)
        norm = 1 / (2 * torch.pi * diff_const)
        kernel = norm * torch.exp(-dist / (2 * diff_const)) + 1e-12

        n_labels = self.diffusion_decoder.n_labels
        rate = torch.zeros(b, local.shape[1], n_labels, device=device)
        for label, spots in self.diffusion_decoder.encoding_map.items():
            rate[:, :, label] = kernel[:, :, spots].sum(-1)

        eps = noise_epsilon.to(device).reshape(b, 1, 1)
        ln = lambda_noise.to(device).reshape(1, 1, -1)
        combined = rate * (1 - eps) + ln * eps
        scaled = combined / combined.sum(-1, keepdim=True) * scale.to(device).reshape(b, 1, 1)
        scaled = scaled.clamp_min(self.dist_eps)

        logpmf = torch.distributions.Poisson(scaled).log_prob(observed_counts[:, None, :])
        loglik = logpmf.sum(-1)  # (b, L)
        # Numerically-stable local posterior. NB: torch.softmax mis-normalises these
        # large-magnitude Poisson log-likelihoods on CUDA (row sums != 1, so the
        # weighted mean below stops being a convex combination and escapes the
        # window); normalise explicitly instead.
        loglik = loglik - loglik.max(dim=-1, keepdim=True).values
        post = torch.exp(loglik)
        post = post / post.sum(dim=-1, keepdim=True)

        mean = (post[:, :, None] * local).sum(1)  # (b, 2)
        var = (post[:, :, None] * (local - mean[:, None, :]) ** 2).sum(1)
        err = var.sum(-1).sqrt()

        ring = torch.zeros(res, res, dtype=torch.bool, device=device)
        ring[0, :] = ring[-1, :] = ring[:, 0] = ring[:, -1] = True
        edge_mass = post.reshape(b, res, res)[:, ring].sum(-1)
        return mean, err, edge_mass

    def E_loglik_post(self, loglik, logpostprob):
        r"""Compute the posterior-weighted expected log-likelihood per cell.

        Evaluates :math:`\\sum_p \\log p(x \\mid z_p) \\cdot p(z_p \\mid x)`
        for each cell — the marginal log-likelihood approximated via the
        posterior-weighted sum over grid positions.

        Parameters
        ----------
        loglik
            Log-likelihood per cell per position,
            shape ``(batch_size, n_positions)``.
        logpostprob
            Log-posterior probabilities,
            shape ``(batch_size, n_positions)``.

        Returns
        -------
        torch.Tensor
            Per-cell expected log-likelihood, shape ``(batch_size,)``.
        """
        E_loglik_post_per_cell = torch.sum(
            loglik * torch.exp(logpostprob),
            axis=1,
        )
        return E_loglik_post_per_cell

    def plot_prior_dist(self, show=False):
        """Plot the prior distributions for visual hyperparameter inspection.

        Parameters
        ----------
        show
            If ``True``, call :func:`plt.show`. Otherwise return the axes.

        Returns
        -------
        numpy.ndarray of matplotlib.axes.Axes or None
            Array of two Axes objects when ``show=False``; ``None`` otherwise.
        """
        gamma_dist = self.prior_diffusion.log_prob(torch.arange(10**-6, 10, 0.01))
        beta_dist = self.prior_noise.log_prob(torch.arange(0, 1, 0.01))

        fig, ax = plt.subplots(1, 2, figsize=(6, 3))
        ax[0].plot(np.arange(0, 10, 0.01), np.exp(gamma_dist))
        ax[0].set_title(f"diffusion prior ({self.prior_diffusion})")
        ax[1].plot(torch.arange(0, 1, 0.01), np.exp(beta_dist))
        ax[1].set_title(f"noise prior ({self.prior_noise})")
        if show:
            plt.show()
        else:
            return ax

    def make_grid(
        self,
        grid_oversampling: float,
        encoding_x: Iterable,
        encoding_y: Iterable,
        grid_x_offset: float,
        grid_y_offset: float,
    ):
        """Build a regular 2-D grid over the spatial domain of the array.

        The grid spans the bounding box of the spot coordinates. The number
        of grid points along each axis equals the number of unique spot
        coordinates on that axis multiplied by ``grid_oversampling``.

        Parameters
        ----------
        grid_oversampling
            Number of grid points per unique spot coordinate. Values > 1
            produce a finer grid than the array itself.
        encoding_x
            x-coordinates of the array spots.
        encoding_y
            y-coordinates of the array spots.
        grid_x_offset
            Translational offset added to all grid x-coordinates.
        grid_y_offset
            Translational offset added to all grid y-coordinates.

        Returns
        -------
        torch.Tensor
            Grid coordinates, shape ``(n_grid_points, 2)``, where
            ``n_grid_points = nx * ny``.
        """
        x_spots = len(set(encoding_x.numpy()))
        y_spots = len(set(encoding_y.numpy()))
        x_test, y_test = torch.meshgrid(
            torch.linspace(
                torch.min(encoding_x),
                torch.max(encoding_x),
                int(x_spots * grid_oversampling),
                dtype=torch.float,
            ),
            torch.linspace(
                torch.min(encoding_y),
                torch.max(encoding_y),
                int(y_spots * grid_oversampling),
                dtype=torch.float,
            ),
            indexing="xy",
        )
        self.x_test = torch.ravel(x_test) + grid_x_offset
        self.y_test = torch.ravel(y_test) + grid_y_offset
        xy = torch.stack([self.x_test, self.y_test]).T
        return xy
