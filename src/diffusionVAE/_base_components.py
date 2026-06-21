import collections
from collections.abc import Iterable

import torch
from torch import nn


def one_hot(index: torch.Tensor, n_cat: int) -> torch.Tensor:
    """One-hot encode an index tensor (scvi.nn.one_hot was removed in scvi>=1.3)."""
    onehot = torch.zeros(index.size(0), n_cat, device=index.device)
    onehot.scatter_(1, index.type(torch.long), 1)
    return onehot.type(torch.float32)


class flexFCLayers(nn.Module):
    """Fully-connected layer stack with per-layer width control and covariate injection.

    Extends the scVI-tools ``FCLayers`` design to support an arbitrary number
    of nodes per hidden layer, specified as a list rather than a fixed width
    and depth.

    Parameters
    ----------
    n_in
        Dimensionality of the input.
    n_out
        Dimensionality of the output.
    hidden_dims
        Number of nodes in each hidden layer, e.g. ``[128, 64]`` gives two
        hidden layers of width 128 then 64.
    n_cat_list
        A list containing, for each category of interest, the number of
        categories. Each category is included via one-hot encoding.
    dropout_rate
        Dropout rate applied to each hidden layer.
    use_batch_norm : bool, default=True
        Whether to have `BatchNorm` layers or not.
    use_layer_norm : bool, default=False
        Whether to have `LayerNorm` layers or not.
    use_activation : bool, default=True
        Whether to have layer activation or not.
    bias : bool, default=True
        Whether to learn bias in linear layers or not.
    inject_covariates : bool, default=True
        Whether to inject covariates in each layer, or just the first (default).
    activation_fn : nn.Module, default=nn.GELU
        The activation function to use.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        hidden_dims: list[int] = None,
        n_cat_list: Iterable[int] | None = None,
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        use_layer_norm: bool = False,
        use_activation: bool = True,
        bias: bool = True,
        inject_covariates: bool = True,
        activation_fn: type[nn.Module] = nn.GELU,
    ):
        if hidden_dims is None:
            hidden_dims = [128]
        super().__init__()
        self.inject_covariates = inject_covariates
        layers_dim = [n_in] + hidden_dims + [n_out]

        if n_cat_list is not None:
            # n_cat = 1 will be ignored
            self.n_cat_list = [n_cat if n_cat > 1 else 0 for n_cat in n_cat_list]
        else:
            self.n_cat_list = []

        cat_dim = sum(self.n_cat_list)
        self.fc_layers = nn.Sequential(
            collections.OrderedDict(
                [
                    (
                        f"Layer {i}",
                        nn.Sequential(
                            nn.Linear(
                                n_in + cat_dim * self.inject_into_layer(i),
                                n_out,
                                bias=bias,
                            ),
                            # non-default params come from defaults in
                            # original Tensorflow implementation
                            nn.BatchNorm1d(n_out, momentum=0.01, eps=0.001)
                            if use_batch_norm
                            else None,
                            nn.LayerNorm(n_out, elementwise_affine=False)
                            if use_layer_norm
                            else None,
                            activation_fn() if use_activation else None,
                            nn.Dropout(p=dropout_rate) if dropout_rate > 0 else None,
                        ),
                    )
                    for i, (n_in, n_out) in enumerate(
                        zip(layers_dim[:-1], layers_dim[1:], strict=False)
                    )
                ]
            )
        )

    def inject_into_layer(self, layer_num: int) -> bool:
        """Return whether covariates should be concatenated at the given layer.

        Parameters
        ----------
        layer_num
            Zero-based index of the layer.

        Returns
        -------
        bool
            ``True`` if covariates should be injected at this layer.
        """
        user_cond = layer_num == 0 or (layer_num > 0 and self.inject_covariates)
        return user_cond

    def set_online_update_hooks(self, hook_first_layer: bool = True) -> None:
        """Register gradient hooks for online (partial) fine-tuning.

        Freezes the non-covariate weight gradients in all linear layers so
        that only the covariate embedding columns are updated during fine-tuning.

        Parameters
        ----------
        hook_first_layer
            If ``False``, skip registering hooks on the first layer.
        """
        self.hooks = []

        def _hook_fn_weight(grad):
            categorical_dims = sum(self.n_cat_list)
            new_grad = torch.zeros_like(grad)
            if categorical_dims > 0:
                new_grad[:, -categorical_dims:] = grad[:, -categorical_dims:]
            return new_grad

        def _hook_fn_zero_out(grad):
            return grad * 0

        for i, layers in enumerate(self.fc_layers):
            for layer in layers:
                if i == 0 and not hook_first_layer:
                    continue
                if isinstance(layer, nn.Linear):
                    if self.inject_into_layer(i):
                        w = layer.weight.register_hook(_hook_fn_weight)
                    else:
                        w = layer.weight.register_hook(_hook_fn_zero_out)
                    self.hooks.append(w)
                    b = layer.bias.register_hook(_hook_fn_zero_out)
                    self.hooks.append(b)

    def forward(self, x: torch.Tensor, *cat_list: int) -> torch.Tensor:
        """Forward computation on ``x``.

        Parameters
        ----------
        x
            tensor of values with shape ``(n_in,)``
        cat_list
            list of category membership(s) for this sample

        Returns
        -------
        :class:`torch.Tensor`
            tensor of shape ``(n_out,)``
        """
        # This list may contain unused indices for flexibility across different scenarios
        one_hot_cat_list = []

        if len(self.n_cat_list) > len(cat_list):
            raise ValueError(
                "nb. categorical args provided doesn't match init. params."
            )
        for n_cat, cat in zip(self.n_cat_list, cat_list, strict=False):
            if n_cat and cat is None:
                raise ValueError("cat not provided while n_cat != 0 in init. params.")
            if n_cat > 1:  # n_cat = 1 will be ignored - no additional information
                if cat.size(1) != n_cat:
                    one_hot_cat = one_hot(cat, n_cat)
                else:
                    one_hot_cat = cat  # cat has already been one_hot encoded
                one_hot_cat_list += [one_hot_cat]
        for i, layers in enumerate(self.fc_layers):
            for layer in layers:
                if layer is not None:
                    if isinstance(layer, nn.BatchNorm1d):
                        if x.dim() == 3:
                            x = torch.cat(
                                [(layer(slice_x)).unsqueeze(0) for slice_x in x], dim=0
                            )
                        else:
                            x = layer(x)
                    else:
                        if isinstance(layer, nn.Linear) and self.inject_into_layer(i):
                            if x.dim() == 3:
                                one_hot_cat_list_layer = [
                                    o.unsqueeze(0).expand(
                                        (x.size(0), o.size(0), o.size(1))
                                    )
                                    for o in one_hot_cat_list
                                ]
                            else:
                                one_hot_cat_list_layer = one_hot_cat_list
                            x = torch.cat((x, *one_hot_cat_list_layer), dim=-1)
                        x = layer(x)
        return x
