import itertools
from collections.abc import Iterable
from typing import Literal

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import torch

from ._module import DiffusionDecoder, DiffusionModuleVB


class make_test_data(DiffusionDecoder):
    """
    A class to generate dummy data for the diffusionVAE model.

    This class extends :class:`DiffusionDecoder` to simulate spatial count data,
    which can be used for testing and validation purposes.

    Parameters
    ----------
    diffusion_constant : float
        The constant defining the diffusion process.
    scale : float
        Scaling factor for the signal rates.
    diffusion_model_kwargs : dict, default={}
        Additional keyword arguments for the diffusion model.
    downsample : int, default=0
        Number of data points to downsample to. If 0, no downsampling is performed.
    encoding_dict
        Dictionary output from :meth:`encoding_converters.from_scienion_print_file`,
        or ``None`` to generate a random array pattern.
    lambda_noise
        Noise level (scalar) or per-tag noise array.
    approach
        ``"abs"`` — ``lambda_noise`` is an absolute background rate.
        ``"rel"`` — ``lambda_noise`` is the fractional background contribution
        and must be in ``[0, 1]``.
    n_labels : int, default=96
        Number of different labels/tags.
    max_n_spots : int, default=48
        Square root of the number of spots in the array.
    hexagonal : bool, default=False
        If True, spots are arranged in a hexagonal grid.
    seed : int, default=7
        Seed for the random array layout and for the Poisson draw of the counts. The cell
        positions use the separate ``seed`` of :meth:`generate_data` (pass it via kwargs).
    **kwargs
        Additional keyword arguments passed to self.generate_data function
    """

    def __init__(
        self,
        diffusion_constant: float,
        scale: float,
        diffusion_model_kwargs: dict = None,
        downsample: int = 0,
        encoding_dict: dict = None,
        lambda_noise: float | Iterable[float] = 0,
        approach: Literal["abs", "rel"] = "abs",
        n_labels: int = 96,
        max_n_spots: int = 48,
        hexagonal: bool = False,
        fit_to_array: bool = False,
        fit_margin: float = 0.0,
        plot: bool = True,
        seed: int = 7,
        **kwargs,
    ):

        if diffusion_model_kwargs is None:
            diffusion_model_kwargs = {}
        self.lambda_noise = lambda_noise

        # build the encoding/array first so the shape can optionally be fit to it
        if encoding_dict is None:
            self.make_array(
                n_labels,
                max_n_spots,
                hexagonal,
                seed,
            )
        else:
            self.x_enc = encoding_dict['encoding_x_position']
            self.y_enc =  encoding_dict['encoding_y_position']
            self.encodings = encoding_dict['numerical_encoding']
            self.n_labels = len({i for tup in self.encodings for i in tup})
            self.n_spots = len(self.encodings)

        # generate the target shape (ground-truth cell positions)
        self.generate_data(**kwargs)
        if fit_to_array:
            # Rescale the shape so the cells lie within the array bounding box.
            # Useful for benchmarking, where positions must be localisable.
            self._fit_shape_to_array(margin=fit_margin)

        z = torch.tensor(np.array([self.x_img, self.y_img]).T)
        if downsample:
            z = z[:downsample]
            self.x_img = self.x_img[:downsample]
            self.y_img = self.y_img[:downsample]

        # generate tag counts; `seed` also fixes the Poisson draw, without touching the
        # global torch random state
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if approach == "abs":
                super().__init__(
                    self.encodings,
                    torch.tensor(self.x_enc),
                    torch.tensor(self.y_enc),
                )
                self.lambda_signal = self.forward(
                    z = z,
                    diffusion_constant = diffusion_constant,
                ) * scale
                self.combined_rate = self.lambda_signal + lambda_noise

                # sample from Poisson
                self.count_data = torch.distributions.Poisson(self.combined_rate).sample()

            elif approach == "rel":
                if lambda_noise > 1:
                    print("for approach 'rel' lambda>_noise must be [0,1]")
                    raise ValueError
                module = DiffusionModuleVB(
                    n_input=self.n_labels,
                    encodings=self.encodings,
                    encoding_x=self.x_enc,
                    encoding_y=self.y_enc,
                    method="MLE",
                    grid_approximation=False,
                )
                out_dic = module.generative(
                    z=z,
                    diff_const=diffusion_constant,
                    noise_epsilon=lambda_noise,
                    scale=scale,
                    lambda_noise=torch.ones(self.n_labels)/self.n_labels,
                    precomputed_distances=None,
                )
                self.lambda_signal = out_dic['lambda_signal']*scale
                self.count_data = out_dic['expected_counts']
                self.combined_rate = out_dic['lambda_scaled']
            else:
                print(f"approach must be 'abs' or'rel' but was '{approach}'")
                raise ValueError

        adata = ad.AnnData(X = np.array(self.count_data))
        adata.layers['rate_signal'] = np.array(self.lambda_signal)
        adata.obs['batch'] = np.ones(len(adata))
        self.adata = adata

        # make some plots
        if plot:
            self.plot_test_data()

    def generate_data(
        self,
        num_points: int = 400,
        radius: int = 24,
        num_points_circle1: int = 200,
        num_points_circle2: int = 100,
        num_points_circle3: int = 50,
        radius_circle1: int = 41,
        radius_circle2: int = 22,
        radius_circle3: int = 13,
        crescent1_center: tuple[float, float] = (16, -40),
        crescent2_center: tuple[float, float] = (-10, 10),
        circle1_center: tuple[float, float] = (3, 1),
        circle2_center: tuple[float, float] = (11, 9),
        circle3_center: tuple[float, float] = (-17, 15),
        seed: int = 0,
    ) -> None:
        """
        Generates a target shape for the test data.

        Parameters
        ----------
        num_points : int, default=400
            Total number of points in the generated shape.
        radius : int, default=24
            Radius for the crescents.
        num_points_circle1 : int, default=200
            Number of points in the first circle.
        num_points_circle2 : int, default=100
            Number of points in the second circle.
        num_points_circle3 : int, default=50
            Number of points in the third circle.
        radius_circle1 : int, default=41
            Radius of the first circle.
        radius_circle2 : int, default=22
            Radius of the second circle.
        radius_circle3 : int, default=13
            Radius of the third circle.
        crescent1_center, crescent2_center : tuple of float
            (x, y) centres of the two interdigitating crescents.
        circle1_center, circle2_center, circle3_center : tuple of float
            (x, y) centres of the three concentric circles.
        seed : int, default=0
            Seed for the random number generator.

        Notes
        -----
        The component centres span a wide range by default; pass
        ``fit_to_array=True`` to :class:`make_test_data` to rescale the shape
        into the array bounding box (so the cells are localisable).
        """
        np.random.seed(seed)
        # generate some target shape
        # Generate interdigitating demi-circles
        angle_range = np.linspace(0, np.pi, num_points)
        crescent1_x = radius * np.cos(angle_range) + np.random.normal(
            crescent1_center[0], 2, num_points
        )
        crescent1_y = radius * np.sin(angle_range) + np.random.normal(
            crescent1_center[1], 2, num_points
        )
        crescent2_x = -radius * np.cos(angle_range) + np.random.normal(
            crescent2_center[0], 2, num_points
        )
        crescent2_y = -radius * np.sin(angle_range) + np.random.normal(
            crescent2_center[1], 2, num_points
        )

        # Generate circles within each other
        angle_range_circle1 = np.linspace(0, 2 * np.pi, num_points_circle1)
        angle_range_circle2 = np.linspace(0, 2 * np.pi, num_points_circle2)
        angle_range_circle3 = np.linspace(0, 2 * np.pi, num_points_circle3)
        circle1_x = radius_circle1 * np.cos(angle_range_circle1) + circle1_center[0]
        circle1_y = radius_circle1 * np.sin(angle_range_circle1) + circle1_center[1]
        circle2_x = radius_circle2 * np.cos(angle_range_circle2) + circle2_center[0]
        circle2_y = radius_circle2 * np.sin(angle_range_circle2) + circle2_center[1]
        circle3_x = radius_circle3 * np.cos(angle_range_circle3) + circle3_center[0]
        circle3_y = radius_circle3 * np.sin(angle_range_circle3) + circle3_center[1]

        # stack the point clouds
        x_img = np.hstack([crescent1_x, crescent2_x, circle1_x, circle2_x, circle3_x])
        y_img = np.hstack([crescent1_y, crescent2_y, circle1_y, circle2_y, circle3_y])
        self.n_cells = len(x_img)

        # shuffle them
        _shuffle_idx = np.arange(self.n_cells)
        np.random.shuffle(_shuffle_idx)
        self.y_img = y_img[_shuffle_idx]
        self.x_img = x_img[_shuffle_idx]

    def _fit_shape_to_array(self, margin: float = 0.0) -> None:
        """Linearly rescale the ground-truth shape into the array bounding box.

        Each axis is min-max scaled independently to the spot extent, optionally
        shrunk by ``margin`` (a fraction of the extent) on each side. Requires
        ``self.x_enc`` / ``self.y_enc`` to be set (i.e. the array built first).
        """
        for img_attr, enc in (("x_img", self.x_enc), ("y_img", self.y_enc)):
            v = np.asarray(getattr(self, img_attr), dtype=float)
            lo, hi = float(np.min(enc)), float(np.max(enc))
            rng = hi - lo
            lo, hi = lo + margin * rng, hi - margin * rng
            vmin, vmax = v.min(), v.max()
            if vmax > vmin:
                v = (v - vmin) / (vmax - vmin) * (hi - lo) + lo
            setattr(self, img_attr, v)

    def make_array(
        self,
        n_labels: int = 96,
        max_n_spots: int = 48,
        hexagonal: bool = False,
        seed: int = 7
    ) -> None:
        """
        Creates a simulated array of spots for spatial encoding.

        Parameters
        ----------
        n_labels : int, default=96
            Number of different labels/tags.
        max_n_spots : int, default=48
            Maximum number of spots in the array.
        hexagonal : bool, default=False
            If True, spots are arranged in a hexagonal grid.
        seed : int, default=7
            Seed for the random number generator.
        """
        np.random.seed(seed)
        labels = list(np.arange(n_labels))
        encodings = list(itertools.combinations(labels, 2))
        np.random.shuffle(encodings)

        # spot positions of the emitters
        n_spots = np.min([max_n_spots, int(np.sqrt(len(encodings)))])

        self.x_enc = np.array(list(np.arange(0,n_spots*2,2))*n_spots) - n_spots
        self.y_enc = np.ravel(np.ones(n_spots)[None,:]*np.arange(0,n_spots*2,2)[:,None]) - n_spots
        if hexagonal:
            self.y_enc[::2] += 1

        # to truncate encodings to the actually used ones
        encodings_trunc = encodings[:len(self.x_enc)]
        n_labels2 = len({i for tup in encodings_trunc for i in tup})
        if n_labels2 != n_labels:
            self.make_array(n_labels2, max_n_spots, hexagonal, seed)
        else:
            self.encodings = encodings_trunc
            self.n_labels = n_labels
            self.n_spots = len(self.encodings)

    def plot_test_data(self) -> None:
        """Plot the generated test data for visual inspection.

        Produces a three-panel figure showing the spatial layout of array
        spots and cells (coloured by total tag count), the tag-rate matrix
        for the first 32 cells, and the count matrix for the first 32 cells,
        plus a ranked total-rate curve comparing signal and signal-plus-noise.
        """
        fig = plt.figure(figsize=(24,6))
        ax = fig.add_subplot(1,3,1)
        ax.set_aspect('equal')

        ax.scatter(self.y_enc, self.x_enc, s=20, marker='+')
        cbar = ax.scatter(self.y_img, self.x_img, s=10,
                    cmap='magma', c=torch.sum(self.count_data, axis=1), vmin=0)
        ax.set_aspect('equal')
        plt.colorbar(cbar)

        ax2 = fig.add_subplot(2,3,2)
        ax2.imshow(np.array(self.combined_rate[:32,:]))
        ax2.set_title('tag rate')

        ax3 = fig.add_subplot(2,3,5)
        ax3.imshow(np.array(self.count_data[:32,:]))
        ax3.set_title('tag count')

        _srt_idx = np.argsort(torch.sum(self.combined_rate, axis=1).numpy())[::-1]
        ax4 = fig.add_subplot(2,6,11)
        ax4.plot(torch.sum(self.combined_rate, axis=1).numpy()[_srt_idx], label="signal+noise")
        ax4.plot(torch.sum(self.lambda_signal, axis=1).numpy()[_srt_idx], label="signal")
        ax4.set_xlabel('cell rank')
        ax4.set_ylabel('total tag rate')
        ax4.legend()
        plt.show()


