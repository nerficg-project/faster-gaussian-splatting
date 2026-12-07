"""FasterGS/utils.py"""

import io
import warnings
import contextlib
from dataclasses import dataclass

import numpy as np
import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import BasicPointCloud
from Logging import Logger
from Optim.knn_utils import compute_root_mean_squared_knn_distances


def enable_expandable_segments() -> bool:
    """Return True if 'expandable_segments' allocator feature is available on this device."""
    torch.cuda.memory._set_allocator_settings('expandable_segments:True')
    stderr_buffer = io.StringIO()
    with contextlib.redirect_stderr(stderr_buffer), warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter('always')
        torch.empty(1, device='cuda')  # allocate gpu memory to trigger potential warning
    stderr_output = stderr_buffer.getvalue()
    for warning in caught_warnings:
        if 'expandable_segments' in str(warning.message):
            return False
    if 'expandable_segments' in stderr_output:
        return False
    return True


def carve(points: torch.Tensor, dataset: BaseDataset, in_all_frustums: bool, enforce_alpha: bool) -> torch.Tensor:
    """
    Carves away points based on visibility and alpha.
    - Points that are never in-frustum in any view are removed.
    - If in_all_frustums=True, points not in-frustum in all views are removed.
    - If enforce_alpha=True, points that project to a pixel with alpha=0 in any view (where the point is in-frustum) are removed.
    """
    Logger.log_info(f'removing points that would not be visible in any training view (in_all_frustums={in_all_frustums}, enforce_alpha={enforce_alpha})')
    in_frustum_any = torch.zeros(points.shape[0], dtype=torch.bool, device=points.device)
    in_frustum_all = torch.ones_like(in_frustum_any)
    in_alpha_all = torch.ones_like(in_frustum_any)
    dilation_kernel = torch.ones(1, 1, 3, 3) if enforce_alpha else None
    for view in dataset:
        xy_screen, _, in_frustum = view.project_points(points)
        in_frustum_any |= in_frustum
        if in_all_frustums:
            in_frustum_all &= in_frustum
        if enforce_alpha and in_frustum.any():
            alpha_gt = view.alpha
            if alpha_gt is None:
                alpha_gt = view.segmentation
            if alpha_gt is None:
                continue
            alpha_gt = torch.nn.functional.conv2d(alpha_gt[None], dilation_kernel, padding=1)[0] > 0
            xy_screen = torch.floor(xy_screen[in_frustum]).long()
            valid_alpha = alpha_gt[0, xy_screen[:, 1], xy_screen[:, 0]] > 0
            in_alpha_all[in_frustum] &= valid_alpha
    valid_mask = in_frustum_any & in_alpha_all & in_frustum_all
    return points[valid_mask].contiguous()


def rgb_to_sh0(rgb: float | torch.Tensor, base_color: float = 0.5) -> float | torch.Tensor:
    """Inverse of the color activation applied in the rasterizer for inputs in [0, inf)."""
    SH_C0 = 0.28209479177387814  # 1/(2*sqrt(pi))
    return (rgb - base_color) / SH_C0


@dataclass(init=False)
class GaussianPointCloud(BasicPointCloud):
    """Point cloud with per-point Gaussian attributes, missing attributes default to those of the original 3DGS implementation."""
    _scales: torch.Tensor | None = None  # (N, 3) tensor containing the scales (optional)
    _rotations: torch.Tensor | None = None  # (N, 4) tensor containing unit quaternions in (w, x, y, z) order (optional)
    _opacities: torch.Tensor | None = None  # (N, 1) tensor containing the opacities in (0, 1) (optional)
    _initial_scale_multiplier: float = 1.0  # multiplier applied to all scales
    _initial_opacity: float = 0.1  # opacity used if no opacities are given

    def __init__(
        self,
        positions: torch.Tensor,
        colors: torch.Tensor | None = None,
        scales: torch.Tensor | None = None,
        initial_scale_multiplier: float = 1.0,
        rotations: torch.Tensor | None = None,
        opacities: torch.Tensor | None = None,
        initial_opacity: float = 0.1,
    ) -> None:
        self.positions = positions
        self.colors = colors if colors is not None else torch.full_like(positions, 0.5)
        self._scales, self._rotations, self._opacities = scales, rotations, opacities
        self._initial_scale_multiplier, self._initial_opacity = initial_scale_multiplier, initial_opacity
        self.__post_init__()

    def __post_init__(self):
        """Validates the input data and moves it to RAM as float32."""
        for name, n_channels in (('scales', 3), ('rotations', 4), ('opacities', 1)):
            if (val := getattr(self, f'_{name}')) is not None and val.shape != (self.positions.shape[0], n_channels):
                raise Framework.DatasetError(f'{name} must have shape (N, {n_channels}), got {val.shape}')
        super().__post_init__()

    def __repr__(self):
        return f'GaussianPointCloud with {self.n_points:,} points'

    @property
    def scales(self) -> torch.Tensor:
        """Returns the scales (N, 3) times the initial scale multiplier, defaulting to the root mean squared distance to the three nearest neighbors."""
        scales = self._scales
        if scales is None:
            scales = compute_root_mean_squared_knn_distances(self.positions)[:, None].repeat(1, 3)
        return self._initial_scale_multiplier * scales

    @property
    def rotations(self) -> torch.Tensor:
        """Returns the rotations as unit quaternions (N, 4), defaulting to identity."""
        rotations = self._rotations
        if rotations is None:
            rotations = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=self.positions.device).repeat(self.n_points, 1)
        return rotations

    @property
    def opacities(self) -> torch.Tensor:
        """Returns the opacities (N, 1), defaulting to the initial opacity."""
        opacities = self._opacities
        if opacities is None:
            opacities = torch.full((self.n_points, 1), self._initial_opacity, dtype=torch.float32, device=self.positions.device)
        return opacities

    def transform(self, transform: torch.Tensor | np.ndarray) -> None:
        """Applies a rigid transformation to the point cloud."""
        if self._scales is not None and (self._scales != self._scales[:, :1]).any():
            raise NotImplementedError('transforming anisotropic Gaussians is currently not supported')
        super().transform(transform)

    def normalize(self, center: torch.Tensor, scale: float | torch.Tensor) -> None:
        """Centers and scales the point cloud."""
        super().normalize(center, scale)
        if self._scales is not None:
            self._scales *= scale
