r"""Template matching of 3D positions over all the tilts at once (optional: needs PyTorch).

2D template matching searches every tilt image on its own: each one keeps its best
orientation, whatever the others found. On low-dose tilts this is close to detecting dense
blobs of the size of the particle, because the orientation of a particle is rarely found on
a single tilt. This module scores a 3D position with *one* orientation shared by all the
tilts, which is what tells the particle from other dense objects:

.. math::

    z(x, A) = \frac{\sum_i \langle d_i(P_i x), t_i(A) \rangle}{\sqrt{\sum_i \|t_i(A)\|^2}}

where ``d_i`` is the whitened tilt image ``i`` around the projection of ``x`` and ``t_i(A)``
the signal expected there from the template in orientation ``A``: its projection along the
beam of that tilt, with the CTF, the radiation damage, the dose and the transmission of the
tilt, and the same whitening. It is the matched filter of the whole tilt-series, in units of
the standard deviation of the noise. The score of a position is the maximum over the
orientations and over small 3D shifts.

In Fourier space the sum over the tilts and the frequencies is a dot product, so the scores
of many positions and orientations are one matrix product (positions x orientations).

The Fourier slices and the CTF come from the libraries of Leopard-EM (``torch-fourier-slice``,
``torch-ctf``), with its conventions: Euler angles are ``ZYZ`` in degrees.

This module imports PyTorch, and only when it is used.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from parapick.matching.acquisition import Optics, TiltCtf
from parapick.matching.schedule import (
    Acquisition,
    ScheduleConstants,
    TiltImage,
    _mean_attenuation,
    _transmission,
)

__all__ = ["CoherentResult", "CoherentSettings", "TiltView", "match_positions", "shift_grid"]

logger = logging.getLogger(__name__)

BAND_EDGE = 0.02
"""Soft edge of the band-pass, cycles/px."""
NOISE_BAND = (0.7, 0.95)
"""Fractions of Nyquist where the noise is taken to be shot noise (to scale the whitening)."""
POSITION_BLOCK = 1024
"""Positions multiplied at once with a chunk of orientations."""


@dataclass(frozen=True)
class CoherentSettings:
    """How positions are matched.

    Attributes
    ----------
    resolution
        Low-pass of the match (Å). The orientation of a particle is found from its shape at
        this resolution.
    angular_step
        Step of the orientations (degrees).
    search_range
        Largest shift of a position along each axis (Å).
    search_step
        Step of the shifts (Å).
    symmetry
        Symmetry of the template, to restrict the orientations.
    orientation_chunk
        Orientations projected at once (memory).
    """

    resolution: float
    angular_step: float
    search_range: float = 0.0
    search_step: float = 0.0
    symmetry: str = "C1"
    orientation_chunk: int = 2048

    def __post_init__(self) -> None:
        if not self.resolution > 0 or not self.angular_step > 0:
            raise ValueError("resolution and angular_step must be positive")
        if self.search_range < 0 or (self.search_range > 0 and not self.search_step > 0):
            raise ValueError("search_range needs a positive search_step")


@dataclass(frozen=True)
class TiltView:
    """One tilt image and what is known about it.

    Attributes
    ----------
    image
        The tilt image, at the pixel size of the match.
    projection, translation
        ``y = projection @ x + translation`` maps the specimen (Å) to the image (Å).
    ctf
        CTF of the tilt.
    tilt
        Angle, pre-exposure and dose of the tilt.
    """

    image: NDArray[np.float32]
    projection: NDArray[np.float64]
    translation: NDArray[np.float64]
    ctf: TiltCtf
    tilt: TiltImage


@dataclass(frozen=True)
class CoherentResult:
    """Best match of each position.

    Attributes
    ----------
    scores
        ``(P,)`` matched-filter score, in standard deviations of the noise.
    shifts
        ``(P, 3)`` shift of the best match (Å): the particle is at ``position + shift``.
    euler_angles
        ``(P, 3)`` orientation of the best match: ``ZYZ`` Euler angles (degrees) of the
        rotation ``A`` from the specimen to the template frame's image, such that the
        template is searched on tilt ``i`` with the rotation ``A R_i^T`` of Leopard-EM
        (``R_i`` being the rotation of the tilt).
    n_tilts
        ``(P,)`` tilts whose image contains the position.
    n_orientations, n_shifts
        Size of the search of each position.
    """

    scores: NDArray[np.float64]
    shifts: NDArray[np.float64]
    euler_angles: NDArray[np.float64]
    n_tilts: NDArray[np.intp]
    n_orientations: int
    n_shifts: int


def shift_grid(search_range: float, search_step: float) -> NDArray[np.float64]:
    """``(S, 3)`` shifts of a cubic grid within ``search_range`` of the origin (Å)."""
    if search_range <= 0:
        return np.zeros((1, 3))
    n = math.floor(search_range / search_step + 1e-6)
    axis = np.arange(-n, n + 1) * search_step
    return np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)


def _edge(k: Any, cutoff: float) -> Any:
    """Raised cosine from 0 to 1 around ``cutoff`` (cycles/px)."""
    import torch

    return 0.5 * (1.0 - torch.cos(math.pi * torch.clamp((k - cutoff) / BAND_EDGE + 0.5, 0, 1)))


def _band(k: Any, low: float, high: float) -> Any:
    band = _edge(k, low)
    return band * (1.0 - _edge(k, high)) if high < 0.5 - BAND_EDGE else band


def _noise_amplitude(image_dft: Any, shape: tuple[int, int]) -> Any:
    """Radial amplitude of the image, 1 where the noise is shot noise: ``(bins,)`` up to Nyquist."""
    import torch

    height, width = shape
    device = image_dft.device
    fy = torch.fft.fftfreq(height, device=device)[:, None]
    fx = torch.fft.rfftfreq(width, device=device)[None, :]
    bins = min(height, width) // 2
    index = torch.clamp((torch.sqrt(fy**2 + fx**2) * 2 * bins).long(), max=bins - 1).flatten()
    power = torch.zeros(bins, device=device).index_add_(0, index, (image_dft.abs() ** 2).flatten())
    count = torch.zeros(bins, device=device).index_add_(0, index, torch.ones_like(index).float())
    amplitude = torch.sqrt(power / count.clamp(min=1))
    low, high = (int(f * bins) for f in NOISE_BAND)
    reference = amplitude[low:high].mean()
    return amplitude / reference, index.reshape(image_dft.shape)


def match_positions(
    views: Sequence[TiltView],
    positions: NDArray[np.float64],
    template: NDArray[np.float32],
    *,
    pixel_size: float,
    acquisition: Acquisition,
    optics: Optics,
    settings: CoherentSettings,
    constants: ScheduleConstants | None = None,
    device: str | None = None,
) -> CoherentResult:
    """Match the template at 3D positions over all the tilts (see the module documentation).

    Parameters
    ----------
    views
        The tilt images with their geometry, CTF and dose.
    positions
        ``(P, 3)`` positions in the specimen frame (Å).
    template
        Cubic template volume at ``pixel_size`` (density positive, as for Leopard-EM).
    pixel_size
        Å/px of the tilt images and of the template.
    acquisition
        Thickness of the sample, diameter of the particle and whether the images are energy
        filtered: they set the high-pass and the weight of each tilt.
    optics
        Voltage, spherical aberration and amplitude contrast.
    settings
        Resolution, orientations and shifts of the search.
    constants
        Constants of the damage and transmission models.
    device
        PyTorch device. Default: the GPU if there is one.
    """
    import roma
    import torch
    from leopard_em.pydantic_models.config import OrientationSearchConfig
    from leopard_em.utils.fourier_slice import volume_to_rfft_fourier_slice
    from torch_ctf import calculate_ctf_2d
    from torch_fourier_slice import extract_central_slices_rfft_3d

    c = constants or ScheduleConstants()
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    n_positions, n_tilts = len(positions), len(views)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    box = int(template.shape[0])
    if template.ndim != 3 or len(set(template.shape)) != 1 or box % 2:
        raise ValueError("The template must be a cubic volume with an even size")

    with torch.no_grad():
        template_dft = volume_to_rfft_fourier_slice(torch.as_tensor(template, device=dev).float())
        ky = torch.fft.fftfreq(box, device=dev)[:, None]
        kx = torch.fft.rfftfreq(box, device=dev)[None, :]
        k = torch.sqrt(ky**2 + kx**2)  # cycles/px
        k_low = pixel_size / (c.highpass_factor * acquisition.particle_diameter)
        k_high = min(pixel_size / settings.resolution, 0.5)
        band = _band(k, k_low, k_high)
        keep = band > 1e-3
        n_freq = int(keep.sum())
        # Half-plane of a real transform: the other half counts twice
        hermitian = torch.where((kx == 0) | (kx == 0.5), 1.0, 2.0).expand(box, box // 2 + 1)
        weight = hermitian[keep].sqrt()
        freq_x = (kx * box).expand(box, box // 2 + 1)[keep]
        freq_y = (ky * box).expand(box, box // 2 + 1)[keep]
        k_angstrom = (k / pixel_size).clamp(min=1e-4).cpu().numpy().astype(np.float64)

        # The expected signal of each tilt (but the projection) and its rotation
        signal = torch.zeros((n_tilts, n_freq), device=dev)
        rotations = torch.zeros((n_tilts, 3, 3), device=dev)
        filtered = []
        for i, view in enumerate(views):
            image = torch.as_tensor(np.asarray(view.image), device=dev).float()
            height, width = image.shape
            image_dft = torch.fft.rfft2(image - image.mean())
            amplitude, index = _noise_amplitude(image_dft, (height, width))
            fy = torch.fft.fftfreq(height, device=dev)[:, None]
            fx = torch.fft.rfftfreq(width, device=dev)[None, :]
            image_band = _band(torch.sqrt(fy**2 + fx**2), k_low, k_high)
            whitened = torch.fft.irfft2(
                image_dft * image_band / amplitude[index], s=(height, width)
            )
            # Unit variance per frequency of the band
            whitened = whitened / whitened.std() * math.sqrt(float((image_band**2).mean()))
            filtered.append(whitened)

            bins = amplitude.shape[0]
            whitening = 1.0 / amplitude[torch.clamp((k * 2 * bins).long(), max=bins - 1)]
            ctf = calculate_ctf_2d(
                defocus=0.5 * (view.ctf.defocus_u + view.ctf.defocus_v) * 1e-4,
                astigmatism=0.5 * abs(view.ctf.defocus_u - view.ctf.defocus_v) * 1e-4,
                astigmatism_angle=view.ctf.astigmatism_angle,
                voltage=optics.voltage,
                spherical_aberration=optics.spherical_aberration,
                amplitude_contrast=optics.amplitude_contrast,
                phase_shift=view.ctf.phase_shift,
                pixel_size=pixel_size,
                image_shape=(box, box),
                rfft=True,
                fftshift=False,
            ).to(dev)
            start = view.tilt.pre_exposure
            damage = torch.as_tensor(
                _mean_attenuation(k_angstrom, start, start + view.tilt.dose, optics.voltage, c),
                device=dev,
            ).float()
            amount = math.sqrt(view.tilt.dose) * _transmission(view.tilt.angle, acquisition, c)
            signal[i] = (amount * whitening * band * ctf * damage)[keep]
            projection = torch.as_tensor(view.projection, device=dev).float()
            rotations[i] = torch.stack(
                [projection[0], projection[1], torch.linalg.cross(projection[0], projection[1])]
            )

        euler = (
            OrientationSearchConfig(
                theta_step=settings.angular_step,
                psi_step=settings.angular_step,
                base_grid_method="uniform",
                symmetry=settings.symmetry,
            )
            .euler_angles.to(dev)
            .float()
        )
        orientations = roma.euler_to_rotmat("ZYZ", euler, degrees=True)
        shifts = torch.as_tensor(
            shift_grid(settings.search_range, settings.search_step), device=dev
        ).float()
        projections = torch.stack(
            [torch.as_tensor(v.projection, device=dev).float() for v in views]
        )
        shift_px = torch.einsum("nij,sj->sni", projections, shifts) / pixel_size  # (S, N, 2)

        best = torch.full((n_positions,), -math.inf, device=dev)
        best_orientation = torch.zeros(n_positions, dtype=torch.long, device=dev)
        best_shift = torch.zeros(n_positions, dtype=torch.long, device=dev)
        seen = torch.zeros(n_positions, device=dev)

        for first in range(0, n_positions, POSITION_BLOCK):
            block = slice(first, min(first + POSITION_BLOCK, n_positions))
            points = torch.as_tensor(positions[block], device=dev).float()
            n_block = len(points)
            # The whitened images around the projections of the positions, in Fourier space
            patches = torch.zeros((n_block, n_tilts, n_freq), dtype=torch.complex64, device=dev)
            inside = torch.zeros((n_block, n_tilts), device=dev)
            fraction = torch.zeros((n_block, n_tilts, 2), device=dev)
            offsets = torch.arange(box, device=dev)
            for i, view in enumerate(views):
                translation = torch.as_tensor(view.translation, device=dev).float()
                centre = (points @ projections[i].T + translation) / pixel_size
                nearest = torch.round(centre)
                fraction[:, i] = centre - nearest
                height, width = filtered[i].shape
                x0 = nearest[:, 0].long() - box // 2
                y0 = nearest[:, 1].long() - box // 2
                ok = (x0 >= 0) & (y0 >= 0) & (x0 + box <= width) & (y0 + box <= height)
                inside[:, i] = ok
                rows = y0.clamp(0, height - box)[:, None, None] + offsets[None, :, None]
                cols = x0.clamp(0, width - box)[:, None, None] + offsets[None, None, :]
                patch = filtered[i][rows, cols]
                patch = patch - patch.mean((1, 2), keepdim=True)
                patch_dft = torch.fft.rfft2(torch.fft.ifftshift(patch, dim=(1, 2)))
                patches[:, i] = patch_dft[:, keep] * weight * ok[:, None]
            seen[block] = inside.sum(1)

            block_best = torch.full((n_block,), -math.inf, device=dev)
            block_orientation = torch.zeros(n_block, dtype=torch.long, device=dev)
            block_shift = torch.zeros(n_block, dtype=torch.long, device=dev)
            for a0 in range(0, len(orientations), settings.orientation_chunk):
                chunk = orientations[a0 : a0 + settings.orientation_chunk]
                expected = torch.zeros(
                    (len(chunk), n_tilts, n_freq), dtype=torch.complex64, device=dev
                )
                for i in range(n_tilts):
                    slices = extract_central_slices_rfft_3d(
                        volume_rfft=template_dft, rotation_matrices=chunk @ rotations[i].T
                    )
                    slices = torch.fft.ifftshift(slices, dim=(-2,))
                    # Leopard-EM's contrast: the template is density, the image its negative
                    expected[:, i] = -slices[:, keep] * signal[i] * weight
                energy = (expected.abs() ** 2).sum(-1)  # (A, N)
                norm = torch.sqrt(inside @ energy.T).clamp(min=1e-12) * box  # (P, A)
                expected_real = torch.view_as_real(expected).reshape(len(chunk), -1)
                for s in range(len(shifts)):
                    offset = fraction + shift_px[s][None]
                    phase = torch.exp(
                        2j * math.pi * (offset[..., 0:1] * freq_x + offset[..., 1:2] * freq_y) / box
                    )
                    shifted = torch.view_as_real(patches * phase).reshape(n_block, -1)
                    scores = (shifted @ expected_real.T) / norm
                    value, index = scores.max(1)
                    better = value > block_best
                    block_best = torch.where(better, value, block_best)
                    block_orientation = torch.where(better, index + a0, block_orientation)
                    block_shift = torch.where(better, s, block_shift)
            best[block] = block_best
            best_orientation[block] = block_orientation
            best_shift[block] = block_shift

        return CoherentResult(
            scores=best.double().cpu().numpy(),
            shifts=shifts[best_shift].double().cpu().numpy(),
            euler_angles=euler[best_orientation].double().cpu().numpy(),
            n_tilts=seen.long().cpu().numpy(),
            n_orientations=len(orientations),
            n_shifts=len(shifts),
        )
