"""Strategies to place the initial mixture components."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree

__all__ = [
    "INITIALIZERS",
    "BackProjectedInitializer",
    "Initializer",
    "LiftedPicksInitializer",
    "UniformBoxInitializer",
]


@runtime_checkable
class Initializer(Protocol):
    """Places ``n_components`` initial centres in the specimen frame."""

    def __call__(
        self,
        rng: np.random.Generator,
        n_components: int,
        box: NDArray[np.float64],
        detections: Sequence[NDArray[np.float64]],
        projections: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Return ``(n_components, 3)`` initial centres.

        Parameters
        ----------
        rng
            Random generator (seeded by the caller for reproducibility).
        n_components
            Number of centres to return.
        box
            ``(3,)`` size of the box, centred on the origin, to initialise in.
        detections
            Centred detections ``ŷ_ij`` of each tilt.
        projections
            ``(N, 2, 3)`` projection matrices.
        """
        ...


class UniformBoxInitializer:
    """Uniformly distributed centres in the box."""

    name = "uniform"

    def __call__(
        self,
        rng: np.random.Generator,
        n_components: int,
        box: NDArray[np.float64],
        detections: Sequence[NDArray[np.float64]],
        projections: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Draw centres from ``U(-box/2, box/2)``."""
        half = np.asarray(box, dtype=np.float64) / 2.0
        return rng.uniform(-half, half, size=(n_components, 3))


class LiftedPicksInitializer:
    """Lift the picks of the least tilted image back into 3D at a random depth.

    Each pick defines a ray along the viewing direction of its tilt. The centre is placed on
    that ray at a uniformly random position inside the box. Extra components, beyond the
    number of picks on that tilt, are drawn uniformly. This data-driven start often
    converges in fewer iterations than :class:`UniformBoxInitializer`.
    """

    name = "lifted"

    def __call__(
        self,
        rng: np.random.Generator,
        n_components: int,
        box: NDArray[np.float64],
        detections: Sequence[NDArray[np.float64]],
        projections: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Lift the picks of the tilt whose viewing direction is closest to Z."""
        half = np.asarray(box, dtype=np.float64) / 2.0
        centres = rng.uniform(-half, half, size=(n_components, 3))
        if not len(detections):
            return centres
        directions = np.cross(projections[:, 0], projections[:, 1])
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        counts = np.array([len(d) for d in detections])
        candidates = np.flatnonzero(counts > 0)
        if candidates.size == 0:
            return centres
        reference = candidates[np.argmax(np.abs(directions[candidates, 2]))]
        picks = np.asarray(detections[reference])[:n_components]
        projection = projections[reference]
        # Minimum-norm pre-image of each pick, then a random offset along the viewing ray.
        base = picks @ np.linalg.pinv(projection).T
        direction = directions[reference]
        depth = rng.uniform(-half[2], half[2], size=len(picks)) / max(abs(direction[2]), 1e-3)
        centres[: len(picks)] = base + depth[:, None] * direction
        return np.clip(centres, -half, half)


class BackProjectedInitializer:
    """Start from the peaks of the back-projection of the picks.

    Every pick votes for the points of the box that project within ``tolerance`` of it, so the
    vote of a point is the number of tilts with a pick near its projection. The centres are
    the highest local maxima of the votes: the positions that most tilts agree on. Extra
    components, beyond the number of maxima, are drawn uniformly.

    Unlike :class:`LiftedPicksInitializer`, the start does not depend on a single tilt nor on
    a random depth. It suits picks with a low recall and many false positives on each tilt
    (e.g. template matching of low-dose tilts), where few components of a lifted start land
    near a particle and the fit cannot recover. It also sets the initial pick deviation
    (:attr:`sigma`), since the centres already are within ``tolerance`` of the picks.

    It needs no spare components (:attr:`overcomplete_factor`): the centres already are the
    positions best supported by the picks, a tilt-series cannot show more particles than the
    picks of its most crowded tilt, and components beyond those settle on chance agreements
    of false positives and take picks from the particles next to them.

    Parameters
    ----------
    tolerance
        Distance (Å) within which a pick supports a point. ``None``: a quarter of the median
        distance between neighbouring picks of a tilt, so that votes rarely coincide by chance.
    max_voxels
        Largest number of points of the grid of votes; its spacing is ``tolerance`` or coarser.
    """

    name = "backprojected"
    overcomplete_factor = 1.0
    """Suggested components per pick of the most crowded tilt."""
    SPACING_FRACTION = 0.25
    """Default tolerance, as a fraction of the median distance between neighbouring picks."""

    def __init__(self, tolerance: float | None = None, max_voxels: int = 64_000_000) -> None:
        if tolerance is not None and not tolerance > 0:
            raise ValueError("tolerance must be positive")
        self.tolerance = tolerance
        self.max_voxels = max_voxels
        self.sigma: float | None = None
        """Initial pick deviation (Å) suggested by the last call: the tolerance used."""

    def _resolve_tolerance(self, detections: Sequence[NDArray[np.float64]]) -> float:
        if self.tolerance is not None:
            return self.tolerance
        spacings = [
            float(np.median(cKDTree(d).query(d, k=2)[0][:, 1])) for d in detections if len(d) > 1
        ]
        if not spacings:
            raise ValueError("The tolerance cannot be inferred from single picks: give it")
        return max(self.SPACING_FRACTION * float(np.median(spacings)), np.finfo(float).tiny)

    def votes(
        self,
        box: NDArray[np.float64],
        detections: Sequence[NDArray[np.float64]],
        projections: NDArray[np.float64],
    ) -> tuple[NDArray[np.float32], float, float]:
        """Votes on a grid over the box, its spacing and the tolerance (Å).

        Point ``(i, j, k)`` of the grid is at ``(index + 0.5) * spacing - box / 2``.
        """
        box = np.asarray(box, dtype=np.float64)
        tolerance = self._resolve_tolerance(detections)
        spacing = max(tolerance, float(np.cbrt(np.prod(box) / self.max_voxels)))
        shape = np.maximum(np.ceil(box / spacing).astype(int), 1)
        axes = [(np.arange(n) + 0.5) * spacing - b / 2.0 for n, b in zip(shape, box, strict=True)]
        plane = np.stack(np.meshgrid(axes[0], axes[1], indexing="ij"), axis=-1).reshape(-1, 2)
        width = tolerance / spacing  # of a vote, in pixels of the images of picks
        margin = int(np.ceil(3 * width)) + 1
        votes = np.zeros((plane.shape[0], shape[2]), dtype=np.float32)
        for detected, projection in zip(detections, projections, strict=True):
            picks = np.asarray(detected, dtype=np.float64).reshape(-1, 2)
            if not len(picks):
                continue
            # The picks as an image at the spacing of the grid; a pick is 1 at its position
            origin = picks.min(axis=0) / spacing - margin
            cells = np.floor(picks / spacing - origin).astype(int)
            image = np.zeros(tuple(cells.max(axis=0) + margin + 1), dtype=np.float32)
            image[cells[:, 0], cells[:, 1]] = 1.0
            image = gaussian_filter(image, width) * (2.0 * np.pi * width**2)
            in_plane = plane @ projection[:, :2].T / spacing - origin - 0.5
            along_z = projection[:, 2] / spacing
            for k, z in enumerate(axes[2]):
                coordinates = (in_plane + z * along_z).T
                votes[:, k] += map_coordinates(image, coordinates, order=1, mode="constant")
        return votes.reshape(shape), spacing, tolerance

    def __call__(
        self,
        rng: np.random.Generator,
        n_components: int,
        box: NDArray[np.float64],
        detections: Sequence[NDArray[np.float64]],
        projections: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """The ``n_components`` highest local maxima of the votes."""
        box = np.asarray(box, dtype=np.float64)
        half = box / 2.0
        centres = rng.uniform(-half, half, size=(n_components, 3))
        if not any(len(d) for d in detections):
            return centres
        votes, spacing, tolerance = self.votes(box, detections, projections)
        self.sigma = tolerance
        # Maxima at least three tolerances apart: one per blob of votes of a particle
        reach = max(round(3.0 * tolerance / spacing), 1)
        maxima = (votes == maximum_filter(votes, size=2 * reach + 1, mode="constant")) & (votes > 0)
        indices = np.argwhere(maxima)
        order = np.argsort(-votes[maxima], kind="stable")[:n_components]
        peaks = (indices[order] + 0.5) * spacing - half
        centres[: len(peaks)] = peaks
        return np.clip(centres, -half, half)


INITIALIZERS: dict[str, type[Initializer]] = {
    UniformBoxInitializer.name: UniformBoxInitializer,
    LiftedPicksInitializer.name: LiftedPicksInitializer,
    BackProjectedInitializer.name: BackProjectedInitializer,
}
"""Available initialisers by name."""
