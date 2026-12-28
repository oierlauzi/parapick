"""Template matching of localised particles over all the tilts of their tilt-series.

``match-template`` searches every tilt on its own and ``localize`` fuses the picks into 3D
positions. On low-dose or binned tilts these are the dense objects of the size of the
particle: one tilt rarely tells the particle from them. Here every position is matched with
the template in one orientation shared by all the tilts
(:mod:`parapick.matching.coherent`), which does. The score of a particle becomes the
matched-filter score of the tilt-series (standard deviations of the noise), its position is
refined, and duplicates are removed.

Next to the particles, ``<output>.matches.csv`` holds the orientation, the shift and the
number of tilts of each match.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

from parapick.formats import (
    AUTO,
    FormatRegistry,
    TomogramsReadOptions,
    WriteContext,
    default_registry,
)
from parapick.formats.images import read_section
from parapick.matching import leopard
from parapick.matching.acquisition import infer_acquisition
from parapick.matching.binning import fourier_crop
from parapick.matching.coherent import (
    CoherentResult,
    CoherentSettings,
    TiltView,
    match_positions,
)
from parapick.matching.schedule import ScheduleConstants
from parapick.tomography import Particles, TiltSeries

__all__ = [
    "MatchParticlesResult",
    "default_settings",
    "match_tilt_series",
    "noise_threshold",
    "remove_duplicates",
    "run_match_particles",
]

logger = logging.getLogger(__name__)

PIXEL_SIZE_TOLERANCE = 0.01
RESOLUTION_PIXELS = 4.0
"""Default resolution of the match, in searched pixels."""
PEAK_ITERATIONS = 20
"""Most iterations to centre the peak of the scores of noise."""


@dataclass(frozen=True)
class MatchParticlesResult:
    """What :func:`run_match_particles` produced."""

    particles: Particles
    matches: pd.DataFrame
    """One row per input particle: score, shift, orientation, tilts and whether it is kept."""


def default_settings(
    pixel_size: float,
    particle_diameter: float,
    *,
    resolution: float | None = None,
    angular_step: float | None = None,
    search_range: float | None = None,
    symmetry: str = "C1",
) -> CoherentSettings:
    """Settings of the match, from the pixel size and the diameter of the particle.

    The resolution is four pixels; the angular step moves the surface of the particle by one
    resolution element; positions are searched within two resolution elements, by half of one.
    """
    resolution = resolution or RESOLUTION_PIXELS * pixel_size
    if angular_step is None:
        angular_step = math.degrees(resolution / (0.5 * particle_diameter))
    search_range = 2.0 * resolution if search_range is None else search_range
    return CoherentSettings(
        resolution=resolution,
        angular_step=angular_step,
        search_range=search_range,
        search_step=0.5 * resolution,
        symmetry=symmetry,
    )


def remove_duplicates(
    coordinates: NDArray[np.float64], scores: NDArray[np.float64], separation: float
) -> NDArray[np.bool_]:
    """Mask of the positions that have no better one within ``separation`` (greedy)."""
    keep = np.ones(len(coordinates), dtype=bool)
    if separation <= 0 or len(coordinates) < 2:
        return keep
    tree = cKDTree(coordinates)
    for k in np.argsort(-scores, kind="stable"):
        if keep[k]:
            for j in tree.query_ball_point(coordinates[k], separation):
                if j != k:
                    keep[j] = False
    return keep


def noise_threshold(scores: NDArray[np.float64], sigmas: float = 2.5) -> float:
    """Score above which a position is unlikely to hold no particle.

    Positions with no particle score alike: the best of the orientations and shifts of the
    noise. They make the main peak of the distribution of the scores, whose position and
    width below it describe the noise; the threshold is ``sigmas`` widths above the peak.
    Particles score above the peak, so the threshold does not depend on how many there are
    (unlike with the median of the scores, which rises with them and loses the weaker
    particles of crowded samples), as long as the peak is that of the noise. Infinite without
    scores.
    """
    scores = np.asarray(scores, dtype=np.float64)
    if not len(scores):
        return math.inf
    if len(scores) < 3 or np.ptp(scores) == 0:
        return float(np.median(scores))
    grid = np.linspace(float(np.min(scores)), float(np.max(scores)), 512)
    peak = float(grid[np.argmax(gaussian_kde(scores)(grid))])
    width = _width_below(scores, peak)
    for _ in range(PEAK_ITERATIONS):  # The top of a peak is flat: centre it on its scores
        centre = float(np.median(scores[np.abs(scores - peak) <= 2.0 * width]))
        shift, peak = abs(centre - peak), centre
        width = _width_below(scores, peak)
        if shift <= 1e-3 * width:
            break
    return peak + sigmas * width


def _width_below(scores: NDArray[np.float64], peak: float) -> float:
    """Root mean square distance to ``peak`` of the scores below it."""
    return math.sqrt(float(np.mean((scores[scores <= peak] - peak) ** 2)))


def _template(path: Path, pixel_size: float, binning: int) -> NDArray[np.float32]:
    """The template at the searched pixel size: as given, or binned if at the native one."""
    import mrcfile

    with mrcfile.open(path, permissive=True) as mrc:
        data = np.asarray(mrc.data, dtype=np.float32)
    size = leopard.template_pixel_size(path) or pixel_size
    searched = pixel_size * binning
    if abs(size - searched) <= PIXEL_SIZE_TOLERANCE * searched:
        return data
    if binning > 1 and abs(size - pixel_size) <= PIXEL_SIZE_TOLERANCE * pixel_size:
        return fourier_crop(data, binning)
    raise ValueError(
        f"The template has {size:.4f} Å/px but must have {pixel_size:.4f} or {searched:.4f} Å/px"
    )


def match_tilt_series(
    ts: TiltSeries,
    positions: NDArray[np.float64],
    template: NDArray[np.float32],
    *,
    particle_diameter: float,
    thickness: float | None = None,
    dose_per_tilt: float | None = None,
    energy_filter: bool = True,
    binning: int = 1,
    resolution: float | None = None,
    angular_step: float | None = None,
    search_range: float | None = None,
    symmetry: str = "C1",
    anchor: Path | None = None,
    constants: ScheduleConstants | None = None,
    device: str | None = None,
) -> CoherentResult:
    """Match ``template`` (at the binned pixel size) at ``positions`` of one tilt-series."""
    inputs = infer_acquisition(
        ts,
        particle_diameter=particle_diameter,
        thickness=thickness,
        dose_per_tilt=dose_per_tilt,
        energy_filter=energy_filter,
    )
    pixel_size = ts.pixel_size * binning
    views = []
    for i in range(ts.n_tilts):
        image = read_section(ts.images[i], anchor)
        views.append(
            TiltView(
                image=fourier_crop(image, binning) if binning > 1 else image,
                projection=ts.projections[i],
                translation=ts.translations[i],
                ctf=inputs.ctfs[i],
                tilt=inputs.tilts[i],
            )
        )
    settings = default_settings(
        pixel_size,
        particle_diameter,
        resolution=resolution,
        angular_step=angular_step,
        search_range=search_range,
        symmetry=symmetry,
    )
    return match_positions(
        views,
        positions,
        template,
        pixel_size=pixel_size,
        acquisition=inputs.acquisition,
        optics=inputs.optics,
        settings=settings,
        constants=constants,
        device=device,
    )


def run_match_particles(
    tomograms_path: Path,
    particles_path: Path,
    template: Path,
    output: Path,
    *,
    particle_diameter: float,
    thickness: float | None = None,
    dose_per_tilt: float | None = None,
    energy_filter: bool = True,
    binning: int = 1,
    resolution: float | None = None,
    angular_step: float | None = None,
    search_range: float | None = None,
    min_separation: float | None = None,
    min_score: float | str | None = None,
    symmetry: str = "C1",
    device: str = "auto",
    tomograms_format: str = AUTO,
    particles_format: str = AUTO,
    output_format: str = "relion5",
    read_options: TomogramsReadOptions | None = None,
    registry: FormatRegistry | None = None,
) -> MatchParticlesResult:
    """Score and refine ``particles`` by matching ``template`` over all the tilts.

    Parameters
    ----------
    tomograms_path
        Geometry with the tilt images, their CTF and their pre-exposure.
    particles_path
        Positions to match, e.g. all the particles of ``localize`` (unfiltered).
    template
        Template volume (MRC) at the pixel size of the tilt-series or of the binned one.
    output
        Particles file to write; ``<output>.matches.csv`` is written next to it.
    particle_diameter, thickness, dose_per_tilt, energy_filter
        As for ``match-template``.
    binning
        Match on the tilt images binned by this factor.
    resolution
        Low-pass of the match (Å). Default: four binned pixels.
    angular_step
        Step of the orientations (degrees). Default: from the resolution and the diameter.
    search_range
        Largest shift of a position along each axis (Å). Default: twice the resolution.
    min_separation
        Of the matches closer than this (Å), only the best is kept. Default: half the
        diameter. 0 keeps all.
    min_score
        Keep the matches that score at least this. ``"auto"``: the threshold of each
        tilt-series from its own scores (:func:`noise_threshold`). Default: keep all.
    symmetry
        Symmetry of the template.
    device
        ``auto``, ``gpu`` or ``cpu``.
    """
    if isinstance(min_score, str) and min_score != AUTO:
        raise ValueError(f"min_score must be a number or {AUTO!r}")
    logger.info(
        "Projections and CTF by the libraries of Leopard-EM. If you use these results, cite: %s",
        leopard.CITATION,
    )
    registry = registry or default_registry()
    tomograms = registry.tomograms_reader(tomograms_format, tomograms_path).read_tomograms(
        tomograms_path, read_options or TomogramsReadOptions()
    )
    particles = registry.particles_reader(particles_format, particles_path).read_particles(
        particles_path
    )
    separation = 0.5 * particle_diameter if min_separation is None else min_separation
    torch_device = {"auto": None, "gpu": "cuda", "cpu": "cpu"}[device]

    groups, tables = [], []
    templates: dict[float, NDArray[np.float32]] = {}
    for name, group in particles.by_tilt_series():
        if name not in tomograms:
            raise KeyError(f"Particles refer to tilt-series {name}, not in {tomograms_path}")
        ts = tomograms[name]
        if ts.pixel_size not in templates:
            templates[ts.pixel_size] = _template(template, ts.pixel_size, binning)
        result = match_tilt_series(
            ts,
            group.coordinates,
            templates[ts.pixel_size],
            particle_diameter=particle_diameter,
            thickness=thickness,
            dose_per_tilt=dose_per_tilt,
            energy_filter=energy_filter,
            binning=binning,
            resolution=resolution,
            angular_step=angular_step,
            search_range=search_range,
            symmetry=symmetry,
            anchor=tomograms_path,
            device=torch_device,
        )
        coordinates = group.coordinates + result.shifts
        keep = remove_duplicates(coordinates, result.scores, separation)
        suggested = noise_threshold(result.scores[keep])
        if min_score is not None:
            keep &= result.scores >= (suggested if min_score == AUTO else float(min_score))
        order = np.flatnonzero(keep)
        order = order[np.argsort(-result.scores[order], kind="stable")]
        groups.append(
            Particles(
                tilt_series=group.tilt_series[order],
                coordinates=coordinates[order],
                scores=result.scores[order],
                support=None if group.support is None else group.support[order],
                ids=None if group.ids is None else group.ids[order],
            )
        )
        tables.append(
            pd.DataFrame(
                {
                    "tilt_series": name,
                    "particle_id": np.arange(1, len(group) + 1) if group.ids is None else group.ids,
                    "score": result.scores,
                    "shift_x": result.shifts[:, 0],
                    "shift_y": result.shifts[:, 1],
                    "shift_z": result.shifts[:, 2],
                    "phi": result.euler_angles[:, 0],
                    "theta": result.euler_angles[:, 1],
                    "psi": result.euler_angles[:, 2],
                    "n_tilts": result.n_tilts,
                    "kept": keep,
                }
            )
        )
        logger.info(
            "%s: %d positions matched (%d orientations, %d shifts), %d kept; scores: median "
            "%.1f, best %.1f, noise up to about %.1f",
            name,
            len(group),
            result.n_orientations,
            result.n_shifts,
            int(keep.sum()),
            float(np.median(result.scores)) if len(group) else math.nan,
            float(np.max(result.scores)) if len(group) else math.nan,
            suggested,
        )

    matched = Particles.concatenate(groups)
    matches = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    output.parent.mkdir(parents=True, exist_ok=True)
    registry.particles_writer(output_format).write_particles(
        matched, output, WriteContext(tomograms_path=tomograms_path)
    )
    matches.to_csv(output.with_suffix(".matches.csv"), index=False)
    logger.info(
        "Wrote %d particles to %s, scored in standard deviations of the noise%s",
        len(matched),
        output,
        ""
        if min_score is not None
        else ". Select them with --min-score, or with: parapick "
        f"filter {output} --min-score <score> -o <path>",
    )
    return MatchParticlesResult(matched, matches)
