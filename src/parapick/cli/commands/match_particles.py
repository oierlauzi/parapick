"""``parapick match-particles``: template matching of 3D positions over all the tilts.

Registered only when Leopard-EM is installed (``pip install parapick[leopard]``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from parapick.cli.base import add_tomograms_arguments, format_argument, read_options_from
from parapick.cli.commands._shared import add_particles_input
from parapick.formats import FormatRegistry, Role

__all__ = ["MatchParticlesCommand"]


def _score(text: str) -> float | str:
    return text if text == "auto" else float(text)


class MatchParticlesCommand:
    """Score and refine localised particles with one orientation shared by all the tilts."""

    name = "match-particles"
    help = (
        "Score localised particles by matching a template over all the tilts at once, with "
        "one orientation per particle. Tells the particle from other dense objects."
    )
    uses_jax = False  # runs on PyTorch: leave the GPU memory to it

    def add_arguments(self, parser: argparse.ArgumentParser, registry: FormatRegistry) -> None:
        """Declare arguments."""
        from parapick.matching.leopard import CITATION

        parser.epilog = (
            f"Projections and CTF come from the libraries of Leopard-EM. Please cite: {CITATION}"
        )
        add_particles_input(
            parser,
            registry,
            "particles",
            "Positions to match: all the particles of localize, not filtered.",
        )
        io = parser.add_argument_group("input/output")
        add_tomograms_arguments(io, registry)
        io.add_argument(
            "--template",
            type=Path,
            required=True,
            metavar="MRC",
            help="Template volume, at the pixel size of the tilt-series or of the binned one.",
        )
        io.add_argument(
            "-o",
            "--output",
            type=Path,
            required=True,
            metavar="PATH",
            help="Particles with the score of the match (standard deviations of the noise) "
            "and refined positions. The orientations go to <PATH>.matches.csv.",
        )
        format_argument(
            io, "--output-format", Role.PARTICLES_WRITER, registry, default="relion5",
            allow_auto=False,
        )  # fmt: skip

        sample = parser.add_argument_group("sample")
        sample.add_argument(
            "--particle-diameter", type=float, required=True, metavar="Å",
            help="Diameter of the target.",
        )  # fmt: skip
        sample.add_argument(
            "--thickness", type=float, metavar="Å",
            help="Thickness of the sample (default: the Z size of the tomogram).",
        )  # fmt: skip
        sample.add_argument(
            "--dose-per-tilt", type=float, metavar="E/Å²",
            help="Dose of each tilt image (default: from rlnMicrographPreExposure).",
        )  # fmt: skip
        sample.add_argument(
            "--no-energy-filter", dest="energy_filter", action="store_false",
            help="The images were not zero-loss filtered.",
        )  # fmt: skip
        sample.add_argument(
            "--symmetry", default="C1", metavar="SYM",
            help="Symmetry of the template, to restrict the orientations (default: C1).",
        )  # fmt: skip

        search = parser.add_argument_group("search")
        search.add_argument(
            "--binning", type=int, default=1, metavar="N",
            help="Match on the tilt images binned by N (default: 1).",
        )  # fmt: skip
        search.add_argument(
            "--resolution", type=float, metavar="Å",
            help="Low-pass of the match (default: four binned pixels).",
        )  # fmt: skip
        search.add_argument(
            "--angular-step", type=float, metavar="DEG",
            help="Step of the orientations (default: one resolution element at the surface "
            "of the particle).",
        )  # fmt: skip
        search.add_argument(
            "--search-range", type=float, metavar="Å",
            help="Largest shift of a position along each axis (default: twice the resolution).",
        )  # fmt: skip
        search.add_argument(
            "--min-separation", type=float, metavar="Å",
            help="Of the matches closer than this, keep the best (default: half the "
            "diameter; 0 keeps all).",
        )  # fmt: skip

        search.add_argument(
            "--min-score", metavar="SCORE|auto", type=_score,
            help="Keep the matches that score at least this. 'auto': 2.5 deviations above "
            "the noise of each tilt-series, taken from its own scores (default: keep all).",
        )  # fmt: skip

    def run(self, args: argparse.Namespace, registry: FormatRegistry) -> int:
        """Run."""
        from parapick.workflows.match_particles import run_match_particles

        run_match_particles(
            args.tomograms,
            args.particles,
            args.template,
            args.output,
            particle_diameter=args.particle_diameter,
            thickness=args.thickness,
            dose_per_tilt=args.dose_per_tilt,
            energy_filter=args.energy_filter,
            binning=args.binning,
            resolution=args.resolution,
            angular_step=args.angular_step,
            search_range=args.search_range,
            min_separation=args.min_separation,
            min_score=args.min_score,
            symmetry=args.symmetry,
            device=args.device,
            tomograms_format=args.tomograms_format,
            particles_format=args.particles_format,
            output_format=args.output_format,
            read_options=read_options_from(args),
            registry=registry,
        )
        return 0
