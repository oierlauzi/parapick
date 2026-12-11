"""Projected 3D Gaussian-mixture fitting with EM, implemented in JAX."""

from parapick.gmm.assignment import TiltAssignment, assign_detections
from parapick.gmm.config import LocalizeConfig
from parapick.gmm.fitter import EMFitter, Fitter, GMMFit
from parapick.gmm.initialization import (
    INITIALIZERS,
    BackProjectedInitializer,
    Initializer,
    LiftedPicksInitializer,
    UniformBoxInitializer,
)
from parapick.gmm.postprocess import merge_duplicates

__all__ = [
    "INITIALIZERS",
    "BackProjectedInitializer",
    "EMFitter",
    "Fitter",
    "GMMFit",
    "Initializer",
    "LiftedPicksInitializer",
    "LocalizeConfig",
    "TiltAssignment",
    "UniformBoxInitializer",
    "assign_detections",
    "merge_duplicates",
]
