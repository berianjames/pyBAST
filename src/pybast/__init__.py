"""Calibrated astrometric ties: where a point in one image lies in another frame, with an error bar you can trust."""

from .hyper import Hyper, HyperFit, fit_hyper, plate_covariance
from .tie import FrameTie, Tie, tie_catalogs

__version__ = "1.0.0.dev0"
__all__ = ["FrameTie", "Hyper", "HyperFit", "Tie", "fit_hyper", "plate_covariance", "tie_catalogs"]
