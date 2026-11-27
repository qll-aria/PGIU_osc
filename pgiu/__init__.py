"""PGIU: Physics-Guided Iterative Unmixing for painting hyperspectral pigment mapping."""

from pgiu.config import (
    HSI_BANDS,
    NUM_PIGMENTS,
    PIGMENT_NAMES,
    SAUNDERSON_K1,
    SAUNDERSON_K2,
    WHITE_FAMILY,
    PGIUConfig,
)
from pgiu.loss import UnmixingLoss
from pgiu.model import SWTBranch, SpectralUnmixingNet
from pgiu.physics import KMForwardModel, KMSpectralReconstructor, km_reflectance
from pgiu.pipeline import PGIUPipeline

__all__ = [
    "HSI_BANDS",
    "NUM_PIGMENTS",
    "PIGMENT_NAMES",
    "SAUNDERSON_K1",
    "SAUNDERSON_K2",
    "WHITE_FAMILY",
    "PGIUConfig",
    "SWTBranch",
    "SpectralUnmixingNet",
    "KMForwardModel",
    "KMSpectralReconstructor",
    "km_reflectance",
    "UnmixingLoss",
    "PGIUPipeline",
]
