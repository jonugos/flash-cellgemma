"""FlashCellGemma: Single-pass logit calibration, unified cross-assay decoding, and conformal UQ."""

from .conformal import ConformalPerturbationCalibrator, PerturbationNullCalibrator
from .logit_extractor import FLOPsEstimate, SinglePassExtraction, SinglePassLogitExtractor
from .metrics import (
    bootstrap_ci,
    compute_perturbation_metrics,
    paired_wilcoxon_bh,
)
from .unified_decoder import AssayCovariates, UnifiedAssayDecoder, compute_assay_covariates_from_control

__all__ = [
    "AssayCovariates",
    "ConformalPerturbationCalibrator",
    "FLOPsEstimate",
    "PerturbationNullCalibrator",
    "SinglePassExtraction",
    "SinglePassLogitExtractor",
    "UnifiedAssayDecoder",
    "bootstrap_ci",
    "compute_assay_covariates_from_control",
    "compute_perturbation_metrics",
    "paired_wilcoxon_bh",
]
