"""eleata-verify — a calibration + conformal-abstention LAYER for claim verifiers.

The product differential is NOT raw accuracy; it is: (1) a CALIBRATED confidence (low ECE) on top of
any base verifier's score, and (2) a Selective-Risk-Control abstention SLA (conformal) bounded to
validated domains with shift detection. Legal beachhead first (Toga). MIT licensed; separated from the
NC research harness.
"""
from .acceptance import acceptance_run, manifest_hash, verify_bundle
from .base import (
                   BaseVerifier,
                   CallableVerifier,
                   RawVerdict,
                   RelevanceScorer,
                   cross_encoder_relevance,
                   toga_nli_verifier,
)
from .calibration import Calibrator, fit, fit_gated
from .certificate import certificate_level
from .epsilon import EpsilonEstimate, estimate_epsilon, inflate_alpha, interference_risk_bound, sample_size_for_target
from .mapping import map_log, map_many
from .ood import calibration_centroid, domain_similarity
from .pipeline_diff import diff_pipeline
from .prepare import prepare_data
from .report import render_report
from .runtime import Guard, GuardResult
from .verify import VerifyResult, verify

__all__ = [
    "verify", "VerifyResult",
    "BaseVerifier", "CallableVerifier", "RawVerdict", "toga_nli_verifier",
    "RelevanceScorer", "cross_encoder_relevance",
    "Calibrator", "fit", "fit_gated",
    "certificate_level",
    "acceptance_run", "verify_bundle", "manifest_hash", "render_report",
    "Guard", "GuardResult", "diff_pipeline", "prepare_data",
    "domain_similarity", "calibration_centroid",
    "map_log", "map_many",
    "EpsilonEstimate", "estimate_epsilon", "inflate_alpha", "interference_risk_bound",
    "sample_size_for_target",
]
__version__ = "0.1.0"
