"""ECC-based source-displacement estimators for the reference-conditioned evaluation (R2, addendum 2).

chrono_ecc      chronology-preserving correction from a translation-only multi-scale ECC estimate. ECC settings are
                exactly those of the frozen tools/audit_estimators.py (scales .25/.5/1, translation model, 100 it,
                eps 1e-6, gauss 5, label-dilated 31x31 exclusion mask). Rejection rule: ECC failure or estimated
                displacement > 32 px (mean over corners and centre) -> no correction. Estimates are rounded to
                integers like the teammate's chrono_phase.
chrono_ecc_rel  DIAGNOSTIC, not deployable: the estimate on the same image pair at zero relative shift (same common
                shift u, v = 0) is subtracted, so only the synthetic displacement is corrected.

NOTE: the exclusion mask uses the label (as specified for F4). USE_LABEL_MASK=False switches to a label-free ECC.
"""
import os
import pathlib
import sys

import cv2
import numpy as np

from reference_geometry import pull

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'tools'))
import audit_estimators as ae  # noqa: E402  (frozen estimator settings)
import register_a_to_b as reg  # noqa: E402  (rejection rule)

ECC_METHODS = ('chrono_ecc', 'chrono_ecc_rel')
# Exploratory switch: NNDL_ECC_LABEL_FREE=1 runs ECC without the label-based exclusion mask. Default (unset) = registered setting.
USE_LABEL_MASK = os.environ.get('NNDL_ECC_LABEL_FREE', '0') != '1'


def _estimate(a, b, label, reference, u, v):
    """Float displacement (dx, dy) of the source image relative to the reference, or None if ECC failed."""
    ref, source = (a, b) if reference == 'A' else (b, a)
    h, w = a.shape[:2]
    ux, uy = u
    vx, vy = v
    r = pull(ref, 0, 0, h, w, ux, uy, 128)
    s = pull(source, 0, 0, h, w, ux + vx, uy + vy, 128)
    s_valid = pull(np.full((h, w), 255, np.uint8), 0, 0, h, w, ux + vx, uy + vy, 0)
    target = pull(label, 0, 0, h, w, ux, uy, 0) * 255 if USE_LABEL_MASK else np.zeros((h, w), np.uint8)
    try:
        (dx, dy), score = ae.estimate_ecc(s, s_valid, r, target.astype(np.uint8))
    except (cv2.error, ValueError):
        return None, 0.0
    return (float(dx), float(dy)), float(score)


def ecc_estimate_frame(frame, condition, relative=False, zero_cache=None, key=None):
    """frame: (1024, 1024, 7) uint8 [A, B, label]; returns the same dict layout as reference_geometry.phase_estimate."""
    a, b, label = frame[:, :, :3], frame[:, :, 3:6], frame[:, :, 6]
    reference, u, v = condition['reference'], condition['u'], condition['v']
    estimate, score = _estimate(a, b, label, reference, u, v)
    rejected = {'correction': [0, 0], 'estimate_float': [0.0, 0.0], 'response': score, 'accepted': False}
    if estimate is None:
        return rejected
    warp = np.float64([[1, 0, -estimate[0]], [0, 1, -estimate[1]]])
    if reg.rejects(warp, a.shape[:2]):
        return {**rejected, 'estimate_float': [estimate[0], estimate[1]]}
    shown = estimate
    if relative:
        if zero_cache is not None and key in zero_cache:
            zero = zero_cache[key]
        else:
            zero, _ = _estimate(a, b, label, reference, u, (0, 0))
            if zero_cache is not None:
                zero_cache[key] = zero
        if zero is None:
            return rejected
        shown = (estimate[0] - zero[0], estimate[1] - zero[1])
    return {'correction': [int(round(shown[0])), int(round(shown[1]))],
            'estimate_float': [float(shown[0]), float(shown[1])], 'response': score, 'accepted': True}
