"""Exploratory sensitivity: the frozen L3 ECC estimator with a label-free mask (all pixels count)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(sys.argv[1]) / "tools"))
import audit_estimators as ae
ae.METHODS = ("ecc",)
_orig = ae.run_estimator
def run_estimator(method, a_pert, a_valid, b, label):
    return _orig(method, a_pert, a_valid, b, np.zeros_like(label))
ae.run_estimator = run_estimator
sys.argv = [sys.argv[0]] + sys.argv[2:]
ae.main()
