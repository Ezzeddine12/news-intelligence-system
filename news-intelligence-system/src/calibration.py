"""Calibrate model confidence scores for better real-world predictions."""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV


def calibrate_model(model, x_train, y_train):
    """Wrap model with calibration to improve confidence scores.

    This helps prevent over-confident predictions on out-of-domain text.
    """
    calibrated = CalibratedClassifierCV(model, method="sigmoid", cv=5)
    calibrated.fit(x_train, y_train)
    return calibrated
