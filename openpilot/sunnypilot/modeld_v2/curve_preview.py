"""Experimental 20 Hz lane preview for Blendful."""
import math

import numpy as np

from openpilot.common.constants import CV
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants

SHARP_CHEDDAR_REF = "da491579b8ea8be37c8f14e79beb1d87ead5dbb6"  # November 17, 2026
PREVIEW_TIME = 0.6  # seconds


def supports_curve_preview(fingerprint: str, model_ref: str) -> bool:
  return fingerprint == "KIA_EV6_2025" and model_ref == SHARP_CHEDDAR_REF


def _weight(x: float) -> float:
  return min(1.0, max(0.0, x))


class CurvePreview:
  def __init__(self):
    self.history: list[tuple[float, float]] = []  # unmodified lateral acceleration, lane center (m)
    self.extra = 0.0  # m/s²

  def reset(self) -> None:
    self.history.clear()
    self.extra = 0.0

  def update(self, output: dict[str, np.ndarray], speed: float, curvature: float, trust: float, going_around: bool) -> float:
    probs = output['lane_lines_prob'][0, [3, 5]]
    if not (40 * CV.MPH_TO_MS <= speed <= 74 * CV.MPH_TO_MS and trust >= 0.8 and np.all(probs >= 0.75)) or going_around:
      self.reset()
      return 0.0

    center = output['lane_lines'][0, 1:3, :, 0].mean(axis=0)
    accel = curvature * speed ** 2
    if not math.isfinite(accel) or not np.isfinite(center).all():
      self.reset()
      return 0.0

    hist = self.history
    hist.append((accel, float(center[0])))
    if len(hist) < 13:
      return 0.0
    del hist[:-13]

    # Compare acceleration 0.3 s apart and lane position 0.4 s apart.
    demand = sum(a for a, _ in hist[-3:]) / 3
    previous = sum(a for a, _ in hist[-9:-6]) / 3
    position = sum(y for _, y in hist[-5:]) / 5
    before = sum(y for _, y in hist[:5]) / 5
    projected = position + 0.70 * (position - before) / 0.4

    # Second differences cancel heading. Require the visible bend to agree with the existing turn.
    x = PREVIEW_TIME * speed
    y1, y2, y3 = np.interp([x, 2 * x, 3 * x], ModelConstants.X_IDXS, center)
    near = (y2 - 2 * y1 + center[0]) / PREVIEW_TIME ** 2
    far = (y3 - 2 * y2 + y1) / PREVIEW_TIME ** 2
    direction = math.copysign(1.0, accel)
    road = _weight((direction * near - 0.10) / 0.25)
    turn = direction * demand

    # Hand off the brief entry assist to centering as lateral acceleration builds.
    rise = road * _weight((turn - 0.32) / 0.15) * _weight((0.76 - turn) / 0.18)
    hold = road * _weight((turn - 0.55) / 0.21)
    lead = min(0.095, max(0.0, direction * (0.5 * (demand - previous) + 0.07 * (far - near))))
    # Taper the entry assist if the projected car position is already 15–30 cm inside the bend.
    lead *= _weight((0.30 + direction * projected) / 0.15)
    error = 0.65 * (y1 - 0.5 * demand * PREVIEW_TIME ** 2) + 0.35 * projected
    target = direction * rise * lead + hold * np.clip(0.60 * error, -0.14, 0.15)
    self.extra += float(np.clip(0.38 * (np.clip(target, -0.15, 0.15) - self.extra), -0.018, 0.018))
    return self.extra / speed ** 2
