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
  def __init__(self, *, personalized: bool = False):
    self.personalized = personalized
    self.history: list[tuple[float, float]] = []  # unmodified lateral acceleration, lane center (m)
    self.entry = 0.0  # filtered entry correction, m/s²
    self.extra = 0.0  # m/s²

  def reset(self) -> None:
    self.history.clear()
    self.entry = 0.0
    self.extra = 0.0

  def update(self, output: dict[str, np.ndarray], speed: float, curvature: float, trust: float, going_around: bool) -> float:
    probs = output['lane_lines_prob'][0, [3, 5]]
    if not (40 * CV.MPH_TO_MS <= speed <= 74 * CV.MPH_TO_MS and trust >= 0.8 and np.all(probs >= 0.75)) or going_around:
      self.reset()
      return 0.0

    lines = output['lane_lines'][0, 1:3, :, 0]
    center = lines.mean(axis=0)
    accel = curvature * speed ** 2
    if not math.isfinite(accel) or not np.isfinite(center).all():
      self.reset()
      return 0.0
    width = float(lines[1, 0] - lines[0, 0])
    if self.personalized:
      # Check both boundaries at the same distance Blendful uses for lane confidence.
      stds = output['lane_lines_stds'][0, 1:3, :, 0]
      if not 2.8 <= width <= 4.5 or not all(np.interp(0.75 * speed, ModelConstants.X_IDXS, std) < 0.6 for std in stds):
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
    lead = min(0.095, max(0.0, direction * (0.50 * (demand - previous) + 0.07 * (far - near))))

    if not self.personalized:
      # Preserve the original Curve Preview for existing installations.
      rise = road * _weight((turn - 0.32) / 0.15) * _weight((0.76 - turn) / 0.18)
      hold = road * _weight((turn - 0.55) / 0.21)
      lead *= _weight((0.30 + direction * projected) / 0.15)
      error = 0.65 * (y1 - 0.5 * demand * PREVIEW_TIME ** 2) + 0.35 * projected
      target = direction * rise * lead + hold * np.clip(0.60 * error, -0.14, 0.15)
      self.extra += float(np.clip(0.38 * (np.clip(target, -0.15, 0.15) - self.extra), -0.018, 0.018))
      return self.extra / speed ** 2

    # Estimate the turn at 2.2 s using the change in path slope. Only
    # scale the correction after the near lane confirms the turn direction.
    plan = output['plan'][0]
    x1, p1 = plan[10, :2]  # 0.98 s
    x2, p2 = plan[15, :2]  # 2.20 s
    x3, p3 = plan[19, :2]  # 3.53 s
    if not (0.0 < x1 < x2 < x3 <= ModelConstants.X_IDXS[-1] and math.isfinite(p1 + p2 + p3)):
      self.reset()
      return 0.0
    slope_change = (p3 - p2) / (x3 - x2) - (p2 - p1) / (x2 - x1)
    ahead = direction * 2.0 * speed ** 2 * slope_change / (x3 - x1)
    bend = _weight((ahead - 0.75) / 0.50)

    # Compare the plan with the lane at the same station. Positive means wide.
    forecast = direction * (np.interp(x1, ModelConstants.X_IDXS, center) - p1)
    room = _weight((min(direction * projected, forecast) + 0.28) / 0.12)
    rise = _weight((turn - 0.32 + 0.045 * bend) / 0.11) * _weight((0.65 - turn) / 0.10)
    entry = direction * road * rise * lead * room * (0.80 + 0.20 * bend)

    # Recover more of the entry boost on gentler bends. When the predicted
    # path already heads back out, avoid adding to Blendful's unwind.
    self.entry += 0.08 * (entry - self.entry)
    hold = _weight((turn - 0.40) / 0.30)
    release = (0.25 + hold * (1.10 - 0.40 * bend)) * _weight((0.10 - forecast) / 0.13)
    returning = bend * _weight((forecast - direction * position) / 0.15)
    # Allow some natural inside travel on a tighter bend in a wider lane.
    # The extra room only reduces a correction back toward center.
    inside_room = 0.09 + bend * min(0.11, 0.15 * (width - 2.8))
    wide = max(0.0, forecast - 0.02)
    inside = (1.0 - returning) * min(0.0, forecast + inside_room)
    target = entry + direction * road * (hold * (0.44 * wide + 0.40 * inside) - release * max(0.0, direction * self.entry))
    self.extra += float(np.clip(0.30 * (np.clip(target, -0.12, 0.12) - self.extra), -0.014, 0.014))
    return self.extra / speed ** 2
