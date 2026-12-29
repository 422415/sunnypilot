"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.modeld_v2.blendful import Blendful
from openpilot.sunnypilot.modeld_v2.constants import ModelConstants
from openpilot.sunnypilot.modeld_v2.curve_preview import CurvePreview, SHARP_CHEDDAR_REF, supports_curve_preview

X = np.array(ModelConstants.X_IDXS)
BUILD, RELEASE = 0.5, 2.0


def frame(center=0.0, plan=0.0, k=0.0, probs=(0.9, 0.9), stds=(0.1, 0.1), width=3.5):
  road = k * X ** 2 / 2
  lines = np.zeros((1, 4, 33, 2))
  lane_stds = np.ones((1, 4, 33, 2))
  for i, off in enumerate((-1.5 * width, -width / 2, width / 2, 1.5 * width)):
    lines[0, i, :, 0] = road + center + off
  lane_stds[0, 1, :, 0], lane_stds[0, 2, :, 0] = stds
  lane_probs = np.zeros((1, 8))
  lane_probs[0, 3], lane_probs[0, 5] = probs
  path = np.zeros((1, 33, 3))
  path[0, :, 0] = X
  path[0, :, 1] = road + plan * np.clip(X / 10, 0, 1)
  return {'lane_lines': lines, 'lane_lines_stds': lane_stds, 'lane_lines_prob': lane_probs, 'plan': path}


def drive(bf, seconds, v=20.0, k=0.0, **kw):
  out = [bf.update(frame(k=k, **kw), v, True, k) for _ in range(int(seconds / DT_MDL))]
  return np.array(out) * v ** 2  # m/s^2


class TestBlendful(OpenpilotTestCase):
  def setup_method(self):
    self.bf = Blendful()

  def test_centered_adds_nothing(self):
    push = drive(self.bf, 5.0)
    assert self.bf.trust > 0.9
    assert np.abs(push).max() < 1e-3

  def test_preview_is_specific_to_the_replayed_car_and_model(self):
    assert supports_curve_preview("KIA_EV6_2025", SHARP_CHEDDAR_REF)
    assert not supports_curve_preview("KIA_EV6", SHARP_CHEDDAR_REF)
    assert not supports_curve_preview("KIA_EV6_2025", "")

  def test_preview_entry_and_return_to_blendful(self):
    v = 20.0  # about 45 mph
    for direction in (-1, 1):
      standard, preview = Blendful(), Blendful()
      for bf in (standard, preview):
        drive(bf, 6.0)
      pushes = []
      for accel in [0.0] * 13 + list(np.linspace(0.1, 0.6, 10)) + [0.6] * 6:
        k = direction * accel / v ** 2
        data = frame(k=k)
        stock = standard.update(data, v, True, k)
        actual = preview.update(data, v, True, k, curve_preview=True)
        assert stock == preview.base_curvature
        pushes.append(direction * actual * v ** 2)
      assert max(pushes) > 0.03
      assert np.max(np.diff(pushes)) <= BUILD * DT_MDL + 1e-9
      assert np.min(np.diff(pushes)) >= -RELEASE * DT_MDL - 1e-9
      for _ in range(6):
        assert standard.update(data, v, True, k) == preview.update(data, v, True, k, curve_preview=False)
      assert not preview.preview.history

  def test_preview_yields_when_already_inside_or_lines_fade(self):
    preview = CurvePreview()
    k = 0.5 / 20.0 ** 2
    for offset in (-0.35, 0.0):
      for _ in range(13):
        preview.update(frame(center=offset), 20.0, 0.0, 1.0, False)
      out = [preview.update(frame(k=k, center=offset), 20.0, k, 1.0, False) for _ in range(4)]
      assert (max(out) > 0.0) == (offset == 0.0)
      assert preview.update(frame(k=k, probs=(0.9, 0.5)), 20.0, k, 1.0, False) == 0.0
      assert not preview.history

  def test_personalized_preview_requires_preview_and_survives_blendful_reset(self):
    original = Blendful()
    custom = Blendful(personalized_preview=True)
    assert not original.preview.personalized
    for bf in (original, custom):
      drive(bf, 6.0)
    k = 0.6 / 20.0 ** 2
    data = frame(k=k)
    for _ in range(20):
      assert original.update(data, 20.0, True, k) == custom.update(data, 20.0, True, k)
    assert not custom.preview.history
    for _ in range(15):
      custom.update(data, 20.0, True, k, curve_preview=True)
    assert custom.preview.history
    assert custom.update(data, 20.0, True, k, enabled=False, curve_preview=True) == 0.0
    assert custom.preview.personalized and not custom.preview.history

  def test_preview_uses_the_shape_ahead_and_eases_off(self):
    v = 20.0

    def entry(direction, later_accel, offset=0.0):
      preview = CurvePreview(personalized=True)
      for _ in range(13):
        preview.update(frame(), v, 0.0, 1.0, False)
      # Identical near lanes and initial request. Only the later path changes.
      data = frame(k=direction * 0.6 / v ** 2, plan=direction * offset)
      data['plan'][0, :, 1] += direction * (later_accel - 0.6) * np.maximum(X - X[10], 0.0) ** 2 / (2 * v ** 2)
      ramp = np.r_[np.linspace(0.1, 0.8, 15), np.full(60, 0.8)]
      return np.array([direction * v ** 2 * preview.update(data, v, direction * a / v ** 2, 1.0, False) for a in ramp])

    tight = entry(1, 1.4)
    np.testing.assert_allclose(tight, entry(-1, 1.4), atol=1e-9)
    assert max(tight) > max(entry(1, 0.6)) > 0.0
    assert abs(tight[-1]) < 0.001
    assert max(entry(1, 1.4, offset=0.42)) <= 0.0

  def test_preview_width_only_softens_the_return_from_inside(self):
    v = 20.0
    k = 1.4 / v ** 2

    def settled(width, offset):
      preview = CurvePreview(personalized=True)
      data = frame(k=k, plan=offset, width=width)
      for _ in range(40):
        correction = preview.update(data, v, k, 1.0, False)
      return correction * v ** 2

    assert settled(2.9, 0.16) < settled(3.6, 0.16) <= 0.0
    assert settled(3.6, 0.30) < 0.0
    assert settled(2.9, -0.15) == settled(3.6, -0.15) > 0.0

  def test_preview_drops_history_on_bad_plan_or_unreliable_lane(self):
    v = 20.0
    k = 0.55 / v ** 2
    bad_plan = frame(k=k)
    bad_plan['plan'][0, 10, 1] = np.nan
    for invalid in (bad_plan, frame(k=k, stds=(0.6, 0.1)), frame(k=k, width=2.6)):
      preview = CurvePreview(personalized=True)
      for _ in range(13):
        preview.update(frame(), v, 0.0, 1.0, False)
      for _ in range(4):
        preview.update(frame(k=k), v, k, 1.0, False)
      assert preview.extra > 0.0
      assert preview.update(invalid, v, k, 1.0, False) == 0.0
      assert not preview.history
      assert preview.update(frame(k=k), v, k, 1.0, False) == 0.0

  def test_pulls_toward_lane_center(self):
    push = drive(self.bf, 5.0, center=0.5)
    assert push[-1] > 0.02  # + y side, where the lane center is
    assert self.bf.trust > 0.9
    assert np.all(np.diff(push) <= BUILD * DT_MDL + 1e-9)

  def test_flipping_sides_builds_slowly(self):
    k = 0.002  # 0.8 m/s^2 at 20 m/s
    drive(self.bf, 5.0, k=k, center=0.5)
    push = drive(self.bf, 5.0, k=k, center=-0.5)
    rate = np.diff(push) / DT_MDL
    assert push[-1] < 0
    assert np.all(rate >= -RELEASE - 1e-6)
    assert np.all(rate[push[:-1] <= 0] >= -BUILD - 1e-6)  # once past zero it builds
    crossing = push[1:][(push[:-1] > 0) & (push[1:] <= 0)]
    assert len(crossing) and np.all(crossing >= -BUILD * DT_MDL - 1e-9)

  def test_weak_lines_drive_laneless(self):
    clear = drive(Blendful(), 5.0, center=0.5)[-1]
    faint = Blendful()
    push = drive(faint, 5.0, center=0.5, probs=(0.1, 0.1))
    assert faint.trust < 0.25 and abs(push[-1]) < 0.25 * clear  # faint lines = trust and push scale down
    blurry = Blendful()
    push = drive(blurry, 5.0, center=0.5, stds=(0.8, 0.8))
    assert blurry.trust == 0.0 and np.abs(push).max() < 1e-6  # lines too uncertain = laneless

  def test_lone_line_holds_through_a_blink_in_a_curve(self):
    k, v = 1 / 20, 6.0
    drive(self.bf, 6.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    before = self.bf.trust
    drive(self.bf, 0.25, v=v, k=k, plan=0.4, probs=(0.1, 0.05), stds=(1.0, 0.1))
    bottom = self.bf.trust
    drive(self.bf, 2.0, v=v, k=k, plan=0.4, probs=(0.9, 0.05))
    assert before > 0.5
    assert bottom > 0.5 * before  # keeps latched through flicker
    assert self.bf.trust > 0.85 * before

  def test_yields_when_the_model_goes_around(self):
    drive(self.bf, 6.0)
    push = drive(self.bf, 3.0, plan=0.8)
    assert self.bf.going_around
    assert self.bf.trust < 0.05
    assert abs(push[-1]) < 0.01

  def test_fit_does_not_grow_while_trust_falls(self):
    drive(self.bf, 5.0, center=0.3)
    for i in range(40):
      dk, trust = self.bf.dk, self.bf.trust
      p = 0.9 - 0.02 * i
      self.bf.update(frame(center=0.3, plan=-0.02 * i, probs=(p, p)), 20.0, True, 0.0)
      if self.bf.trust < trust:
        assert abs(self.bf.dk) <= abs(dk) + 1e-12

  def test_toggle_off_returns_zero_and_resets(self):
    drive(self.bf, 5.0, center=0.5)
    assert self.bf.curvature != 0.0
    assert self.bf.update(frame(center=0.5), 20.0, True, 0.0, enabled=False) == 0.0
    assert self.bf.curvature == 0.0 and self.bf.trust == 0.0

  def test_fades_below_min_speed(self):
    drive(self.bf, 5.0, v=10.0, center=0.5)
    start = self.bf.curvature
    out = np.array([self.bf.update(frame(center=0.5), 4.0, True, 0.0) for _ in range(100)])
    assert self.bf.trust == 0.0
    assert abs(out[0]) < abs(start)
    assert abs(out[-1]) < 1e-6
