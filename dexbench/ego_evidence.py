"""On-board SALTO/Wuji visual consistency cue, independent of the language agent."""

import cv2
import numpy as np

# Fixed tote geometry in the Arena gondola frame.
TOTE_INNER_HALF = (0.275, 0.175)
TOTE_RIM_Z = 1.08


def proximity(rgb, K, camera_pose, predicted_center):
  """Check for violet packaging and a pale blue glove near the predicted carton.

  The patch is sized in metres using camera-to-object depth. This is a veto
  for obvious observation conflicts, not proof of contact or an object ID.
  """
  xyz = np.linalg.solve(camera_pose, np.r_[predicted_center, 1.0])[:3]
  if not np.isfinite(xyz).all() or xyz[2] <= 0.04:
    return dict(carton_near_hand=False)
  uv = K @ xyz / xyz[2]
  u, v = np.rint(uv[:2] - 0.5).astype(int)
  r = max(5, round(0.055 * float(K[0, 0]) / xyz[2]))
  if not (0 <= u < rgb.shape[1] and 0 <= v < rgb.shape[0]):
    return dict(carton_near_hand=False)
  patch = rgb[max(0, v - r) : v + r, max(0, u - r) : u + r]
  hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
  wrapper = cv2.inRange(hsv, (119, 86, 35), (158, 255, 255))
  glove = cv2.inRange(hsv, (82, 21, 113), (113, 255, 255))
  n = patch.shape[0] * patch.shape[1]
  a, b = cv2.countNonZero(wrapper) / n, cv2.countNonZero(glove) / n
  return dict(
    carton_near_hand=bool(a > 0.025 and b > 0.02),
    film_fraction=round(a, 3),
    hand_fraction=round(b, 3),
  )


def stereo_precheck(eyes, target):
  """Use the other eye when the forearm covers the centre of the package.

  Check both broad patches first. A partially visible end must contain
  adjacent large regions of wrapper and glove at the predicted top face.
  """
  centre = target[:3, 3] + target[:3, 2] * 0.025
  whole = [proximity(*eye, centre) for eye in eyes]
  for i, view in enumerate(whole):
    if view["carton_near_hand"]:
      return dict(view, eye=i)
  for i, (rgb, K, camera) in enumerate(eyes):
    for dx in (0.0, -0.024, 0.024, -0.047, 0.047):
      xyz = np.linalg.solve(camera, target @ np.r_[dx, 0.0, 0.046, 1])[:3]
      if xyz[2] <= 0.04:
        continue
      u, v = np.rint((K @ xyz)[:2] / xyz[2] - 0.5).astype(int)
      r = round(0.024 * K[0, 0] / xyz[2])
      if r < 6 or u < r or v < r or u + r > rgb.shape[1] or v + r > rgb.shape[0]:
        continue
      hsv = cv2.cvtColor(rgb[v - r : v + r, u - r : u + r], cv2.COLOR_RGB2HSV)
      film = cv2.inRange(hsv, (119, 86, 35), (158, 255, 255))
      glove = cv2.inRange(hsv, (82, 21, 113), (113, 255, 255))
      a, b = cv2.countNonZero(film) / film.size, cv2.countNonZero(glove) / glove.size
      if a > 0.04 and b > 0.035:
        return dict(
          carton_near_hand=True,
          eye=i,
          offset_mm=round(1000 * dx),
          film_fraction=round(a, 3),
          hand_fraction=round(b, 3),
          whole=whole,
        )
  return dict(whole[0], whole=whole)


def at_front_lip(target):
  """Does the carton extend into the front 50 mm of the tote?"""
  from ego_vision import TOTE

  low = target[1, 3] - abs(target[1, :2]) @ np.array([0.070, 0.025])
  return bool(low - (TOTE[1] - TOTE_INNER_HALF[1]) < 0.05)


def face_visibility(eyes, target):
  """Fraction of the top face visible past the rim, with reprojected hand and film evidence."""
  from ego_vision import TOTE, artwork, project

  texture = cv2.GaussianBlur(artwork(), (0, 0), 3)[10:-10:3, 10:-10:3]
  v, u = np.indices(texture.shape)
  xyz = np.stack((3 * u - 130, 40 - 3 * v, u * 0 + 100), -1) / 2000
  face = xyz @ target[:3, :3].T + target[:3, 3]
  views = []
  for rgb, K, eye in eyes:
    ray = eye[:3, 3] - face
    if np.any(ray[:, :, 2] <= 0) or eye[2, 3] < TOTE_RIM_Z:
      return []
    rim = face + ray * (TOTE_RIM_Z - face[:, :, 2:3]) / ray[:, :, 2:3]
    clear = np.all(abs(rim[:, :, :2] - TOTE) < TOTE_INNER_HALF, axis=2)
    P = project(K, eye)
    pix = face @ P[:, :3].T + P[:, 3]
    uv = (pix[:, :, :2] / pix[:, :, 2:3]).astype("f")
    if (
      np.any(pix[:, :, 2] <= 0)
      or np.any(uv < 0)
      or np.any(uv >= [rgb.shape[1] - 1, rgb.shape[0] - 1])
    ):
      return []
    patch = cv2.remap(rgb, uv, None, cv2.INTER_LINEAR)
    hsv = cv2.cvtColor(patch, cv2.COLOR_RGB2HSV)
    glove = cv2.inRange(hsv, (82, 21, 113), (113, 255, 255))
    purple = cv2.inRange(hsv, (119, 86, 35), (158, 255, 255))
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)[clear]
    corr = 0.0
    if len(gray) > 50 and gray.std() > 3 and texture[clear].std() > 0.02:
      corr = float(np.corrcoef(gray, texture[clear])[0, 1])
    views.append(
      dict(
        visible=float(clear.mean()),
        correlation=corr,
        glove=float((glove[clear] > 0).mean()) if clear.any() else 0.0,
        film=float((purple[clear] > 0).mean()) if clear.any() else 0.0,
      )
    )
  return views


def covered_at_contact(above, final, target):
  """Validate a fully occluded final approach as a sequence, never from FK alone."""
  before = face_visibility(above, target)
  now = face_visibility(final, target)
  confirmed = len(before) == 2 and all(
    e["visible"] > 0.36 and e["film"] > 0.24 and e["correlation"] > 0.55 for e in before
  )
  blocked = (
    len(now) == 2
    and max(e["visible"] for e in now) < 0.5
    and any(0.10 < e["visible"] and e["glove"] > 0.55 for e in now)
  )
  return dict(carton_near_hand=bool(confirmed and blocked), above=before, at_contact=now)
