"""Calibrated stereo perception in known fruit-display and fridge frames.

The sensors provide left/right RGB, intrinsic matrices and camera transforms.
No reset records, stock assignments, segmentation masks or depth buffers.
"""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

cv2.setNumThreads(2)


def project(eye, points):
  _, k, pose = eye
  p = (points - pose[:3, 3]) @ pose[:3, :3] @ k.T
  return p[..., :2] / p[..., 2:3] - 0.5


def sample(eye, points, image=None):
  uv = project(eye, points).astype("f")
  return cv2.remap(eye[0] if image is None else image, uv, None, cv2.INTER_LINEAR)


def pixel(eye, centre):
  return np.rint(project(eye, centre) * (480 / eye[0].shape[1])).astype(int).tolist()


# Deck geometry from the two fixed MiniFit rails. The tilt and stopper
# constrain resting upright cans. The red TC2 sleeve identifies the target.
DECK_ROT = Rotation.from_euler("x", 5, degrees=True).as_matrix()
NORMAL = DECK_ROT[:, 2]
FRONT_STOP_Y = 2.49330  # Front lip of the fixed sloped shelf in the calibration frame.


def bottom(x, y):
  return np.stack(
    np.broadcast_arrays(x, y, 0.947167 + 0.003 / NORMAL[2] + np.tan(np.deg2rad(5)) * (y - 2.6725)),
    axis=-1,
  )


def sleeve(eyes, x, y):
  a, z = np.meshgrid(np.linspace(-1.0, 1.0, 41), np.linspace(0.031, 0.101, 49))
  pts = bottom(x, y) + np.stack([0.033 * np.sin(a), -0.033 * np.cos(a), z], -1) @ DECK_ROT.T
  results = []
  for eye in eyes:
    r, g, b = np.moveaxis(sample(eye, pts).astype(float), 2, 0)
    results.append(
      [
        np.mean((r > 1.38 * g) & (r > 1.27 * b) & (r > 46)),
        np.mean((b > 1.4 * r) & (b > 1.15 * g) & (b > 45)),
        np.mean((g > 1.1 * r) & (g > 1.3 * b) & (g > 45)),
        np.mean((np.maximum(r, b) - np.minimum(r, b) > 20) | ((r < 62) & (r > 10))),
      ]
    )
  return np.asarray(results)


def lid(eyes, x, y, height, edges):
  # Compare a circular rim projected into both images over a grid of
  # millimetre shifts. The stopper and dividers provide a weak prior.
  dx, dy = np.meshgrid(np.arange(-8, 8.1, 0.5) * 0.001, np.arange(-8, 9.1, 0.5) * 0.001)
  centers = bottom(x + dx.ravel(), y + dy.ravel())
  theta = np.arange(96) * np.pi / 48
  disk = np.stack((np.cos(theta), np.sin(theta), np.zeros_like(theta)), axis=-1) @ DECK_ROT.T
  score = []
  for radius in (0.026, 0.0275, 0.029):
    ring = centers[:, None, :] + height * NORMAL + radius * disk[None, :, :]
    gradients = np.mean(
      [sample(eye, ring, e) for eye, e in zip(eyes, edges, strict=True)], axis=(0, 2)
    )
    score.append(gradients)
  quality = np.max(score, axis=0)
  merit = quality - 0.11 * ((dx.ravel() / 0.006) ** 2 + (dy.ravel() / 0.006) ** 2)
  best = np.argmax(merit)
  return centers[best], float(quality[best])


def rim_sizes(sleeve_scores):
  """Test the narrow EC1 rim only on its blue and green label.

  A bare height sweep can fit a second row or a blue TC1 rim several
  millimetres behind the stopper. Require the label in both views before
  considering a narrower collision envelope.
  """
  sizes = [(0.0286, 0.1461), (0.033, 0.1242), (0.033, 0.1686)]
  if np.all(sleeve_scores[:, 1] > 0.08) and np.all(sleeve_scores[:, 2] > 0.04):
    sizes.append((0.0267, 0.1348))
  return sizes


def drinks(eyes, *, legacy=False):
  edges = []
  for rgb, _, _ in eyes:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mag = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    edges.append(cv2.GaussianBlur(np.minimum(1.0, mag / 150.0), (5, 5), 1))
  detections = []
  for deck in (2.505, 2.755):
    for shift in (-0.0832, 0.0, 0.0832):
      x = deck + shift
      y = 2.49034 + 0.002 + 0.033 + 0.0025
      s = sleeve(eyes, x, y)
      red, blue, green, present = s.mean(0)
      if present < 0.2:
        continue
      target = bool(s[:, 0].min() > 0.09 and red > 2 * blue and red > 2 * green)
      if legacy:  # Replay first-generation logs with their original size classifier.
        if target or (blue > 0.28 and green < 0.025):
          radius, height = 0.033, 0.1242
        elif blue > 0.05:
          radius, height = 0.0286, 0.1461
        else:
          radius, height = 0.033, 0.1686
        xyz, q = lid(eyes, x, y + (radius - 0.033), height, edges)
      else:
        # The printed sleeve alone can confuse a slim tall can with a short
        # one. Fit all catalogued rim heights to the two calibrated views.
        options = []
        for radius, height in rim_sizes(s):
          xyz, q = lid(eyes, x, y + (radius - 0.033), height, edges)
          options.append((q, radius, height, xyz))
        q, radius, height, xyz = max(options, key=lambda x: x[0])
        target = target and height == 0.1242
      # If an oblique rim fit puts the *front* of an upright target
      # through the stop, retain stereo X but fall back to the deck depth
      # prior used by the sleeve fit. Do not alter valid offsets or shrink
      # the neighbour collision models.
      stop_correction = 0.0
      if not legacy and target and xyz[1] - radius < FRONT_STOP_Y:
        stop_correction = float(y - xyz[1])
        xyz = bottom(xyz[0], y)
      T = np.eye(4)
      T[:3, :3] = DECK_ROT
      T[:3, 3] = xyz
      detections.append(
        dict(
          T=T,
          half=[radius, radius, height / 2],
          pixel=pixel(eyes[0], xyz + height / 2 * NORMAL),
          eligible=bool(target and q > 0.11),
          confidence=float(red),
          lid_score=q,
          stop_correction_m=stop_correction,
          size_method="label" if legacy else "stereo_rim",
          sleeve=s.tolist(),
        )
      )
      # Occupied space behind each observed front can. These are protective
      # proxies for the back row, never grasp candidates.
      for depth in (1, 2):
        back = T.copy()
        back[:3, 3] += DECK_ROT[:, 1] * (2 * radius + 0.002) * depth
        detections.append(
          dict(T=back, half=[radius, radius, height / 2], eligible=False, proxy=True)
        )
  return detections


def localize(task, eyes):
  if task == "r2":
    return drinks(eyes)
  from retail_ego_apples import apples

  return apples(eyes)
