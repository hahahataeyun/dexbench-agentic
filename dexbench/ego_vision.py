"""Model-based stereo carton localization. Inputs are pixels and a calibrated rig only.

All quantities are in metres. The carton is 140 x 50 x 50 mm, frame at bottom.
Match printed faces in a plane sweep; refine the same physical face against both
eyes. A similarity peak in a single frame is insufficient for acceptance.
"""

import zipfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

FLOOR = 0.904286
EXTENT = (0.070, 0.025, 0.025)
TOTE = np.array([1.43, 1.28])
DT = 0.002
cv2.setNumThreads(2)


@lru_cache(maxsize=1)
def artwork(face=2):
  scene = Path("/workspaces/dexbench_arena/assets/env/e1_retail/fc/integrated/scene.usdz")
  if not scene.exists():
    scene = Path.home() / "DexBench/assets/env/e1_retail/fc/integrated/scene.usdz"
  with zipfile.ZipFile(scene) as f:
    png = f.read(
      "resources/object_library/cracker_pack_121g/usd/textures/T_Film_Printed_BaseColor.png"
    )
  # Long sides use the same UV scale. Each face is parameterised with
  # its normal pointing up and local +X along the length of the carton.
  v_center = {2: 0.4424, -2: 0.9117, 1: 0.2078, -1: 0.6770}[face]
  x, y = np.meshgrid(np.arange(-140, 141) / 2000, np.arange(-50, 51) / 2000)
  texture = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_GRAYSCALE)
  pix = cv2.remap(
    texture,
    ((0.3679 + 5.1361 * x) * texture.shape[1]).astype("f"),
    ((v_center + 5.1361 * y) * texture.shape[0]).astype("f"),
    cv2.INTER_LINEAR,
  )
  return pix.astype("f") / 255.0


def signal(rgb):
  # White lettering and pale crackers on violet film.
  return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f") / 255.0


def project(K, T):
  P = K @ np.linalg.inv(T)[:3]
  P[:2] -= 0.5 * P[2]  # pixel-centre coordinates
  return P


def warp_to_plane(img, P, z, origin=TOTE):
  H = P[:, [0, 1, 3]].copy()
  H[:, 2] += z * P[:, 2]
  H = H @ np.array([[DT, 0, origin[0] - 0.38], [0, -DT, origin[1] + 0.28], [0, 0, 1.0]])
  return cv2.warpPerspective(img, H, (381, 281), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)


@lru_cache(maxsize=1)
def kernels(face=2):
  small = cv2.GaussianBlur(artwork(face), (0, 0), 2.3)[6:-6:4, 4:-4:4]
  h, w = small.shape
  out = []
  for angle in range(0, 360, 5):
    A = cv2.getRotationMatrix2D(((w - 1) * 0.5, (h - 1) * 0.5), angle, 1)
    A[:, 2] += [38 - (w - 1) * 0.5, 38 - (h - 1) * 0.5]
    pad = cv2.warpAffine(small, A, (77, 77), borderValue=0.08)
    out.append((np.radians(angle), pad))
  return out


def peaks(images, planes, origin=TOTE, half=(0.265, 0.17), face=2):
  hyps = []
  for z in planes:
    rect = [warp_to_plane(img, P, z, origin) for img, P in images]
    for angle, pattern in kernels(face):
      scores = sum(cv2.matchTemplate(im, pattern, cv2.TM_CCOEFF_NORMED) for im in rect) * 0.5
      y, x = np.where((scores > 0.26) & (scores == cv2.dilate(scores, np.ones((15, 15), np.uint8))))
      for j, i in zip(y, x, strict=False):
        xy = origin + DT * np.array([i + 38 - 190, 140 - j - 38])
        if np.all(np.abs(xy - origin) < half):
          hyps.append((float(scores[j, i]), *xy, z, angle))
  selected = []
  for h in sorted(hyps, reverse=True):
    if any(np.linalg.norm(np.subtract(h[1:3], g[1:3])) < 0.040 for g in selected):
      continue
    selected.append(h)
    if len(selected) >= 12:
      break
  return selected


def pose_of_face(x):
  pose = np.eye(4)
  pose[:3, :3] = Rotation.from_euler("xyz", x[3:]).as_matrix()
  pose[:3, 3] = x[:3] - 0.05 * pose[:3, 2]
  return pose


def refine(images, guess, *, flat=False, face=2):
  """Robust joint photometric fit via image gradients and damped Gauss-Newton."""
  _, cx, cy, cz, yaw = guess
  x = np.array([cx, cy, cz, 0.0, 0.0, yaw])
  dof = [0, 1, 5] if flat else range(6)
  for sig, iters in [(1.9, 9), (0.85, 8)]:
    model = cv2.GaussianBlur(artwork(face), (0, 0), sig * 1.9)[10:-10:3, 10:-10:3]
    sy, sx = np.indices(model.shape)
    uv = (np.stack((3 * sx - 130, 40 - 3 * sy), -1) / 2000).reshape(-1, 2)
    target = model.ravel()
    target = (target - target.mean()) / target.std()
    prepared = []
    for img, P in images:
      blur = cv2.GaussianBlur(img, (0, 0), sig * img.shape[1] / 1280)
      dy, dx = np.gradient(blur)
      prepared.append((cv2.merge([blur, dx, dy]), P))
    for _ in range(iters):
      R = Rotation.from_euler("xyz", x[3:]).as_matrix()
      v = uv @ R[:, :2].T
      pts = x[:3] + v
      A, b, correlations = [], [], []

      def projections(P, pts=pts):
        p = pts @ P[:, :3].T + P[:, 3]
        return p[:, :2] / p[:, 2:], p[:, 2:]

      for stack, P in prepared:
        p, d = projections(P)
        sample = cv2.remap(stack, p.astype("f").reshape(-1, 1, 2), None, cv2.INTER_LINEAR).reshape(
          -1, 3
        )
        values = sample[:, 0]
        grad = sample[:, 1:]
        std = max(0.045, values.std())
        y = (values - values.mean()) / std
        correlations.append(float(np.mean(y * target)))
        residual = y - target
        grad3d = (grad @ P[:2, :3] - (grad * p).sum(1, keepdims=True) * P[2, :3]) / (d * std)
        jac = np.c_[grad3d, np.cross(v, grad3d)]
        jac -= jac.mean(0) + y[:, None] * (jac * y[:, None]).mean(0)
        w = 1 / np.sqrt(1 + (residual / 1.4) ** 2)
        A.append(w[:, None] * jac)
        b.append(w * residual)
      J = np.vstack(A)[:, dof]
      r = np.concatenate(b)
      normal = J.T @ J
      delta = np.zeros(6)
      delta[list(dof)] = -np.linalg.solve(
        normal + 0.008 * np.diag(normal.diagonal()) + np.eye(len(dof)) * 0.01, J.T @ r
      )
      delta *= min(
        1.0, 0.008 / (1e-9 + np.linalg.norm(delta[:3])), 0.1 / (1e-9 + np.linalg.norm(delta[3:]))
      )
      x[:3] += delta[:3]
      x[3:] = (Rotation.from_rotvec(delta[3:]) * Rotation.from_matrix(R)).as_euler("xyz")
      if np.linalg.norm(delta[:3]) < 0.000015 and np.linalg.norm(delta[3:]) < 0.0003:
        break
  T = pose_of_face(x)
  quality = min(correlations)
  return T, float(quality)


def violet(eyes, T):
  # Reject spurious matches on textureless or occluded surfaces.
  ix, iy = np.meshgrid(np.linspace(-0.065, 0.065, 30), np.linspace(-0.018, 0.018, 10))
  p = np.stack((ix, iy, ix * 0 + 0.05, ix * 0 + 1), -1) @ T.T
  for rgb, K, cam in eyes:
    q = p @ project(K, cam).T
    r, g, b = cv2.split(
      cv2.remap(rgb, (q[:, :, :2] / q[:, :, 2:]).astype("f"), None, cv2.INTER_LINEAR).astype(float)
    )
    if np.mean((b > r * 1.25) & (b > g * 1.35) & (b > 45)) < 0.28:
      return False
  return True


def stereo_images(eyes):
  _, K, T = eyes[0]
  relative = np.linalg.inv(T) @ eyes[1][2]
  expected = np.eye(4)
  expected[0, 3] = 0.063
  if not np.allclose(relative, expected, atol=1e-4) or not np.allclose(eyes[1][1], K):
    raise ValueError("Invalid stereo extrinsics")
  return [(signal(img), project(k, t)) for img, k, t in eyes]


def slot_fix(eyes, xy):
  """Confirm the print at rest on the shelf. This cannot certify release or score."""
  images = stereo_images(eyes)
  xy = np.array(xy)
  for guess in peaks(images, [1.05], xy, (0.045, 0.045)):
    T, quality = refine(images, guess, flat=True)
    offset = T[:2, 3] - xy
    if quality >= 0.52 and np.max(np.abs(offset)) < 0.045 and violet(eyes, T):
      return dict(T=T, quality=quality, offset_mm=offset * 1000)
  return None


def detect(eyes, *, single=False):
  images = stereo_images(eyes)
  floor = FLOOR + 0.05
  planes = [floor] if single else floor + np.arange(0, 0.16, 0.025)
  faces = (2,) if single else (2, -2, 1, -1)
  guesses = [(g, f) for f in faces for g in peaks(images, planes, face=f)]
  out = []
  for g, face in sorted(guesses, reverse=True):
    if not violet(eyes, pose_of_face([*g[1:4], 0.0, 0.0, g[4]])):
      continue
    T, quality = refine(images, g, flat=single, face=face)
    center = T[:3, 3] + T[:3, 2] * 0.025
    if quality < 0.52 or not np.all(np.abs(center[:2] - TOTE) < [0.275, 0.175]):
      continue
    if center[2] < FLOOR + 0.012 or center[2] > 1.14 or T[2, 2] < 0.60:
      continue
    if not single and abs(center[2] - (FLOOR + 0.025)) < 0.009 and T[2, 2] > 0.993:
      T, quality = refine(images, (*g[:3], floor, g[-1]), flat=True, face=face)
    if quality < 0.52 or not violet(eyes, T):
      continue
    if any(np.linalg.norm(center - (m[:3, 3] + m[:3, 2] * 0.025)) < 0.045 for _, m in out):
      continue
    out.append((quality, T))
  return sorted(out, key=lambda a: -a[0])


def load_pair(path):
  data = np.load(path / "calib.npz")
  return [
    (cv2.imread(str(path / f"{n}.png"))[:, :, ::-1].copy(), data["K"], pose)
    for n, pose in zip(("left", "right"), data["poses"], strict=False)
  ]


def rim_label(eyes):
  """Score only the visible top print when side film confuses the footprint.

  A weak full-patch hue ratio alone cannot veto a match if the known rim
  covers part of the top. Require strong independent print evidence and a
  violet region on the unoccluded part in each sensor.
  """
  from ego_evidence import face_visibility

  images = stereo_images(eyes)
  for g in peaks(images, [FLOOR + 0.05]):
    T, q = refine(images, g, flat=True)
    if q < 0.60 or np.linalg.norm(T[:2, 3] - g[1:3]) > 0.014:
      continue
    extent = abs(T[:2, :2]) @ [0.070, 0.025]
    if np.any(abs(T[:2, 3] - TOTE) + extent > [0.275, 0.175]):
      continue
    views = face_visibility(eyes, T)
    if len(views) == 2 and all(
      0.35 < v["visible"] < 0.98 and v["film"] > 0.25 and v["correlation"] > 0.70 for v in views
    ):
      return [(q, T)]
  return []


def visible_end(eyes):
  """Recover a single flat carton whose near end is hidden by the tote rim.

  Two violet components must agree after projection to the known top plane.
  Extend their visible major axis in both directions, then require agreement
  with the printed texture in BOTH eyes. Never infer a pose from hue alone.
  """
  images = stereo_images(eyes)
  z = FLOOR + 0.05
  blobs = []
  for rgb, k, cam in eyes:
    r, g, b = cv2.split(warp_to_plane(rgb, project(k, cam), z).astype(float))
    film = ((b > r * 1.25) & (b > g * 1.35) & (b > 45)).astype("uint8")
    # Printed white letters can split one sheet of wrapping in two.
    connected = cv2.morphologyEx(film, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(connected)
    if n < 2:
      return []
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[idx, cv2.CC_STAT_AREA] < 290:
      return []
    v, u = np.nonzero((labels == idx) & (film > 0))
    if len(u) < 290:
      return []
    blobs.append(TOTE + np.stack([u - 190, 140 - v], 1) * DT)
  if np.linalg.norm(blobs[0].mean(0) - blobs[1].mean(0)) > 0.014:
    return []
  pts = np.concatenate(blobs)
  centre, wh, angle = cv2.minAreaRect(pts.astype("f"))
  if not (0.032 < min(wh) < 0.057 and 0.062 < max(wh) < 0.147):
    return []
  a = np.deg2rad(angle + 90 * (wh[0] < wh[1]))
  offset = 0.5 * (0.140 - max(wh)) * np.array([np.cos(a), np.sin(a)])
  candidates = []
  for pos in (centre + offset, centre - offset):
    if not np.all(abs(pos - TOTE) < [0.265, 0.17]):
      continue
    for yaw in (a, a + np.pi):
      T, q = refine(images, (0, *pos, z, yaw), flat=True)
      if q < 0.57 or np.linalg.norm(T[:2, 3] - pos) > 0.014:
        continue
      # Most pixels in each matched component must lie inside the fitted face.
      if all(
        np.mean(np.all(abs((p - T[:2, 3]) @ T[:2, :2]) < [0.072, 0.027], axis=1)) > 0.93
        for p in blobs
      ):
        candidates.append((q, T))
  return sorted(candidates, key=lambda t: -t[0])[:1]
