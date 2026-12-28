import numpy as np

DT = 0.01
DECIMATION = 5
LIFT_START, HOLD_START, END = 80, 150, 190
def _shove(push, T, mass):
  """30 ms rectangular pulse at 9 mm above base. Nominal travel from Coulomb sliding.

  A scalar calibration factor accounts for transients in the contact solver. Push is
  a nominal distance in the initial carton frame, not a prescribed displacement.
  """
  length = np.linalg.norm(push)
  if length == 0:
    return np.zeros(6)
  a, dt = 0.8 * 9.81, 0.03
  speed = 0.5 * (np.sqrt((dt * a) ** 2 + 8 * a * length * 1.25) - dt * a)
  fx, fy = T[:2, :2] @ push * (mass * (a + speed / dt) / length)
  return np.array([fx, fy, 0.0, 0.016 * fy, -0.016 * fx, 0.0])


def _angle(A, B):
  return np.degrees(np.arccos(np.clip(((A * B).sum(axis=(-2, -1)) - 1) * 0.5, -1, 1)))


def _lift(k):
  if LIFT_START <= k < HOLD_START:
    span = HOLD_START - LIFT_START
    return (0.18 / (span * DT)) * np.sin(np.pi * (k - LIFT_START + 0.5) / span) ** 2
  return 0.0


def _metrics(case, mode, push, wrench, relative, obj, palm, touches, efforts, geometry):
  goal = obj @ relative
  errors = 1000 * np.linalg.norm(goal[:, :3, 3] - palm[:, :3, 3], axis=1)
  angles = _angle(goal[:, :3, :3], palm[:, :3, :3])
  rise = 1000 * (obj[:, 2, 3] - obj[0, 2, 3])
  arm = 1000 * (palm[:, 2, 3] - palm[0, 2, 3])
  local = palm[:, :3, :3].transpose(0, 2, 1)
  pos = np.einsum("ijk,ik->ij", local, obj[:, :3, 3] - palm[:, :3, 3])
  rot = local @ obj[:, :3, :3]
  drift = 1000 * np.linalg.norm(pos[-1] - pos[LIFT_START])
  turn = _angle(rot[-1], rot[LIFT_START])
  shift = 1000 * np.linalg.norm(obj[:21, :2, 3] - obj[0, :2, 3], axis=1)
  hold = touches[HOLD_START:]
  opposing = (hold[:, 0] & hold[:, 1:].any(axis=1)).mean()
  min_rise, min_arm = rise[HOLD_START:].min(), arm[HOLD_START:].min()
  # A one-milliradian numerical tolerance for soft MuJoCo joint constraints.
  feasible = geometry["support_ticks"] == 0 and geometry["arm_violation_rad"] <= 0.001
  held = bool(feasible and min_rise >= 60 and min_arm >= 65 and opposing >= 0.8 and drift < 35)
  strict_held = bool(held and hold.all(axis=1).mean() >= 0.8)
  saturation = (np.abs(efforts[LIFT_START:]) >= 0.98).mean()
  # Bounded dense credit before the sparse lift-and-hold event.
  alignment = np.exp(-errors[30:80] / 12 - angles[30:80] / 25).mean()
  lift = np.clip(min_rise / 90, 0, 1)
  score = (
    2.0 * held
    + lift
    + alignment
    + 0.5 * hold.mean()
    + 0.3 * opposing
    + 0.25 * np.exp(-drift / 18 - turn / 30)
    - 0.15 * saturation
    + 0.6 * hold.all(axis=1).mean()
    + 0.5 * strict_held
  )
  if not feasible:
    score = -1.0
  return dict(
    case_id=case["case_id"],
    idx=int(case["idx"]),
    split=case["split"],
    mode=mode,
    alignment=float(alignment),
    mean_error_mm=float(errors[30:80].mean()),
    mean_error_deg=float(angles[30:80].mean()),
    push=push.tolist(),
    force_n=float(np.linalg.norm(wrench[:2])),
    score=float(score),
    held=held,
    strict_held=strict_held,
    feasible=feasible,
    rise_mm=float(rise[-1]),
    palm_rise_mm=float(arm[-1]),
    min_rise_mm=float(min_rise),
    min_palm_rise_mm=float(min_arm),
    contact=float(hold.mean()),
    contact_all=float(hold.all(axis=1).mean()),
    opposing=float(opposing),
    saturation=float(saturation),
    thumb_contact=float(hold[:, 0].mean()),
    index_contact=float(hold[:, 1].mean()),
    middle_contact=float(hold[:, 2].mean()),
    drift_mm=float(drift),
    turn_deg=float(turn),
    displacement_mm=float(shift.max()),
    start_error_mm=float(errors[0]),
    peak_error_mm=float(errors[:31].max()),
    close_error_mm=float(errors[LIFT_START]),
    start_error_deg=float(angles[0]),
    peak_error_deg=float(angles[:31].max()),
    close_error_deg=float(angles[LIFT_START]),
    **geometry,
  )
