CARTONS = ["target_carton", "fc_r3_neighbor_r3t2_0_0", "fc_r3_neighbor_r3t2_0_1", "fc_r3_neighbor_r3t2_1_0",
           "fc_r3_neighbor_r3t2_1_1"]
FRONT_X, REAR_X = 0.9555, 0.9555 - 0.080  # rows 80 mm apart in depth (30 mm for the fingers between them)
COL_Y = [0.3965, 0.5665, 0.7365]  # columns 170 mm apart (30 mm between cartons); the empty slot is the last
TARGETS = [(REAR_X, COL_Y[0]), (REAR_X, COL_Y[1]), (FRONT_X, COL_Y[0]), (FRONT_X, COL_Y[1]), (FRONT_X, COL_Y[2])]
ANCHOR, SIGMA = (0.014, 0.0, 0.024), 0.016
TOTE_C = (1.43, 1.28)
def carton_box(T, np, T_bw=None, margin=0.004, object_margin=0.002, name="carton") -> dict:
  """Oriented box of a 140 x 50 x 50 mm carton at world pose T (origin at its bottom centre), in the base frame if
  ``T_bw`` is given."""
  if T_bw is not None:
    T = T_bw @ T
  centre = T[:3, 3] + T[:3, :3] @ np.array([0.0, 0.0, 0.025])
  return dict(name=name, centre=centre, half=np.array([0.07, 0.025, 0.025]), rot=T[:3, :3].copy(), margin=margin,
              object_margin=object_margin)
