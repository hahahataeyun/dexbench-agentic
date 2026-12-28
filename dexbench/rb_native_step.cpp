// MuJoCo bridge for rigid contacts supplied by Newton, in MJWarp geom order.
#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>

template<typename T>
static int integrate(const mjModel* m, mjData* d, int n, const int* geom, const int* dim,
                       const T* dist, const T* pos, const T* frame,
                       const T* margin, const T* friction, const T* solref,
                       const T* solreffriction, const T* solimp, const T* adhesion,
                       double* forces) {
  static_assert(sizeof(mjtNum) == sizeof(double));
  if (mj_version() != mjVERSION_HEADER || d->pstack != 0) return -1;
  for (int i = 0; i < n; ++i) {
    if (dim[i] != 1 && dim[i] != 3 && dim[i] != 4 && dim[i] != 6) return -2;
    for (int j = 0; j < 2; ++j)
      if (geom[2*i+j] < 0 || geom[2*i+j] >= m->ngeom) return -3;
  }
  mj_fwdKinematics(m, d);
  mj_makeM(m, d);
  mj_factorM(m, d);

  // Replace mj_collision. mj_addContact resets the constraint arena at ncon.
  d->ncon = 0;
  d->parena = 0;
  for (int i = 0; i < n; ++i) {
    mjContact c{};
    c.dim = dim[i];
    c.geom1 = c.geom[0] = geom[2*i];
    c.geom2 = c.geom[1] = geom[2*i+1];
    c.flex[0] = c.flex[1] = c.elem[0] = c.elem[1] = c.vert[0] = c.vert[1] = -1;
    c.dist = dist[i];
    c.includemargin = margin[i];
    c.adhesion = adhesion ? adhesion[i] : 0;
    c.exclude = (c.dist >= c.includemargin && c.adhesion == 0);
    c.efc_address = -1;
    std::copy_n(pos + 3*i, 3, c.pos);
    std::copy_n(frame + 9*i, 9, c.frame);
    std::copy_n(friction + 5*i, 5, c.friction);
    std::copy_n(solref + 2*i, 2, c.solref);
    std::copy_n(solreffriction + 2*i, 2, c.solreffriction);
    std::copy_n(solimp + 5*i, 5, c.solimp);
    if (mj_addContact(m, d, &c)) return -4;
  }
  mj_makeConstraint(m, d);
  mj_island(m, d);
  mj_projectConstraint(m, d);
  mj_transmission(m, d);
  mj_fwdVelocity(m, d);
  mj_step2(m, d);
  // mj_checkAcc can reset time, state and contacts, including when n == 0.
  // The warning survives auto-reset. Never export the reset state to Newton.
  if (d->warning[mjWARN_BADQACC].number) return -11;
  if (d->ncon != n) return -5;
  for (int i = 0; i < n; ++i) {
    const auto& c = d->contact[i];
    if (c.efc_address < 0) continue;
    if (c.efc_address + c.dim > d->nefc) return -6;
    if (forces) std::copy_n(d->efc_force + c.efc_address, c.dim, forces + 6*i);
  }
  return 0;
}

extern "C" int rb_step(const mjModel* m, mjData* d, int n, const int* geom, const int* dim,
                       const double* dist, const double* pos, const double* frame,
                       const double* margin, const double* friction, const double* solref,
                       const double* solreffriction, const double* solimp, const double* adhesion,
                       double* forces) {
  return integrate(m, d, n, geom, dim, dist, pos, frame, margin, friction, solref,
                   solreffriction, solimp, adhesion, forces);
}

// Bound once to the fixed, pinned Packet views and MuJoCo's persistent state arrays.
struct Transfer {
  float* host;
  double* native;
  int count;
};

extern "C" int rb_advance(const mjModel* m, mjData* d, const Transfer* fields,
                          int inputs, int outputs, const void* const* packet,
                          int capacity, int width, int force_capacity) {
  const int n = *static_cast<const int*>(packet[0]);
  if (n < 0 || n > capacity) return -7;
  d->time = *static_cast<const float*>(packet[1]);
  const auto* geom = static_cast<const int*>(packet[2]);
  const auto* dim = static_cast<const int*>(packet[3]);
  for (int i = 0; i < inputs; ++i) {
    const auto& t = fields[i];
    std::copy_n(t.host, t.count, t.native);
  }
  if (m->neq) std::copy_n(static_cast<const bool*>(packet[13]), m->neq, d->eq_active);
  auto contact = [packet](int i) { return static_cast<const float*>(packet[i]); };
  int code = integrate(m, d, n, geom, dim, contact(4), contact(5), contact(6),
                       contact(7), contact(8), contact(9), contact(10), contact(11),
                       contact(12), nullptr);
  if (code) return code;
  if (d->nefc > force_capacity) return -8;
  for (int i = inputs; i < inputs + outputs; ++i) {
    const auto& t = fields[i];
    std::copy_n(t.native, t.count, t.host);
    if (t.native == d->qpos || t.native == d->qvel)
      for (int j = 0; j < t.count; ++j)
        if (!std::isfinite(t.host[j])) return -9;
  }
  auto output = [packet](int i) { return const_cast<void*>(packet[i]); };
  *static_cast<float*>(output(14)) = d->time;
  *static_cast<int*>(output(15)) = d->nefc;
  if (packet[16]) {
    int niter = 0;
    if (d->nefc)
      for (int i = 0; i < std::min<int>(mjNISLAND, std::max<int>(1, d->nisland)); ++i)
        niter = std::max(niter, d->solver_niter[i]);
    *static_cast<int*>(output(16)) = niter;
  }
  auto* address = static_cast<int*>(output(17));
  auto* force = static_cast<float*>(output(18));
  std::copy_n(d->efc_force, d->nefc, force);
  std::fill(force + d->nefc, force + force_capacity, 0.f);
  std::fill_n(address, capacity * width, -1);
  for (int i = 0; i < n; ++i) {
    if (dim[i] > width) return -10;
    int start = d->contact[i].efc_address;
    if (start >= 0)
      for (int j = 0; j < dim[i]; ++j)
        address[width*i+j] = start+j;
  }
  return 0;
}
