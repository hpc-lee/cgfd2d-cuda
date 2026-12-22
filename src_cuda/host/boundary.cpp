#include "boundary.hpp"

#include <stdexcept>

namespace cgfd2d {

void Boundary::load(const Grid& gd, const BoundaryConfig& cfg,
                    const BoundaryData& data, int aux_ncmp) {
  nx = gd.nx;
  nz = gd.nz;
  is_enable_pml = 0;
  is_enable_free = 0;
  is_enable_ablexp = 0;
  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      is_sides_pml[idim][iside] = cfg.sides[idim][iside].pml;
      is_sides_free[idim][iside] = cfg.sides[idim][iside].free_surf;
      is_sides_ablexp[idim][iside] = cfg.sides[idim][iside].ablexp;
      if (is_sides_pml[idim][iside] == 1) is_enable_pml = 1;
      if (is_sides_free[idim][iside] == 1) is_enable_free = 1;
      if (is_sides_ablexp[idim][iside] == 1) is_enable_ablexp = 1;
    }
  }

  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      PmlSide& ps = pml[idim][iside];
      const PmlData& pd = data.pml[idim][iside];
      ps.is_pml = pd.is_pml;
      ps.num_layers = pd.num_layers;
      ps.ni1 = pd.ni1;
      ps.ni2 = pd.ni2;
      ps.nk1 = pd.nk1;
      ps.nk2 = pd.nk2;
      ps.A = pd.A;
      ps.B = pd.B;
      ps.D = pd.D;
      int ax = (ps.ni2 - ps.ni1 + 1);
      int az = (ps.nk2 - ps.nk1 + 1);
      ps.aux_nx = ax;
      ps.aux_nz = az;
      ps.aux_siz_iz = static_cast<size_t>(ax);
      ps.aux_siz_icmp = static_cast<size_t>(ax) * static_cast<size_t>(az);
      ps.aux_ncmp = aux_ncmp;
      ps.aux_siz_ilevel = ps.aux_siz_icmp * aux_ncmp;
      for (int icmp = 0; icmp < 5; icmp++) ps.aux_pos[icmp] = 0;
      for (int icmp = 0; icmp < aux_ncmp; icmp++) {
        ps.aux_pos[icmp] = static_cast<size_t>(icmp) * ps.aux_siz_icmp;
      }
      ps.aux_var.assign(4 * ps.aux_siz_ilevel, 0.0f);
      ps.pre_lvl = 0;
      ps.end_lvl = 3;
    }
  }

  for (int n = 0; n < 4; n++) {
    blk[n] = data.blk[n];
  }
  ablexp_Ex = data.ablexp_Ex;
  ablexp_Ez = data.ablexp_Ez;
  vecVx2Vz = data.vecVx2Vz;
  if (static_cast<int>(ablexp_Ex.size()) != nx ||
      static_cast<int>(ablexp_Ez.size()) != nz) {
    throw std::runtime_error("boundary ABLEXP mask size mismatch");
  }
  if (is_enable_free == 1 &&
      static_cast<int>(vecVx2Vz.size()) != nx * 4) {
    throw std::runtime_error("boundary free-surface matrix size mismatch");
  }
}

} // namespace cgfd2d
