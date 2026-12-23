#include "boundary.hpp"

#include <stdexcept>

namespace cgfd2d {

void Boundary::load(const Grid& gd, const BoundaryConfig& cfg,
                    const BoundaryData& data, int aux_ncmp) {
  is_enable_pml = 0;
  is_enable_ablexp = 0;
  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      is_sides_pml[idim][iside] = cfg.sides[idim][iside].pml;
      is_sides_free[idim][iside] = cfg.sides[idim][iside].free_surf;
      if (is_sides_pml[idim][iside] == 1) is_enable_pml = 1;
      if (cfg.sides[idim][iside].ablexp == 1) is_enable_ablexp = 1;
    }
  }

  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      PmlSide& ps = pml[idim][iside];
      const PmlData& pd = data.pml[idim][iside];
      ps.is_pml = pd.is_pml;
      ps.ni1 = pd.ni1;
      ps.ni2 = pd.ni2;
      ps.nk1 = pd.nk1;
      ps.nk2 = pd.nk2;
      int ax = (ps.ni2 - ps.ni1 + 1);
      int az = (ps.nk2 - ps.nk1 + 1);
      size_t aux_siz_icmp =
          static_cast<size_t>(ax) * static_cast<size_t>(az);
      ps.aux_siz_ilevel = aux_siz_icmp * aux_ncmp;
      for (int icmp = 0; icmp < 5; icmp++) ps.aux_pos[icmp] = 0;
      for (int icmp = 0; icmp < aux_ncmp; icmp++) {
        ps.aux_pos[icmp] = static_cast<size_t>(icmp) * aux_siz_icmp;
      }
    }
  }

  for (int n = 0; n < 4; n++) {
    blk[n] = data.blk[n];
  }
}

} // namespace cgfd2d
