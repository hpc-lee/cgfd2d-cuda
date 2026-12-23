#include "grid.hpp"

namespace cgfd2d {

Grid::Grid(int ni_, int nk_) : ni(ni_), nk(nk_) {
  nx = ni + 2 * fdx_nghosts;
  nz = nk + 2 * fdz_nghosts;
  ni1 = fdx_nghosts;
  ni2 = ni1 + ni - 1;
  nk1 = fdz_nghosts;
  nk2 = nk1 + nk - 1;
  siz_iz = static_cast<size_t>(nx);
  siz_icmp = static_cast<size_t>(nx) * static_cast<size_t>(nz);
}

} // namespace cgfd2d
