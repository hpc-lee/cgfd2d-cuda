#include "grid.hpp"

namespace cgfd2d {

Grid::Grid(int ni_, int nk_) : ni(ni_), nk(nk_) {
  nx = ni + 2 * fdx_nghosts;
  nz = nk + 2 * fdz_nghosts;
  ni1 = fdx_nghosts;
  ni2 = ni1 + ni - 1;
  nk1 = fdz_nghosts;
  nk2 = nk1 + nk - 1;
  npoint_ghosts = fdz_nghosts;
  siz_iz = static_cast<size_t>(nx);
  siz_icmp = static_cast<size_t>(nx) * static_cast<size_t>(nz);
  x2d.assign(siz_icmp, 0.0f);
  z2d.assign(siz_icmp, 0.0f);
}

void Grid::geometric_symmetry(std::vector<float>& v) const {
  auto at = [&](int i, int k) -> float& {
    return v[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  };
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < ni1; i++) {
      at(i, k) = 2.0f * at(ni1, k) - at(2 * ni1 - i, k);
    }
  }
  for (int k = 0; k < nz; k++) {
    for (int i = ni2 + 1; i < nx; i++) {
      at(i, k) = 2.0f * at(ni2, k) - at(2 * ni2 - i, k);
    }
  }
  for (int k = 0; k < nk1; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = 2.0f * at(i, nk1) - at(i, 2 * nk1 - k);
    }
  }
  for (int k = nk2 + 1; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = 2.0f * at(i, nk2) - at(i, 2 * nk2 - k);
    }
  }
}

void Grid::mirror_symmetry(std::vector<float>& v) const {
  auto at = [&](int i, int k) -> float& {
    return v[static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz];
  };
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < ni1; i++) {
      at(i, k) = at(2 * ni1 - i, k);
    }
  }
  for (int k = 0; k < nz; k++) {
    for (int i = ni2 + 1; i < nx; i++) {
      at(i, k) = at(2 * ni2 - i, k);
    }
  }
  for (int k = 0; k < nk1; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = at(i, 2 * nk1 - k);
    }
  }
  for (int k = nk2 + 1; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      at(i, k) = at(i, 2 * nk2 - k);
    }
  }
}

} // namespace cgfd2d
