#include "media_internal.hpp"

namespace cgfd2d {
namespace media_detail {

void grid_loc_medium(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int indx_cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    indx_cum += gm.NGz[i];
    layer_indx.insert(indx_cum);
  }
  for (int k = 0; k < g.nz; k++) {
    for (int i = 0; i < g.nx; i++) {
      size_t indx = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * g.siz_iz;
      Point2 A(g.x2d[indx], g.z2d[indx]);
      float var[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      assign_grid_point(static_cast<size_t>(i), static_cast<size_t>(k), A, cache,
                        xvec, layer_indx, var);
      convert_point_var_to_medium(md, indx, var, media_type);
    }
  }
}

// ---------------------------------------------------------------------------
// Layer har/ari
// ---------------------------------------------------------------------------
void grid_ac_iso_har(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_rho = 0.0f, har_kappa = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float rho = var[0], vp = var[1];
          ari_rho += rho;
          har_kappa += (1.0 / (vp * vp * rho));
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        md.kappa[indx] = static_cast<float>(1.0 * num_dis / har_kappa);
        ari_rho = har_kappa = 0.0f;
      });
}

void grid_ac_iso_ari(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_rho = 0.0f, ari_kappa = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float rho = var[0], vp = var[1];
          ari_rho += rho;
          ari_kappa += (vp * vp * rho);
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        md.kappa[indx] = static_cast<float>(ari_kappa / num_dis);
        ari_rho = ari_kappa = 0.0f;
      });
}

void grid_el_iso_har(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_rho = 0.0f, har_kappa = 0.0f, har_mu = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float rho = var[0], vp = var[1], vs = var[2];
          float mu = vs * vs * rho;
          float lambda = vp * vp * rho - 2.0 * mu;
          ari_rho += rho;
          har_kappa += (1.0 / (lambda + mu));
          har_mu += (1.0 / mu);
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        har_mu = static_cast<float>(num_dis * 1.0 / har_mu);
        har_kappa = static_cast<float>(num_dis * 1.0 / har_kappa);
        ari_rho = static_cast<float>(ari_rho / num_dis);
        store_iso_results(md, indx, har_kappa - har_mu, har_mu, ari_rho);
        ari_rho = har_kappa = har_mu = 0.0f;
      });
}

void grid_el_iso_ari(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_rho = 0.0f, ari_lam = 0.0f, ari_mu = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float rho = var[0], vp = var[1], vs = var[2];
          float mu = vs * vs * rho;
          float lambda = vp * vp * rho - 2.0 * mu;
          ari_rho += rho;
          ari_lam += lambda;
          ari_mu += mu;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        store_iso_results(
            md, indx,
            static_cast<float>(ari_lam / (num_dis * 1.0)),
            static_cast<float>(ari_mu / (num_dis * 1.0)),
            static_cast<float>(ari_rho / (num_dis * 1.0)));
        ari_rho = ari_lam = ari_mu = 0.0f;
      });
}

void grid_el_vti_har(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float har_c11 = 0.0f, har_c13 = 0.0f, har_c33 = 0.0f, har_c55 = 0.0f, ari_rho = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float c11_p, c33_p, c55_p, c13_p, rho_p;
          para2vti(var, media_type, c11_p, c33_p, c55_p, c13_p, rho_p);
          har_c11 += (1.0 / c11_p);
          har_c13 += (1.0 / c13_p);
          har_c33 += (1.0 / c33_p);
          har_c55 += (1.0 / c55_p);
          ari_rho += rho_p;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.c11[indx] = static_cast<float>(1.0 * num_dis / har_c11);
        md.c13[indx] = static_cast<float>(1.0 * num_dis / har_c13);
        md.c33[indx] = static_cast<float>(1.0 * num_dis / har_c33);
        md.c55[indx] = static_cast<float>(1.0 * num_dis / har_c55);
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        har_c11 = har_c13 = har_c33 = har_c55 = ari_rho = 0.0f;
      });
}

void grid_el_vti_ari(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_c11 = 0.0f, ari_c13 = 0.0f, ari_c33 = 0.0f, ari_c55 = 0.0f, ari_rho = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float c11_p, c33_p, c55_p, c13_p, rho_p;
          para2vti(var, media_type, c11_p, c33_p, c55_p, c13_p, rho_p);
          ari_c11 += c11_p;
          ari_c13 += c13_p;
          ari_c33 += c33_p;
          ari_c55 += c55_p;
          ari_rho += rho_p;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.c11[indx] = static_cast<float>(ari_c11 / num_dis);
        md.c13[indx] = static_cast<float>(ari_c13 / num_dis);
        md.c33[indx] = static_cast<float>(ari_c33 / num_dis);
        md.c55[indx] = static_cast<float>(ari_c55 / num_dis);
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        ari_c11 = ari_c13 = ari_c33 = ari_c55 = ari_rho = 0.0f;
      });
}

void grid_el_aniso_har(Medium& md, const Grid& g, const GridModel& gm,
                       int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float har_c11 = 0.0f, har_c13 = 0.0f, har_c15 = 0.0f, har_c33 = 0.0f,
        har_c35 = 0.0f, har_c55 = 0.0f, ari_rho = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float c11_p, c13_p, c15_p, c33_p, c35_p, c55_p, rho_p;
          para2tti(var, media_type, c11_p, c13_p, c15_p, c33_p, c35_p, c55_p,
                   rho_p);
          har_c11 += (1.0 / c11_p);
          har_c13 += (1.0 / c13_p);
          har_c15 += (1.0 / c15_p);
          har_c33 += (1.0 / c33_p);
          har_c35 += (1.0 / c35_p);
          har_c55 += (1.0 / c55_p);
          ari_rho += rho_p;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.c11[indx] = static_cast<float>((1.0 * num_dis) / har_c11);
        md.c13[indx] = static_cast<float>((1.0 * num_dis) / har_c13);
        md.c15[indx] = static_cast<float>((1.0 * num_dis) / har_c15);
        md.c33[indx] = static_cast<float>((1.0 * num_dis) / har_c33);
        md.c35[indx] = static_cast<float>((1.0 * num_dis) / har_c35);
        md.c55[indx] = static_cast<float>((1.0 * num_dis) / har_c55);
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        har_c11 = har_c13 = har_c15 = har_c33 = har_c35 = har_c55 = 0.0f;
        ari_rho = 0.0f;
      });
}

void grid_el_aniso_ari(Medium& md, const Grid& g, const GridModel& gm,
                       int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_loc_medium(md, g, gm, media_type);
  if (gm.NL < 2) return;
  float ari_c11 = 0.0f, ari_c13 = 0.0f, ari_c15 = 0.0f, ari_c33 = 0.0f,
        ari_c35 = 0.0f, ari_c55 = 0.0f, ari_rho = 0.0f;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  run_grid_submesh(
      g.nx, g.nz, gm.NL, gm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, P, cache, xvec, layer_indx, var);
        if (on == 0) {
          float c11_p, c13_p, c15_p, c33_p, c35_p, c55_p, rho_p;
          para2tti(var, media_type, c11_p, c13_p, c15_p, c33_p, c35_p, c55_p,
                   rho_p);
          ari_c11 += c11_p;
          ari_c13 += c13_p;
          ari_c15 += c15_p;
          ari_c33 += c33_p;
          ari_c35 += c35_p;
          ari_c55 += c55_p;
          ari_rho += rho_p;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.c11[indx] = static_cast<float>(ari_c11 / num_dis);
        md.c13[indx] = static_cast<float>(ari_c13 / num_dis);
        md.c15[indx] = static_cast<float>(ari_c15 / num_dis);
        md.c33[indx] = static_cast<float>(ari_c33 / num_dis);
        md.c35[indx] = static_cast<float>(ari_c35 / num_dis);
        md.c55[indx] = static_cast<float>(ari_c55 / num_dis);
        md.rho[indx] = static_cast<float>(ari_rho / num_dis);
        ari_c11 = ari_c13 = ari_c15 = ari_c33 = ari_c35 = ari_c55 = 0.0f;
        ari_rho = 0.0f;
      });
}

// ---------------------------------------------------------------------------
// Grid TTI equivalent methods
// ---------------------------------------------------------------------------
void grid_el_iso_tti(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_el_iso_har(md, g, gm, media_type);
  for (size_t i = 0; i < g.siz_icmp; ++i) {
    md.c11[i] = md.c13[i] + 2.0 * md.c55[i];
    md.c33[i] = md.c11[i];
    md.c15[i] = 0.0f;
    md.c35[i] = 0.0f;
  }
  if (gm.NL < 2) return;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(g.nx, g.nz, GRID_CURV, g.x2d.data(), g.z2d.data(), Hx, Hz);
  std::vector<int> MaterNum(g.nx * g.nz, 0);
  MarkLayerNumber(GRID_CURV, Hx, Hz, g.nx, g.nz, gm.NL, gm.NGz,
                  MaterNum.data(), gm);
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  for (size_t k = 1; k < g.nz - 1; k++) {
    for (size_t i = 1; i < g.nx - 1; i++) {
      size_t indx = i + k * g.nx;
      int v[4];
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, 4, gm.NL) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = v[0] + v[1] + v[2] + v[3];
      int interNum = -1;
      sum = sum / 4 + 1;
      for (int jv = 0; jv < 4; jv++) {
        interNum = std::max(interNum, v[jv]);
        v[jv] -= sum;
      }
      int cubeState = 0;
      if (v[0] < 0) cubeState |= 1;
      if (v[1] < 0) cubeState |= 2;
      if (v[2] < 0) cubeState |= 4;
      if (v[3] < 0) cubeState |= 8;
      std::set<Point2> intersectionList;
      const auto& elev_arr = gm.get("elevation");
      const float* zrow = elev_arr.data() + static_cast<size_t>(interNum) * NX;
      if (edgeTable[cubeState] & 1)
        getInterfaceIntersection_grid(xvec, zrow, M.v[0], M.v[1],
                                      intersectionList);
      if (edgeTable[cubeState] & 2)
        getInterfaceIntersection_grid(xvec, zrow, M.v[1], M.v[2],
                                      intersectionList);
      if (edgeTable[cubeState] & 4)
        getInterfaceIntersection_grid(xvec, zrow, M.v[2], M.v[3],
                                      intersectionList);
      if (edgeTable[cubeState] & 8)
        getInterfaceIntersection_grid(xvec, zrow, M.v[3], M.v[0],
                                      intersectionList);
      if (intersectionList.size() != 2) continue;
      auto it = intersectionList.begin();
      Point2 P1 = *it;
      it++;
      Point2 P2 = *it;
      Vector2 x_new = P2 - P1;
      if (P1.x > P2.x) x_new = P1 - P2;
      double theta = std::atan2(x_new.z, x_new.x);
      float tmp1 = 0.0f, tmp2 = 0.0f, harM = 0.0f, harmu = 0.0f;
      Point2 SubGrid[(NG_SUB + 1) * (NG_SUB + 1)];
      MeshSubdivide(M, SubGrid);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, SubGrid[isg], cache, xvec,
                                   layer_indx, var);
        if (on == 1) {
          num_dis--;
        } else {
          float vp = var[1], vs = var[2], rho = var[0];
          float mu = vs * vs * rho, lam2mu = vp * vp * rho;
          float lam = lam2mu - 2.0 * mu;
          tmp1 += (lam / lam2mu);
          tmp2 += (lam2mu - lam * lam / lam2mu);
          harM += (1 / lam2mu);
          harmu += (1 / mu);
        }
      }
      tmp1 /= num_dis;
      tmp2 /= num_dis;
      harM = static_cast<float>(num_dis * 1.0 / harM);
      harmu = static_cast<float>(num_dis * 1.0 / harmu);
      float A = tmp2 + harM * tmp1 * tmp1;
      float B = harM * tmp1;
      BondTransform2d(A, B, 0, harM, 0, harmu, static_cast<float>(theta),
                      md.c11[indx], md.c13[indx], md.c15[indx], md.c33[indx],
                      md.c35[indx], md.c55[indx]);
    }
  }
}

void grid_el_vti_tti(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
  GridFieldCache cache(gm, media_type);
  grid_el_vti_ari(md, g, gm, media_type);
  for (size_t i = 0; i < g.siz_icmp; ++i) {
    md.c15[i] = 0.0f;
    md.c35[i] = 0.0f;
  }
  if (gm.NL < 2) return;
  int NX = gm.NX;
  std::vector<float> xvec(NX);
  for (int i = 0; i < NX; i++) xvec[i] = gm.MINX + gm.DX * i;
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(g.nx, g.nz, GRID_CURV, g.x2d.data(), g.z2d.data(), Hx, Hz);
  std::vector<int> MaterNum(g.nx * g.nz, 0);
  MarkLayerNumber(GRID_CURV, Hx, Hz, g.nx, g.nz, gm.NL, gm.NGz,
                  MaterNum.data(), gm);
  std::set<int> layer_indx;
  int cum = 0;
  for (int i = 0; i < gm.NL - 1; i++) {
    cum += gm.NGz[i];
    layer_indx.insert(cum);
  }
  for (size_t k = 1; k < g.nz - 1; k++) {
    for (size_t i = 1; i < g.nx - 1; i++) {
      size_t indx = i + k * g.nx;
      int v[4];
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, 4, gm.NL) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = v[0] + v[1] + v[2] + v[3];
      int interNum = -1;
      sum = sum / 4 + 1;
      for (int jv = 0; jv < 4; jv++) {
        interNum = std::max(interNum, v[jv]);
        v[jv] -= sum;
      }
      int cubeState = 0;
      if (v[0] < 0) cubeState |= 1;
      if (v[1] < 0) cubeState |= 2;
      if (v[2] < 0) cubeState |= 4;
      if (v[3] < 0) cubeState |= 8;
      std::set<Point2> intersectionList;
      const auto& elev_arr = gm.get("elevation");
      const float* zrow = elev_arr.data() + static_cast<size_t>(interNum) * NX;
      if (edgeTable[cubeState] & 1)
        getInterfaceIntersection_grid(xvec, zrow, M.v[0], M.v[1],
                                      intersectionList);
      if (edgeTable[cubeState] & 2)
        getInterfaceIntersection_grid(xvec, zrow, M.v[1], M.v[2],
                                      intersectionList);
      if (edgeTable[cubeState] & 4)
        getInterfaceIntersection_grid(xvec, zrow, M.v[2], M.v[3],
                                      intersectionList);
      if (edgeTable[cubeState] & 8)
        getInterfaceIntersection_grid(xvec, zrow, M.v[3], M.v[0],
                                      intersectionList);
      if (intersectionList.size() != 2) continue;
      auto it = intersectionList.begin();
      Point2 P1 = *it;
      it++;
      Point2 P2 = *it;
      Vector2 x_new = P2 - P1;
      if (P1.x > P2.x) x_new = P1 - P2;
      double theta = std::atan2(x_new.z, x_new.x);
      float tmp1 = 0.0f, tmp2 = 0.0f, har33 = 0.0f, har55 = 0.0f;
      Point2 SubGrid[(NG_SUB + 1) * (NG_SUB + 1)];
      MeshSubdivide(M, SubGrid);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, SubGrid[isg], cache, xvec,
                                   layer_indx, var);
        if (on == 1) {
          num_dis--;
        } else {
          float c11_p, c33_p, c55_p, c13_p, rho_p;
          para2vti(var, media_type, c11_p, c33_p, c55_p, c13_p, rho_p);
          tmp1 += (c13_p / c33_p);
          tmp2 += (c11_p - c13_p * c13_p / c33_p);
          har33 += (1 / c33_p);
          har55 += (1 / c55_p);
        }
      }
      tmp1 /= num_dis;
      tmp2 /= num_dis;
      har33 = static_cast<float>(num_dis * 1.0 / har33);
      har55 = static_cast<float>(num_dis * 1.0 / har55);
      float c11_z = tmp2 + har33 * tmp1 * tmp1;
      float c13_z = har33 * tmp1;
      float c33_z = har33;
      float c55_z = har55;
      BondTransform2d(c11_z, c13_z, 0, c33_z, 0, c55_z,
                      static_cast<float>(theta), md.c11[indx], md.c13[indx],
                      md.c15[indx], md.c33[indx], md.c35[indx], md.c55[indx]);
    }
  }
}


} // namespace media_detail
} // namespace cgfd2d
