#include "boundary.hpp"

#include <cmath>
#include <stdexcept>

namespace cgfd2d {

namespace {

void bdry_cal_abl_len_dh(const Grid& gd, int abs_ni1, int abs_ni2,
                         int abs_nk1, int abs_nk2, int idim, float& avg_L,
                         float& avg_dh) {
  const size_t siz_iz = gd.siz_iz;
  double L = 0.0;
  int num = 0;

  if (idim == 0) {
    for (int k = abs_nk1; k <= abs_nk2; k++) {
      size_t iptr = static_cast<size_t>(abs_ni1) +
                    static_cast<size_t>(k) * siz_iz;
      double x0 = gd.x2d[iptr];
      double z0 = gd.z2d[iptr];
      for (int i = abs_ni1 + 1; i <= abs_ni2; i++) {
        iptr = static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz;
        double x1 = gd.x2d[iptr];
        double z1 = gd.z2d[iptr];
        L += std::sqrt((x1 - x0) * (x1 - x0) + (z1 - z0) * (z1 - z0));
        x0 = x1;
        z0 = z1;
        num += 1;
      }
    }
    avg_dh = static_cast<float>(L / num);
    avg_L = avg_dh * static_cast<float>(abs_ni2 - abs_ni1);
  } else {
    for (int i = abs_ni1; i <= abs_ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(abs_nk1) * siz_iz;
      double x0 = gd.x2d[iptr];
      double z0 = gd.z2d[iptr];
      for (int k = abs_nk1 + 1; k <= abs_nk2; k++) {
        iptr = static_cast<size_t>(i) + static_cast<size_t>(k) * siz_iz;
        double x1 = gd.x2d[iptr];
        double z1 = gd.z2d[iptr];
        L += std::sqrt((x1 - x0) * (x1 - x0) + (z1 - z0) * (z1 - z0));
        x0 = x1;
        z0 = z1;
        num += 1;
      }
    }
    avg_dh = static_cast<float>(L / num);
    avg_L = avg_dh * static_cast<float>(abs_nk2 - abs_nk1);
  }
}

float bdry_pml_cal_R(float num_lay) {
  double val = std::pow(10.0, -((std::log10(static_cast<double>(num_lay)) -
                                1.0) /
                                    std::log10(2.0) +
                               4.0));
  return static_cast<float>(val);
}

float bdry_pml_cal_dmax(float L, float Vp, float Rpp) {
  const float CONSPD = 2.0f;
  double val = -static_cast<double>(Vp) / (2.0 * static_cast<double>(L)) *
               std::log(static_cast<double>(Rpp)) *
               static_cast<double>(CONSPD + 1.0);
  return static_cast<float>(val);
}

float bdry_pml_cal_d(float x, float L, float dmax) {
  if (x < 0.0f) return 0.0f;
  const float CONSPD = 2.0f;
  float ratio = x / L;
  return static_cast<float>(static_cast<double>(dmax) *
                            std::pow(static_cast<double>(ratio),
                                     static_cast<double>(CONSPD)));
}

float bdry_pml_cal_a(float x, float L, float amax) {
  if (x < 0.0f) return 0.0f;
  const float CONSPA = 1.0f;
  float ratio = x / L;
  double val = static_cast<double>(amax) *
               (1.0 - std::pow(static_cast<double>(ratio),
                               static_cast<double>(CONSPA)));
  return static_cast<float>(val);
}

float bdry_pml_cal_b(float x, float L, float bmax) {
  if (x < 0.0f) return 1.0f;
  const float CONSPB = 2.0f;
  float ratio = x / L;
  double val = 1.0 + (static_cast<double>(bmax) - 1.0) *
                         std::pow(static_cast<double>(ratio),
                                  static_cast<double>(CONSPB));
  return static_cast<float>(val);
}

float bdry_ablexp_cal_mask(int i, float vel, float dt, int num_lay, float dh) {
  float len = num_lay * dh;
  int num_step = static_cast<int>(len / vel / dt);
  float total_damp = 0.0f;
  for (int n = 0; n < num_step; n++) {
    total_damp +=
        powf((static_cast<float>(n) * dt * vel) / len, 2.0f);
  }
  float alpha = static_cast<float>(0.6 / static_cast<double>(total_damp));
  float ratio = static_cast<float>(i) / static_cast<float>(num_lay);
  float mask_val = expf(-alpha * powf(ratio, 2.0f));
  return mask_val;
}

void invert2x2(float matrix[2][2]) {
  for (int k = 0; k < 2; k++) {
    float con = matrix[k][k];
    matrix[k][k] = 1.0f;
    for (int i = 0; i < 2; i++) {
      matrix[k][i] = matrix[k][i] / con;
    }
    for (int i = 0; i < 2; i++) {
      if (i != k) {
        con = matrix[i][k];
        matrix[i][k] = 0.0f;
        for (int j = 0; j < 2; j++) {
          matrix[i][j] = matrix[i][j] - matrix[k][j] * con;
        }
      }
    }
  }
}

void matmul2x2(float A[2][2], float B[2][2], float C[2][2]) {
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2; j++) {
      C[i][j] = 0.0f;
      for (int k = 0; k < 2; k++) {
        C[i][j] += A[i][k] * B[k][j];
      }
    }
  }
}

} // namespace

void Boundary::init(const Grid& gd, const BoundaryConfig& cfg, float dt,
                    int aux_ncmp) {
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

  //--- CFSPML setup ---
  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      PmlSide& ps = pml[idim][iside];
      ps.is_pml = is_sides_pml[idim][iside];
      ps.num_layers = cfg.sides[idim][iside].num_layers;
      ps.ni1 = gd.ni1;
      ps.ni2 = gd.ni2;
      ps.nk1 = gd.nk1;
      ps.nk2 = gd.nk2;
      if (idim == 0 && iside == 0) {
        ps.ni2 = ps.ni1 + ps.num_layers;
      }
      if (idim == 0 && iside == 1) {
        ps.ni1 = ps.ni2 - ps.num_layers;
      }
      if (idim == 1 && iside == 0) {
        ps.nk2 = ps.nk1 + ps.num_layers;
      }
      if (idim == 1 && iside == 1) {
        ps.nk1 = ps.nk2 - ps.num_layers;
      }
    }
  }

  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      PmlSide& ps = pml[idim][iside];
      if (ps.is_pml == 1) {
        int npoints = ps.num_layers + 1;
        ps.A.assign(npoints, 0.0f);
        ps.B.assign(npoints, 0.0f);
        ps.D.assign(npoints, 0.0f);

        float L0 = 0.0f, dh = 0.0f;
        bdry_cal_abl_len_dh(gd, ps.ni1, ps.ni2, ps.nk1, ps.nk2, idim, L0,
                            dh);
        float num_lay = static_cast<float>(npoints - 1);
        float Rpp = bdry_pml_cal_R(num_lay);
        float dmax =
            bdry_pml_cal_dmax(L0, cfg.sides[idim][iside].ref_vel, Rpp);
        float amax = cfg.sides[idim][iside].alpha_max;
        float bmax = cfg.sides[idim][iside].beta_max;

        for (int n = 0; n < npoints; n++) {
          float L = static_cast<float>(n) * dh;
          int idx;
          if (iside == 0) {
            idx = npoints - 1 - n;
          } else {
            idx = n;
          }
          ps.D[idx] = bdry_pml_cal_d(L, L0, dmax);
          ps.A[idx] = bdry_pml_cal_a(L, L0, amax);
          ps.B[idx] = bdry_pml_cal_b(L, L0, bmax);
          ps.D[idx] /= ps.B[idx];
          ps.A[idx] += ps.D[idx];
          ps.B[idx] = static_cast<float>(1.0 / static_cast<double>(ps.B[idx]));
        }
      }
    }
  }

  // Allocate auxiliary variables for all sides (matching original layout).
  for (int idim = 0; idim < 2; idim++) {
    for (int iside = 0; iside < 2; iside++) {
      PmlSide& ps = pml[idim][iside];
      int ax = (ps.ni2 - ps.ni1 + 1);
      int az = (ps.nk2 - ps.nk1 + 1);
      ps.aux_nx = ax;
      ps.aux_nz = az;
      ps.aux_siz_iz = static_cast<size_t>(ax);
      ps.aux_siz_icmp = static_cast<size_t>(ax) * static_cast<size_t>(az);
      ps.aux_ncmp = aux_ncmp;
      ps.aux_siz_ilevel = ps.aux_siz_icmp * aux_ncmp;
      for (int icmp = 0; icmp < 5; icmp++) {
        ps.aux_pos[icmp] = static_cast<size_t>(icmp) * ps.aux_siz_icmp;
      }
      ps.aux_var.assign(4 * ps.aux_siz_ilevel, 0.0f);
      ps.pre_lvl = 0;
      ps.end_lvl = 3;
    }
  }

  //--- ABLEXP setup ---
  for (int n = 0; n < 4; n++) {
    blk[n] = AblexpBlock();
  }
  ablexp_Ex.assign(nx, 1.0f);
  ablexp_Ez.assign(nz, 1.0f);

  if (is_enable_ablexp == 1) {
    const int ni1 = gd.ni1;
    const int ni2 = gd.ni2;
    const int nk1 = gd.nk1;
    const int nk2 = gd.nk2;
    const int ni = gd.ni;
    const int nk = gd.nk;

    // x1
    {
      int n = 0;
      blk[n].ni = cfg.sides[0][0].num_layers;
      blk[n].ni1 = ni1;
      blk[n].ni2 = blk[n].ni1 + blk[n].ni - 1;
      blk[n].nk = nk;
      blk[n].nk1 = nk1;
      blk[n].nk2 = blk[n].nk1 + blk[n].nk - 1;
      if (blk[n].ni > 0 && blk[n].nk > 0) {
        blk[n].enable = 1;
        float L0, dh;
        bdry_cal_abl_len_dh(gd, blk[n].ni1, blk[n].ni2, blk[n].nk1,
                            blk[n].nk2, 0, L0, dh);
        for (int i = blk[n].ni1; i <= blk[n].ni2; i++) {
          ablexp_Ex[i] = bdry_ablexp_cal_mask(
              blk[n].ni - (i - blk[n].ni1), cfg.sides[0][0].ref_vel, dt,
              blk[n].ni, dh);
        }
      }
    }
    // x2
    {
      int n = 1;
      blk[n].ni = cfg.sides[0][1].num_layers;
      blk[n].ni1 = ni2 - blk[n].ni + 1;
      blk[n].ni2 = blk[n].ni1 + blk[n].ni - 1;
      blk[n].nk = nk;
      blk[n].nk1 = nk1;
      blk[n].nk2 = blk[n].nk1 + blk[n].nk - 1;
      if (blk[n].ni > 0 && blk[n].nk > 0) {
        blk[n].enable = 1;
        float L0, dh;
        bdry_cal_abl_len_dh(gd, blk[n].ni1, blk[n].ni2, blk[n].nk1,
                            blk[n].nk2, 0, L0, dh);
        for (int i = blk[n].ni1; i <= blk[n].ni2; i++) {
          ablexp_Ex[i] = bdry_ablexp_cal_mask(
              i - blk[n].ni1 + 1, cfg.sides[0][1].ref_vel, dt, blk[n].ni, dh);
        }
      }
    }

    const int ni_x = cfg.sides[0][0].num_layers + cfg.sides[0][1].num_layers;

    // z1
    {
      int n = 2;
      blk[n].ni = ni - ni_x;
      blk[n].ni1 = ni1 + cfg.sides[0][0].num_layers;
      blk[n].ni2 = blk[n].ni1 + blk[n].ni - 1;
      blk[n].nk = cfg.sides[1][0].num_layers;
      blk[n].nk1 = nk1;
      blk[n].nk2 = blk[n].nk1 + blk[n].nk - 1;
      if (blk[n].ni > 0 && blk[n].nk > 0) {
        blk[n].enable = 1;
        float L0, dh;
        bdry_cal_abl_len_dh(gd, blk[n].ni1, blk[n].ni2, blk[n].nk1,
                            blk[n].nk2, 1, L0, dh);
        for (int k = blk[n].nk1; k <= blk[n].nk2; k++) {
          ablexp_Ez[k] = bdry_ablexp_cal_mask(
              blk[n].nk - (k - blk[n].nk1), cfg.sides[1][0].ref_vel, dt,
              blk[n].nk, dh);
        }
      }
    }
    // z2
    {
      int n = 3;
      blk[n].ni = ni - ni_x;
      blk[n].ni1 = ni1 + cfg.sides[0][0].num_layers;
      blk[n].ni2 = blk[n].ni1 + blk[n].ni - 1;
      blk[n].nk = cfg.sides[1][1].num_layers;
      blk[n].nk1 = nk2 - blk[n].nk + 1;
      blk[n].nk2 = blk[n].nk1 + blk[n].nk - 1;
      if (blk[n].ni > 0 && blk[n].nk > 0) {
        blk[n].enable = 1;
        float L0, dh;
        bdry_cal_abl_len_dh(gd, blk[n].ni1, blk[n].ni2, blk[n].nk1,
                            blk[n].nk2, 1, L0, dh);
        for (int k = blk[n].nk1; k <= blk[n].nk2; k++) {
          ablexp_Ez[k] = bdry_ablexp_cal_mask(
              k - blk[n].nk1 + 1, cfg.sides[1][1].ref_vel, dt, blk[n].nk, dh);
        }
      }
    }
  }

  //--- Free surface setup ---
  if (is_enable_free == 1) {
    vecVx2Vz.assign(static_cast<size_t>(gd.siz_iz) * 4, 0.0f);
    vecA.assign(static_cast<size_t>(gd.siz_iz) * 4, 0.0f);
  }
}

void Boundary::calc_free_matrix(const Grid& gd, const Medium& md) {
  const int ni1 = gd.ni1;
  const int ni2 = gd.ni2;
  const int nk2 = gd.nk2;
  const size_t siz_iz = gd.siz_iz;
  float A[2][2], B[2][2], AB[2][2];

  for (int i = ni1; i <= ni2; i++) {
    size_t iptr = static_cast<size_t>(i) +
                  static_cast<size_t>(nk2) * siz_iz;
    float e11 = gd.xi_x[iptr];
    float e12 = gd.xi_z[iptr];
    float e21 = gd.zeta_x[iptr];
    float e22 = gd.zeta_z[iptr];

    float sign = 1.0f;
    bool store_A = false;

    if (md.kind == MediumKind::ElasticVti) {
      float c11 = md.c11[iptr], c13 = md.c13[iptr];
      float c33 = md.c33[iptr], c55 = md.c55[iptr];
      A[0][0] = (c11 * e21) * e21 + (c55 * e22) * e22;
      A[1][0] = (c55 * e22) * e21 + (c13 * e21) * e22;
      A[0][1] = (c13 * e22) * e21 + (c55 * e21) * e22;
      A[1][1] = (c55 * e21) * e21 + (c33 * e22) * e22;
      invert2x2(A);
      B[0][0] = (c11 * e11) * e21 + (c55 * e12) * e22;
      B[1][0] = (c55 * e12) * e21 + (c13 * e11) * e22;
      B[0][1] = (c13 * e12) * e21 + (c55 * e11) * e22;
      B[1][1] = (c55 * e11) * e21 + (c33 * e12) * e22;
      matmul2x2(A, B, AB);
      sign = -1.0f;
    } else if (md.kind == MediumKind::ElasticAniso) {
      float c11 = md.c11[iptr], c13 = md.c13[iptr], c15 = md.c15[iptr];
      float c33 = md.c33[iptr], c35 = md.c35[iptr], c55 = md.c55[iptr];
      A[0][0] = (c11 * e21 + c15 * e22) * e21 + (c15 * e21 + c55 * e22) * e22;
      A[1][0] = (c15 * e21 + c55 * e22) * e21 + (c13 * e21 + c35 * e22) * e22;
      A[0][1] = (c15 * e21 + c13 * e22) * e21 + (c55 * e21 + c35 * e22) * e22;
      A[1][1] = (c55 * e21 + c35 * e22) * e21 + (c35 * e21 + c33 * e22) * e22;
      invert2x2(A);
      B[0][0] = (c11 * e11 + c15 * e12) * e21 + (c15 * e11 + c55 * e12) * e22;
      B[1][0] = (c15 * e11 + c55 * e12) * e21 + (c13 * e11 + c35 * e12) * e22;
      B[0][1] = (c15 * e11 + c13 * e12) * e21 + (c55 * e11 + c35 * e12) * e22;
      B[1][1] = (c55 * e11 + c35 * e12) * e21 + (c35 * e11 + c33 * e12) * e22;
      matmul2x2(A, B, AB);
      sign = -1.0f;
    } else {
      float lam = md.lambda[iptr];
      float miu = md.mu[iptr];
      float lam2mu = lam + 2.0f * miu;

      A[0][0] = lam2mu * e21 * e21 + miu * e22 * e22;
      A[0][1] = lam * e21 * e22 + miu * e22 * e21;
      A[1][0] = lam * e22 * e21 + miu * e21 * e22;
      A[1][1] = lam2mu * e22 * e22 + miu * e21 * e21;

      invert2x2(A);

      B[0][0] = -lam2mu * e21 * e11 - miu * e22 * e12;
      B[0][1] = -lam * e21 * e12 - miu * e22 * e11;
      B[1][0] = -lam * e22 * e11 - miu * e21 * e12;
      B[1][1] = -lam2mu * e22 * e12 - miu * e21 * e11;

      matmul2x2(A, B, AB);
      if (md.kind == MediumKind::ViscoelasticIso &&
          md.visco_kind == ViscoKind::GMB) {
        store_A = true;
      }
    }

    size_t ij = static_cast<size_t>(i) * 4;
    for (int irow = 0; irow < 2; irow++) {
      for (int jcol = 0; jcol < 2; jcol++) {
        vecVx2Vz[ij + irow * 2 + jcol] = sign * AB[irow][jcol];
        if (store_A) {
          vecA[ij + irow * 2 + jcol] = A[irow][jcol];
        }
      }
    }
  }
}

void Boundary::apply_ablexp(float* w_end, int ncmp, size_t siz_icmp) {
  const size_t siz_iz = static_cast<size_t>(nx);
  for (int ivar = 0; ivar < ncmp; ivar++) {
    float* W = w_end + static_cast<size_t>(ivar) * siz_icmp;
    for (int n = 0; n < 4; n++) {
      if (blk[n].enable == 1) {
        for (int k = blk[n].nk1; k <= blk[n].nk2; k++) {
          for (int i = blk[n].ni1; i <= blk[n].ni2; i++) {
            size_t iptr = static_cast<size_t>(k) * siz_iz +
                          static_cast<size_t>(i);
            float mask = (ablexp_Ex[i] < ablexp_Ez[k]) ? ablexp_Ex[i]
                                                       : ablexp_Ez[k];
            W[iptr] *= mask;
          }
        }
      }
    }
  }
}

} // namespace cgfd2d
