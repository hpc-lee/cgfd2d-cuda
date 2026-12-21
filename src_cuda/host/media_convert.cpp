#include "media_internal.hpp"

namespace cgfd2d {
namespace media_detail {

void para2vti(const float* var, int media_type, float& c11_2d,
              float& c33_2d, float& c55_2d, float& c13_2d, float& rho_2d) {
  if (media_type == ELASTIC_VTI_PREM) {
    float vph = var[1], vpv = var[2];
    float vsv = var[3];
    float rho = var[0], eta = var[4];
    c11_2d = vph * vph * rho;
    c33_2d = vpv * vpv * rho;
    c55_2d = vsv * vsv * rho;
    rho_2d = rho;
    c13_2d = eta * (c11_2d - 2.0 * c55_2d);
  } else if (media_type == ELASTIC_VTI_THOMSEN) {
    float rho = var[0];
    float vp0 = var[1], vs0 = var[2];
    float epsil = var[3], delta = var[4];
    float c33 = vp0 * vp0 * rho;
    float c55 = vs0 * vs0 * rho;
    rho_2d = rho;
    c33_2d = c33;
    c55_2d = c55;
    c11_2d = 2.0 * epsil * c33 + c33;
    c13_2d = static_cast<float>(
        std::sqrt(2.0 * delta * c33 * (c33 - c55) +
                  (c33 - c55) * (c33 - c55)) -
        c55);
  } else if (media_type == ELASTIC_VTI_CIJ) {
    c11_2d = var[1];
    c33_2d = var[2];
    c55_2d = var[3];
    c13_2d = var[4];
    rho_2d = var[0];
  } else {
    throw std::runtime_error("Error: Unknow VTI type");
  }
}

void matmul3(const float A[3][3], const float B[3][3], float C[3][3]) {
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      C[i][j] = 0.0f;
      for (int k = 0; k < 3; k++) {
        C[i][j] += A[i][k] * B[k][j];
      }
    }
  }
}

void BondTransform2d(float c11, float c13, float c15, float c33, float c35,
                     float c55, float theta, float& c11_tti, float& c13_tti,
                     float& c15_tti, float& c33_tti, float& c35_tti,
                     float& c55_tti) {
  float a11 = cos(theta), a13 = -sin(theta);
  float a31 = sin(theta), a33 = cos(theta);
  float R_tmp[9] = {a11 * a11, a13 * a13, 2 * a13 * a11,
                    a31 * a31, a33 * a33, 2 * a33 * a31,
                    a31 * a11, a33 * a13, a13 * a31 + a11 * a33};
  float C0_tmp[9] = {c11, c13, c15, c13, c33, c35, c15, c35, c55};
  float R[3][3], C0[3][3], RT[3][3], C1[3][3], C[3][3];
  for (int i = 0; i < 3; i++) {
    for (int j = 0; j < 3; j++) {
      R[i][j] = R_tmp[i * 3 + j];
      C0[i][j] = C0_tmp[i * 3 + j];
      RT[i][j] = R_tmp[j * 3 + i];
    }
  }
  matmul3(R, C0, C1);
  matmul3(C1, RT, C);
  c11_tti = C[0][0];
  c13_tti = C[0][1];
  c15_tti = C[0][2];
  c33_tti = C[1][1];
  c35_tti = C[1][2];
  c55_tti = C[2][2];
}

void para2tti(const float* var, int media_type, float& c11_2d, float& c13_2d,
              float& c15_2d, float& c33_2d, float& c35_2d, float& c55_2d,
              float& rho_2d) {
  if (media_type == ELASTIC_TTI_THOMSEN) {
    float rho = var[0];
    float vp0 = var[1], vs0 = var[2];
    float epsil = var[3], delta = var[4];
    float dip = var[5];
    float c33 = vp0 * vp0 * rho;
    float c55 = vs0 * vs0 * rho;
    float c11 = 2.0 * epsil * c33 + c33;
    float c13 = static_cast<float>(
        std::sqrt(2.0 * delta * c33 * (c33 - c55) +
                  (c33 - c55) * (c33 - c55)) -
        c55);
    rho_2d = rho;
    BondTransform2d(c11, c13, 0, c33, 0, c55,
                    static_cast<float>(dip * (PI_D / 180.0)), c11_2d, c13_2d,
                    c15_2d, c33_2d, c35_2d, c55_2d);
  } else if (media_type == ELASTIC_TTI_BOND) {
    float c11 = var[1];
    float c33 = var[2];
    float c55 = var[3];
    float c13 = var[4];
    float dip = var[5];
    rho_2d = var[0];
    BondTransform2d(c11, c13, 0, c33, 0, c55,
                    static_cast<float>(dip * (PI_D / 180.0)), c11_2d, c13_2d,
                    c15_2d, c33_2d, c35_2d, c55_2d);
  } else if (media_type == ELASTIC_ANISO_CIJ) {
    rho_2d = var[0];
    c11_2d = var[1];
    c13_2d = var[2];
    c15_2d = var[3];
    c33_2d = var[4];
    c35_2d = var[5];
    c55_2d = var[6];
  } else {
    throw std::runtime_error("Error: Unknow TTI type");
  }
}

// ---------------------------------------------------------------------------
// Layer/grid point evaluation
// ---------------------------------------------------------------------------


} // namespace media_detail
} // namespace cgfd2d
