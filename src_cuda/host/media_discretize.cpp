#include "medium.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace cgfd2d {

namespace {

constexpr int GRID_CART = 1;
constexpr int GRID_VMAP = 2;
constexpr int GRID_CURV = 3;
constexpr int NG_SUB = 8;

struct Point2 {
  double x = 0.0, z = 0.0;
  Point2(double x_ = 0.0, double z_ = 0.0) : x(x_), z(z_) {}
  bool operator<(const Point2& A) const { return x < A.x; }
};

using Vector2 = Point2;

struct Mesh2 {
  Point2 v[4];
  Mesh2(Point2 A, Point2 B, Point2 C, Point2 D) {
    v[0] = A;
    v[1] = B;
    v[2] = C;
    v[3] = D;
  }
};

Vector2 operator+(const Vector2& A, const Vector2& B) {
  return Vector2(A.x + B.x, A.z + B.z);
}
Vector2 operator-(const Vector2& A, const Vector2& B) {
  return Vector2(A.x - B.x, A.z - B.z);
}
Vector2 operator*(const Vector2& A, double p) {
  return Vector2(A.x * p, A.z * p);
}
Vector2 operator/(const Vector2& A, double p) {
  return Vector2(A.x / p, A.z / p);
}

inline int dcmp(double x) {
  const double EPS = 1e-10;
  if (std::fabs(x) < EPS) return 0;
  return x < 0 ? -1 : 1;
}

bool operator==(const Point2& a, const Point2& b) {
  return dcmp(a.x - b.x) == 0 && dcmp(a.z - b.z) == 0;
}

inline double Dot(const Vector2& A, const Vector2& B) {
  return A.x * B.x + A.z * B.z;
}
inline double Length(const Vector2& A) { return std::sqrt(Dot(A, A)); }
inline double Cross(const Vector2& A, const Vector2& B) {
  return A.x * B.z - A.z * B.x;
}
bool SegmentProperIntersection(const Point2& a1, const Point2& a2,
                               const Point2& b1, const Point2& b2) {
  double c1 = Cross(a2 - a1, b1 - a1);
  double c2 = Cross(a2 - a1, b2 - a1);
  double c3 = Cross(b2 - b1, a1 - b1);
  double c4 = Cross(b2 - b1, a2 - b1);
  return dcmp(c1) * dcmp(c2) < 0 && dcmp(c3) * dcmp(c4) < 0;
}
Point2 GetLineIntersection(const Point2& P, const Vector2& v,
                           const Point2& Q, const Vector2& w) {
  Vector2 u = P - Q;
  double t = Cross(w, u) / Cross(v, w);
  return P + v * t;
}
bool isPointOnSegment(const Point2& p, const Point2& a1, const Point2& a2) {
  return dcmp(Cross(a1 - p, a2 - p)) == 0 && dcmp(Dot(a1 - p, a2 - p)) < 0;
}

inline bool isEqual(float a, float b) {
  // Port of the original media_utility.cpp isEqual(): with <cmath> included
  // unqualified abs(float) resolves to ::abs(int), so the comparison is
  // effectively |a-b| < 1.0.  This tolerance is part of the reference
  // discretization behavior (interface snapping/averaging).
  return std::fabs(a - b) < 1.0f;
}

float LinearInterp(int n, const float* x, const float* v, float xq) {
  int i = static_cast<int>(std::lower_bound(x, x + n, xq) - x);
  if (i == n) return v[n - 1];
  if (i == 0) return v[i];
  if (isEqual(xq, x[i])) return v[i];
  return v[i - 1] + (v[i] - v[i - 1]) / (x[i] - x[i - 1]) *
                        (xq - x[i - 1]);
}

float LinearInterpolation(const std::vector<float>& x, const float* v,
                          float xq) {
  int n = static_cast<int>(x.size());
  int i = static_cast<int>(std::lower_bound(x.begin(), x.end(), xq) -
                           x.begin());
  if (i == n) return v[n - 1];
  if (i == 0) return v[i];
  if (isEqual(xq, x[i])) return v[i];
  return v[i - 1] + (v[i] - v[i - 1]) / (x[i] - x[i - 1]) *
                        (xq - x[i - 1]);
}

int findLastGreaterEqualIndex(float value, const std::vector<float>& x) {
  if (value > x[0]) return -1;
  float dist = FLT_MAX, newDist;
  int indx = -1;
  int n = static_cast<int>(x.size());
  for (int i = 0; i < n; i++) {
    if (x[i] == -FLT_MAX) continue;
    newDist = x[i] - value;
    if (newDist < 0) break;
    if (newDist >= 0 && newDist <= dist) {
      dist = newDist;
      indx = i;
    }
  }
  return indx;
}

int findFirstGreaterEqualIndex(float value, const std::vector<float>& x) {
  float dist = FLT_MAX, newDist;
  int idx = -1;
  int n = static_cast<int>(x.size());
  for (int i = 0; i < n; i++) {
    if (x[i] == -FLT_MAX) continue;
    newDist = x[i] - value;
    if (newDist >= 0 && newDist <= dist) {
      if (newDist <= 1e-6) return i;
      dist = newDist;
      idx = i;
    }
  }
  return idx;
}

int NumOfValues(std::vector<int> v, int NI) {
  std::vector<int> tab(NI, 0);
  int num = 0;
  for (size_t i = 0; i < v.size(); i++) {
    if (v[i] == -1) return 0;
    if (tab[v[i]] == 0) num++;
    tab[v[i]]++;
  }
  return num;
}

void GenerateHalfGrid(size_t nx, size_t nz, int grid_type, const float* Gx,
                      const float* Gz, std::vector<float>& Hx,
                      std::vector<float>& Hz) {
  size_t siz_slice = nx * nz;
  if (grid_type == GRID_CART) {
    Hx.assign(nx, 0.0f);
    Hz.assign(nz, 0.0f);
    for (size_t i = 0; i < nx - 1; i++) Hx[i] = (Gx[i + 1] + Gx[i]) / 2.0;
    Hx[nx - 1] = Gx[nx - 1];
    for (size_t i = 0; i < nz - 1; i++) Hz[i] = (Gz[i + 1] + Gz[i]) / 2.0;
    Hz[nz - 1] = Gz[nz - 1];
  } else if (grid_type == GRID_VMAP) {
    Hx.assign(nx, 0.0f);
    Hz.assign(siz_slice, 0.0f);
    for (size_t i = 0; i < nx - 1; i++) Hx[i] = (Gx[i + 1] + Gx[i]) / 2.0;
    Hx[nx - 1] = Gx[nx - 1];
    for (size_t i = 0; i < siz_slice; ++i) Hz[i] = Gz[i];
    for (size_t k = 0; k < nz - 1; k++) {
      for (size_t i = 0; i < nx - 1; i++) {
        size_t indx = i + k * nx;
        Hz[indx] = (Gz[indx] + Gz[indx + 1] + Gz[indx + nx + 1] +
                    Gz[indx + nx]) / 4.0;
      }
    }
  } else {
    Hx.assign(siz_slice, 0.0f);
    Hz.assign(siz_slice, 0.0f);
    for (size_t i = 0; i < siz_slice; i++) {
      Hx[i] = Gx[i];
      Hz[i] = Gz[i];
    }
    for (size_t k = 0; k < nz - 1; k++) {
      for (size_t i = 0; i < nx - 1; i++) {
        size_t indx = i + k * nx;
        Hx[indx] = (Gx[indx] + Gx[indx + 1] + Gx[indx + nx + 1] +
                    Gx[indx + nx]) / 4.0;
        Hz[indx] = (Gz[indx] + Gz[indx + 1] + Gz[indx + nx + 1] +
                    Gz[indx + nx]) / 4.0;
      }
    }
  }
}

Mesh2 GenerateHalfMesh(int grid_type, size_t ix, size_t iz, size_t indx,
                       size_t nx, size_t siz_slice, const std::vector<float>& Hx,
                       const std::vector<float>& Hz) {
  (void)iz;
  (void)siz_slice;
  Mesh2 M(Point2(Hx[ix - 1], Hz[ix - 1]), Point2(Hx[ix], Hz[ix - 1]),
          Point2(Hx[ix], Hz[ix]), Point2(Hx[ix - 1], Hz[ix]));
  if (grid_type == GRID_VMAP) {
    size_t indx0 = indx - 1 - nx;
    size_t indx1 = indx - nx;
    size_t indx2 = indx;
    size_t indx3 = indx - 1;
    return Mesh2(Point2(Hx[ix - 1], Hz[indx0]), Point2(Hx[ix], Hz[indx1]),
                 Point2(Hx[ix], Hz[indx2]), Point2(Hx[ix - 1], Hz[indx3]));
  } else if (grid_type == GRID_CURV) {
    size_t indx0 = indx - 1 - nx;
    size_t indx1 = indx - nx;
    size_t indx2 = indx;
    size_t indx3 = indx - 1;
    return Mesh2(Point2(Hx[indx0], Hz[indx0]), Point2(Hx[indx1], Hz[indx1]),
                 Point2(Hx[indx2], Hz[indx2]), Point2(Hx[indx3], Hz[indx3]));
  }
  return M;
}

std::vector<Point2> MeshSubdivide(const Mesh2& M) {
  int siz_line = NG_SUB + 1;
  int siz_slice = (NG_SUB + 1) * siz_line;
  std::vector<Point2> gd(siz_slice);
  for (int k = 0; k <= NG_SUB; k++) {
    for (int i = 0; i <= NG_SUB; i++) {
      int indx = i + k * siz_line;
      Point2 Lx0 = M.v[0] + (M.v[1] - M.v[0]) / NG_SUB * i;
      Point2 Lx1 = M.v[3] + (M.v[2] - M.v[3]) / NG_SUB * i;
      gd[indx] = Lx0 + (Lx1 - Lx0) / NG_SUB * k;
    }
  }
  return gd;
}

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
void eval_layer_fields(int media_type, const LayerModel& lm, const Point2& A,
                       const std::vector<float>& elevation,
                       const std::vector<int>& internum, int mi,
                       float* var) {
  const int NI = lm.NI;
  (void)NI;
  float dz = 0.0f;
  if (mi >= 0) {
    dz = static_cast<float>(static_cast<double>(elevation[mi]) - A.z);
  }
  std::vector<std::pair<int, std::string>> specs;
  switch (media_type) {
    case ONE_COMPONENT:
      specs = {{0, "var"}};
      break;
    case ACOUSTIC_ISOTROPIC:
      specs = {{0, "rho"}, {1, "vp"}};
      break;
    case ELASTIC_ISOTROPIC:
      specs = {{0, "rho"}, {1, "vp"}, {2, "vs"}};
      break;
    case ELASTIC_VTI_PREM:
      specs = {{0, "rho"}, {1, "vph"}, {2, "vpv"}, {3, "vsv"}, {4, "eta"}};
      break;
    case ELASTIC_VTI_THOMSEN:
      specs = {{0, "rho"}, {1, "vp0"}, {2, "vs0"}, {3, "epsilon"},
               {4, "delta"}};
      break;
    case ELASTIC_VTI_CIJ:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c33"}, {3, "c55"}, {4, "c13"}};
      break;
    case ELASTIC_TTI_THOMSEN:
      specs = {{0, "rho"}, {1, "vp0"}, {2, "vs0"}, {3, "epsilon"},
               {4, "delta"}, {5, "dip"}};
      break;
    case ELASTIC_TTI_BOND:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c33"}, {3, "c55"}, {4, "c13"},
               {5, "dip"}};
      break;
    case ELASTIC_ANISO_CIJ:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c13"}, {3, "c15"}, {4, "c33"},
               {5, "c35"}, {6, "c55"}};
      break;
    default:
      throw std::runtime_error("Error: Unknow media");
  }

  float ax = static_cast<float>(A.x);
  if (mi == -1) {
    int mi2 = findLastGreaterEqualIndex(elevation[0], elevation);
    int k = internum[mi2];
    const LayerInterface& itf = lm.interfaces[k];
    for (const auto& sp : specs) {
      const auto& arr = itf.get(sp.second);
      var[sp.first] = LinearInterp(itf.npoint, itf.xloc.data(), arr.data(), ax);
    }
    return;
  }
  int k = internum[mi];
  const LayerInterface& itf = lm.interfaces[k];
  for (const auto& sp : specs) {
    const auto& base = itf.get(sp.second);
    const auto& grad = itf.get(sp.second + "_grad");
    const auto& pw = itf.get(sp.second + "_pow");
    float b = LinearInterp(itf.npoint, itf.xloc.data(), base.data(), ax);
    float g = LinearInterp(itf.npoint, itf.xloc.data(), grad.data(), ax);
    float p = LinearInterp(itf.npoint, itf.xloc.data(), pw.data(), ax);
    var[sp.first] = b + pow(dz, p) * g;
  }
  if (isEqual(dz, 0.0)) {
    int fi = findFirstGreaterEqualIndex(static_cast<float>(A.z), elevation) - 1;
    if (fi >= 0) {
      int k2 = internum[fi];
      const LayerInterface& itf2 = lm.interfaces[k2];
      float dz2 = static_cast<float>(static_cast<double>(elevation[fi]) - A.z);
      for (const auto& sp : specs) {
        const auto& base = itf2.get(sp.second);
        const auto& grad = itf2.get(sp.second + "_grad");
        const auto& pw = itf2.get(sp.second + "_pow");
        float b = LinearInterp(itf2.npoint, itf2.xloc.data(), base.data(), ax);
        float g = LinearInterp(itf2.npoint, itf2.xloc.data(), grad.data(), ax);
        float p = LinearInterp(itf2.npoint, itf2.xloc.data(), pw.data(), ax);
        float top = b + pow(dz2, p) * g;
        var[sp.first] = static_cast<float>(
            (static_cast<double>(var[sp.first]) + static_cast<double>(top)) /
            2.0);
      }
    }
  }
}

int assign_layer_point(size_t ix, size_t iz, const Point2& A,
                       const LayerModel& lm, int media_type, float* var) {
  int NI = lm.NI;
  int num_out_range = 0;
  int isPointOnInter = 0;
  std::vector<float> elevation;
  std::vector<int> internum4elev;
  for (int ni = 0; ni < NI; ni++) {
    const LayerInterface& itf = lm.interfaces[ni];
    int npoint = itf.npoint;
    float MINX = itf.xloc[0];
    float MAXX = itf.xloc[npoint - 1];
    if (A.x < MINX || A.x > MAXX) {
      num_out_range++;
    } else {
      float elev = LinearInterp(npoint, itf.xloc.data(),
                                itf.elevation.data(), static_cast<float>(A.x));
      elevation.push_back(elev);
      internum4elev.push_back(ni);
    }
  }
  if (num_out_range == NI) {
    throw std::runtime_error(
        "Error: Grid(" + std::to_string(ix) + ", " + std::to_string(iz) +
        ")=(" + std::to_string(A.x) + "," + std::to_string(A.z) +
        ") is out of every interface, please check the in_lay_file and give "
        "a larger interface range in x!");
  }
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z), elevation);
  if (mi > -1 && isEqual(static_cast<float>(A.z), elevation[mi])) {
    isPointOnInter = 1;
  }
  eval_layer_fields(media_type, lm, A, elevation, internum4elev, mi, var);
  return isPointOnInter;
}

void eval_grid_fields(int media_type, const GridModel& gm, const Point2& A,
                      const std::vector<float>& xvec,
                      const std::vector<float>& elevation,
                      const std::set<int>& layer_indx, int mi, float* var) {
  int NI = gm.NI;
  int NX = gm.NX;
  float dis_r = 1.0 / 2.0;
  if (mi >= 0 && mi + 1 < NI) {
    if (std::fabs(elevation[mi + 1] - elevation[mi]) > 1e-6) {
      dis_r = static_cast<float>((A.z - elevation[mi]) /
                                 (elevation[mi + 1] - elevation[mi]));
    }
  }
  struct Spec {
    int idx;
    std::string name;
  };
  std::vector<Spec> specs;
  switch (media_type) {
    case ONE_COMPONENT:
      specs = {{0, "var"}};
      break;
    case ACOUSTIC_ISOTROPIC:
      specs = {{0, "rho"}, {1, "vp"}};
      break;
    case ELASTIC_ISOTROPIC:
      specs = {{0, "rho"}, {1, "vp"}, {2, "vs"}};
      break;
    case ELASTIC_VTI_PREM:
      specs = {{0, "rho"}, {1, "vph"}, {2, "vpv"}, {3, "vsv"}, {4, "eta"}};
      break;
    case ELASTIC_VTI_THOMSEN:
      specs = {{0, "rho"}, {1, "vp0"}, {2, "vs0"}, {3, "epsilon"},
               {4, "delta"}};
      break;
    case ELASTIC_VTI_CIJ:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c33"}, {3, "c55"}, {4, "c13"}};
      break;
    case ELASTIC_TTI_THOMSEN:
      specs = {{0, "rho"}, {1, "vp0"}, {2, "vs0"}, {3, "epsilon"},
               {4, "delta"}, {5, "dip"}};
      break;
    case ELASTIC_TTI_BOND:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c33"}, {3, "c55"}, {4, "c13"},
               {5, "dip"}};
      break;
    case ELASTIC_ANISO_CIJ:
      specs = {{0, "rho"}, {1, "c11"}, {2, "c13"}, {3, "c15"}, {4, "c33"},
               {5, "c35"}, {6, "c55"}};
      break;
    default:
      throw std::runtime_error("Error: Unknow media!");
  }
  auto interp_row = [&](int row, const std::string& name) -> float {
    const auto& arr = gm.get(name);
    return LinearInterpolation(xvec, arr.data() + row * NX,
                               static_cast<float>(A.x));
  };

  if (mi == -1) {
    int mi2 = findLastGreaterEqualIndex(elevation[0], elevation);
    for (const auto& sp : specs) {
      var[sp.idx] = interp_row(mi2, sp.name);
    }
  } else if (mi == NI - 1) {
    for (const auto& sp : specs) {
      var[sp.idx] = interp_row(mi, sp.name);
    }
  } else {
    if (mi > 0 && isEqual(elevation[mi], static_cast<float>(A.z)) &&
        layer_indx.count(mi)) {
      mi--;
      dis_r = 1.0 / 2.0;
    }
    for (const auto& sp : specs) {
      float v0 = interp_row(mi, sp.name);
      float v1 = interp_row(mi + 1, sp.name);
      var[sp.idx] = v0 + (v1 - v0) * dis_r;
    }
  }
}

int assign_grid_point(size_t ix, size_t iz, const Point2& A,
                      const GridModel& gm, int media_type,
                      const std::vector<float>& xvec,
                      const std::set<int>& layer_indx, float* var) {
  int NI = gm.NI;
  int NX = gm.NX;
  float MINX = gm.MINX;
  float DX = gm.DX;
  float MAXX = MINX + (NX - 1) * DX;
  int isPointOnInter = 0;
  if (A.x < MINX || A.x > MAXX) {
    throw std::runtime_error(
        "Error: Grid(" + std::to_string(ix) + ", " + std::to_string(iz) +
        ") = (" + std::to_string(A.x) + ", " + std::to_string(A.z) +
        ") is out of the MEDIA GRID MESH area.");
  }
  std::vector<float> elevation(NI, -FLT_MAX);
  for (int ni = 0; ni < NI; ni++) {
    const auto& arr = gm.get("elevation");
    elevation[ni] = LinearInterpolation(
        xvec, arr.data() + static_cast<size_t>(ni) * NX,
        static_cast<float>(A.x));
  }
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z), elevation);
  if (layer_indx.count(mi) &&
      isEqual(static_cast<float>(A.z), elevation[mi])) {
    isPointOnInter = 1;
  }
  eval_grid_fields(media_type, gm, A, xvec, elevation, layer_indx, mi, var);
  return isPointOnInter;
}

// ---------------------------------------------------------------------------
// Layer two-step averaging infrastructure
// ---------------------------------------------------------------------------
void MarkInterfaceNumber(int grid_type, const std::vector<float>& Hx,
                         const std::vector<float>& Hz, size_t nx, size_t nz,
                         int* MaterNum, const LayerModel& lm) {
  size_t NI = lm.NI;
  for (int k = 0; k < static_cast<int>(nz); k++) {
    for (int i = 0; i < static_cast<int>(nx); i++) {
      int indx = i + k * static_cast<int>(nx);
      int indx_x = indx, indx_z = indx;
      if (grid_type != GRID_CURV) indx_x = i;
      if (grid_type == GRID_CART) indx_z = k;
      std::vector<float> elevation;
      std::vector<int> internum4elev;
      for (int ni = 0; ni < static_cast<int>(NI); ni++) {
        const LayerInterface& itf = lm.interfaces[ni];
        int n = itf.npoint;
        if (Hx[indx_x] >= itf.xloc[0] && Hx[indx_x] <= itf.xloc[n - 1]) {
          float elev = LinearInterp(n, itf.xloc.data(), itf.elevation.data(),
                                    Hx[indx_x]);
          elevation.push_back(elev);
          internum4elev.push_back(ni);
        }
      }
      int mi = findLastGreaterEqualIndex(Hz[indx_z], elevation);
      if (mi == -1) mi = findLastGreaterEqualIndex(elevation[0], elevation);
      MaterNum[indx] = internum4elev[mi];
    }
  }
}

template <typename PointEval, typename Finalize>
void run_layer_submesh(size_t nx, size_t nz, const LayerModel& lm,
                       const float* Gridx, const float* Gridz,
                       PointEval point_eval, Finalize finalize) {
  int grid_type = GRID_CURV;
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(nx, nz, grid_type, Gridx, Gridz, Hx, Hz);
  std::vector<int> MaterNum(nx * nz, 0);
  MarkInterfaceNumber(grid_type, Hx, Hz, nx, nz, MaterNum.data(), lm);
  int NI = lm.NI;
  for (size_t k = 1; k < nz - 1; k++) {
    for (size_t i = 1; i < nx - 1; i++) {
      size_t indx = i + k * nx;
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - nx];
      v[1] = MaterNum[indx - nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, NI) > 1) {
        Mesh2 M = GenerateHalfMesh(grid_type, i, k, indx, nx, nx * nz, Hx, Hz);
        std::vector<Point2> SubGrid = MeshSubdivide(M);
        int nsg = (NG_SUB + 1) * (NG_SUB + 1);
        int num_dis = nsg;
        for (int isg = 0; isg < nsg; isg++) {
          int on = point_eval(i, k, SubGrid[isg]);
          if (on == 1) num_dis--;
        }
        finalize(i, k, indx, num_dis);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Grid averaging infrastructure
// ---------------------------------------------------------------------------
int LayerNumberAtPoint(const Point2& A, int NL, const std::vector<int>& NGz,
                       const GridModel& gm) {
  std::vector<float> elevation(NL, -FLT_MAX);
  int NX = gm.NX;
  std::vector<float> XVEC(NX);
  for (int i = 0; i < NX; i++) XVEC[i] = gm.MINX + gm.DX * i;
  int ni = 0;
  for (int nl = 0; nl < NL; nl++) {
    const auto& arr = gm.get("elevation");
    elevation[nl] = LinearInterpolation(
        XVEC, arr.data() + static_cast<size_t>(ni) * NX,
        static_cast<float>(A.x));
    ni += NGz[nl];
  }
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z), elevation);
  if (mi == -1) mi = findLastGreaterEqualIndex(elevation[0], elevation);
  return mi;
}

void MarkLayerNumber(int grid_type, const std::vector<float>& Hx,
                     const std::vector<float>& Hz, size_t nx, size_t nz,
                     int NL, const std::vector<int>& NGz, int* MaterNum,
                     const GridModel& gm) {
  size_t siz_slice = nx * nz;
  if (grid_type == GRID_CART) {
    for (size_t k = 0; k < nz; k++)
      for (size_t i = 0; i < nx; i++) {
        size_t indx = i + k * nx;
        MaterNum[indx] =
            LayerNumberAtPoint(Point2(Hx[i], Hz[k]), NL, NGz, gm);
      }
  } else if (grid_type == GRID_VMAP) {
    for (size_t k = 0; k < nz; k++)
      for (size_t i = 0; i < nx; i++) {
        size_t indx = i + k * nx;
        MaterNum[indx] =
            LayerNumberAtPoint(Point2(Hx[i], Hz[indx]), NL, NGz, gm);
      }
  } else if (grid_type == GRID_CURV) {
    for (size_t i = 0; i < siz_slice; i++) {
      MaterNum[i] =
          LayerNumberAtPoint(Point2(Hx[i], Hz[i]), NL, NGz, gm);
    }
  }
}

template <typename PointEval, typename Finalize>
void run_grid_submesh(size_t nx, size_t nz, int NL, const GridModel& gm,
                      const float* Gridx, const float* Gridz, PointEval pe,
                      Finalize fin) {
  int grid_type = GRID_CURV;
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(nx, nz, grid_type, Gridx, Gridz, Hx, Hz);
  std::vector<int> MaterNum(nx * nz, 0);
  MarkLayerNumber(grid_type, Hx, Hz, nx, nz, NL, gm.NGz, MaterNum.data(), gm);
  for (size_t k = 1; k < nz - 1; k++) {
    for (size_t i = 1; i < nx - 1; i++) {
      size_t indx = i + k * nx;
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - nx];
      v[1] = MaterNum[indx - nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, NL) > 1) {
        Mesh2 M = GenerateHalfMesh(grid_type, i, k, indx, nx, nx * nz, Hx, Hz);
        std::vector<Point2> SubGrid = MeshSubdivide(M);
        int nsg = (NG_SUB + 1) * (NG_SUB + 1);
        int num_dis = nsg;
        for (int isg = 0; isg < nsg; isg++) {
          int on = pe(i, k, SubGrid[isg]);
          if (on == 1) num_dis--;
        }
        fin(i, k, indx, num_dis);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Geometry intersections for TTI equivalent methods
// ---------------------------------------------------------------------------
const int edgeTable[16] = {0b0000, 0b1001, 0b0011, 0b1010, 0b0110, 0b0000,
                           0b0101, 0b1100, 0b1100, 0b0101, 0b0000, 0b0110,
                           0b1010, 0b0011, 0b1001, 0b0000};

void getInterfaceIntersection_layer(int npoint, const float* x, const float* z,
                                    const Point2& v1, const Point2& v2,
                                    std::set<Point2>& intersectionList) {
  for (int i = 0; i < npoint - 1; i++) {
    Point2 b1(x[i], z[i]);
    Point2 b2(x[i + 1], z[i + 1]);
    if (SegmentProperIntersection(v1, v2, b1, b2)) {
      Point2 intersectionP =
          GetLineIntersection(v1, v2 - v1, b1, b2 - b1);
      intersectionList.insert(intersectionP);
    } else {
      if (b1 == v1 || b1 == v2) {
        intersectionList.insert(b1);
      } else if (b2 == v1 || b2 == v2) {
        intersectionList.insert(b2);
      } else {
        if (isPointOnSegment(b1, v1, v2)) intersectionList.insert(b1);
        if (isPointOnSegment(b2, v1, v2)) intersectionList.insert(b2);
        if (isPointOnSegment(v1, b1, b2)) intersectionList.insert(v1);
        if (isPointOnSegment(v2, b1, b2)) intersectionList.insert(v2);
      }
    }
  }
}

void getInterfaceIntersection_grid(const std::vector<float>& x, const float* z,
                                   const Point2& v1, const Point2& v2,
                                   std::set<Point2>& intersectionList) {
  size_t npoint = x.size();
  for (int i = 0; i < static_cast<int>(npoint) - 1; i++) {
    Point2 b1(x[i], z[i]);
    Point2 b2(x[i + 1], z[i + 1]);
    if (SegmentProperIntersection(v1, v2, b1, b2)) {
      Point2 intersectionP =
          GetLineIntersection(v1, v2 - v1, b1, b2 - b1);
      intersectionList.insert(intersectionP);
    } else {
      if (b1 == v1 || b1 == v2) {
        intersectionList.insert(b1);
      } else if (b2 == v1 || b2 == v2) {
        intersectionList.insert(b2);
      } else {
        if (isPointOnSegment(b1, v1, v2)) intersectionList.insert(b1);
        if (isPointOnSegment(b2, v1, v2)) intersectionList.insert(b2);
        if (isPointOnSegment(v1, b1, b2)) intersectionList.insert(v1);
        if (isPointOnSegment(v2, b1, b2)) intersectionList.insert(v2);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Loc conversions
// ---------------------------------------------------------------------------
inline bool is_vti_format(int mt) {
  return mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
         mt == ELASTIC_VTI_CIJ;
}

inline bool is_direct_tti_format(int mt) {
  return mt == ELASTIC_TTI_THOMSEN || mt == ELASTIC_TTI_BOND ||
         mt == ELASTIC_ANISO_CIJ;
}

inline void store_iso_results(Medium& md, size_t indx, float lam, float mu,
                              float rho) {
  if (md.kind == MediumKind::ElasticAniso) {
    md.c13[indx] = lam;
    md.c55[indx] = mu;
    md.rho[indx] = rho;
  } else {
    md.lambda[indx] = lam;
    md.mu[indx] = mu;
    md.rho[indx] = rho;
  }
}

inline void convert_point_var_to_medium(Medium& md, size_t indx,
                                        const float* var, int media_type) {
  if (md.kind == MediumKind::AcousticIso) {
    float vp = var[1], rho = var[0];
    md.kappa[indx] = vp * vp * rho;
    md.rho[indx] = rho;
  } else if (md.kind == MediumKind::ElasticIso) {
    float vp = var[1], vs = var[2], rho = var[0];
    float mu = vs * vs * rho;
    float lam = vp * vp * rho - 2.0 * mu;
    md.lambda[indx] = lam;
    md.mu[indx] = mu;
    md.rho[indx] = rho;
  } else if (md.kind == MediumKind::ElasticVti ||
             (md.kind == MediumKind::ElasticAniso &&
              (media_type == ELASTIC_ISOTROPIC || is_vti_format(media_type)))) {
    if (media_type == ELASTIC_ISOTROPIC) {
      float vp = var[1], vs = var[2], rho = var[0];
      float mu = vs * vs * rho;
      float lam = vp * vp * rho - 2.0 * mu;
      store_iso_results(md, indx, lam, mu, rho);
    } else {
      float c11, c33, c55, c13, rho;
      para2vti(var, media_type, c11, c33, c55, c13, rho);
      md.c11[indx] = c11;
      md.c13[indx] = c13;
      md.c33[indx] = c33;
      md.c55[indx] = c55;
      md.rho[indx] = rho;
    }
  } else if (md.kind == MediumKind::ElasticAniso) {
    float c11, c13, c15, c33, c35, c55, rho;
    para2tti(var, media_type, c11, c13, c15, c33, c35, c55, rho);
    md.c11[indx] = c11;
    md.c13[indx] = c13;
    md.c15[indx] = c15;
    md.c33[indx] = c33;
    md.c35[indx] = c35;
    md.c55[indx] = c55;
    md.rho[indx] = rho;
  }
}

void layer_loc_medium(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  for (int k = 0; k < g.nz; k++) {
    for (int i = 0; i < g.nx; i++) {
      size_t indx = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * g.siz_iz;
      Point2 A(g.x2d[indx], g.z2d[indx]);
      float var[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      assign_layer_point(static_cast<size_t>(i), static_cast<size_t>(k), A, lm,
                         media_type, var);
      convert_point_var_to_medium(md, indx, var, media_type);
    }
  }
}

void grid_loc_medium(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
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
      assign_grid_point(static_cast<size_t>(i), static_cast<size_t>(k), A, gm,
                        media_type, xvec, layer_indx, var);
      convert_point_var_to_medium(md, indx, var, media_type);
    }
  }
}

// ---------------------------------------------------------------------------
// Layer har/ari
// ---------------------------------------------------------------------------
void layer_ac_iso_har(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_rho = 0.0f, har_kappa = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, ACOUSTIC_ISOTROPIC, var);
        if (on == 0) {
          float vp = var[1], rho = var[0];
          ari_rho += rho;
          har_kappa += (1.0 / (vp * vp * rho));
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.rho[indx] = static_cast<float>(ari_rho / (1.0 * num_dis));
        md.kappa[indx] = static_cast<float>(1.0 * num_dis / har_kappa);
        ari_rho = 0.0f;
        har_kappa = 0.0f;
      });
}

void layer_ac_iso_ari(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_rho = 0.0f, ari_kappa = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, ACOUSTIC_ISOTROPIC, var);
        if (on == 0) {
          float vp = var[1], rho = var[0];
          ari_kappa += (vp * vp * rho);
          ari_rho += rho;
        }
        return on;
      },
      [&](size_t, size_t, size_t indx, int num_dis) {
        md.rho[indx] = static_cast<float>(ari_rho / (1.0 * num_dis));
        md.kappa[indx] = static_cast<float>(ari_kappa / (1.0 * num_dis));
        ari_rho = 0.0f;
        ari_kappa = 0.0f;
      });
}

void layer_el_iso_har(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_rho = 0.0f, har_kappa = 0.0f, har_mu = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, ELASTIC_ISOTROPIC, var);
        if (on == 0) {
          float vp = var[1], vs = var[2], rho = var[0];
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
        ari_rho = static_cast<float>(ari_rho / (num_dis * 1.0));
        store_iso_results(md, indx, har_kappa - har_mu, har_mu, ari_rho);
        ari_rho = 0.0f;
        har_kappa = 0.0f;
        har_mu = 0.0f;
      });
}

void layer_el_iso_ari(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_rho = 0.0f, ari_lam = 0.0f, ari_mu = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, ELASTIC_ISOTROPIC, var);
        if (on == 0) {
          float vp = var[1], vs = var[2], rho = var[0];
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

void layer_el_vti_har(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float har_c11 = 0.0f, har_c13 = 0.0f, har_c33 = 0.0f, har_c55 = 0.0f, ari_rho = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, media_type, var);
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

void layer_el_vti_ari(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_c11 = 0.0f, ari_c13 = 0.0f, ari_c33 = 0.0f, ari_c55 = 0.0f, ari_rho = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, media_type, var);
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

void layer_el_aniso_har(Medium& md, const Grid& g, const LayerModel& lm,
                        int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float har_c11 = 0.0f, har_c13 = 0.0f, har_c15 = 0.0f, har_c33 = 0.0f,
        har_c35 = 0.0f, har_c55 = 0.0f, ari_rho = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, media_type, var);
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

void layer_el_aniso_ari(Medium& md, const Grid& g, const LayerModel& lm,
                        int media_type) {
  layer_loc_medium(md, g, lm, media_type);
  float ari_c11 = 0.0f, ari_c13 = 0.0f, ari_c15 = 0.0f, ari_c33 = 0.0f,
        ari_c35 = 0.0f, ari_c55 = 0.0f, ari_rho = 0.0f;
  run_layer_submesh(
      g.nx, g.nz, lm, g.x2d.data(), g.z2d.data(),
      [&](size_t i, size_t k, const Point2& P) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, P, lm, media_type, var);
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
// Layer TTI equivalent methods
// ---------------------------------------------------------------------------
void layer_el_iso_tti(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_el_iso_har(md, g, lm, media_type);
  for (size_t i = 0; i < g.siz_icmp; ++i) {
    md.c11[i] = md.c13[i] + 2.0 * md.c55[i];
    md.c33[i] = md.c11[i];
    md.c15[i] = 0.0f;
    md.c35[i] = 0.0f;
  }
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(g.nx, g.nz, GRID_CURV, g.x2d.data(), g.z2d.data(), Hx, Hz);
  std::vector<int> MaterNum(g.nx * g.nz, 0);
  MarkInterfaceNumber(GRID_CURV, Hx, Hz, g.nx, g.nz, MaterNum.data(), lm);
  int NI = lm.NI;
  for (size_t k = 1; k < g.nz - 1; k++) {
    for (size_t i = 1; i < g.nx - 1; i++) {
      size_t indx = i + k * g.nx;
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, NI) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = std::accumulate(v.begin(), v.end(), 0);
      int interNum = -1;
      sum = sum / 4 + 1;
      for (auto& sign : v) {
        interNum = std::max(interNum, sign);
        sign -= sum;
      }
      int cubeState = 0;
      if (v[0] < 0) cubeState |= 1;
      if (v[1] < 0) cubeState |= 2;
      if (v[2] < 0) cubeState |= 4;
      if (v[3] < 0) cubeState |= 8;
      std::set<Point2> intersectionList;
      const LayerInterface& itf = lm.interfaces[interNum];
      if (edgeTable[cubeState] & 1)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[0], M.v[1],
                                       intersectionList);
      if (edgeTable[cubeState] & 2)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[1], M.v[2],
                                       intersectionList);
      if (edgeTable[cubeState] & 4)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[2], M.v[3],
                                       intersectionList);
      if (edgeTable[cubeState] & 8)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[3], M.v[0],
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
      std::vector<Point2> SubGrid = MeshSubdivide(M);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, SubGrid[isg], lm, media_type, var);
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

void layer_el_vti_tti(Medium& md, const Grid& g, const LayerModel& lm,
                      int media_type) {
  layer_el_vti_har(md, g, lm, media_type);
  for (size_t i = 0; i < g.siz_icmp; ++i) {
    md.c15[i] = 0.0f;
    md.c35[i] = 0.0f;
  }
  std::vector<float> Hx, Hz;
  GenerateHalfGrid(g.nx, g.nz, GRID_CURV, g.x2d.data(), g.z2d.data(), Hx, Hz);
  std::vector<int> MaterNum(g.nx * g.nz, 0);
  MarkInterfaceNumber(GRID_CURV, Hx, Hz, g.nx, g.nz, MaterNum.data(), lm);
  int NI = lm.NI;
  for (size_t k = 1; k < g.nz - 1; k++) {
    for (size_t i = 1; i < g.nx - 1; i++) {
      size_t indx = i + k * g.nx;
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, NI) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = std::accumulate(v.begin(), v.end(), 0);
      int interNum = -1;
      sum = sum / 4 + 1;
      for (auto& sign : v) {
        interNum = std::max(interNum, sign);
        sign -= sum;
      }
      int cubeState = 0;
      if (v[0] < 0) cubeState |= 1;
      if (v[1] < 0) cubeState |= 2;
      if (v[2] < 0) cubeState |= 4;
      if (v[3] < 0) cubeState |= 8;
      std::set<Point2> intersectionList;
      const LayerInterface& itf = lm.interfaces[interNum];
      if (edgeTable[cubeState] & 1)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[0], M.v[1],
                                       intersectionList);
      if (edgeTable[cubeState] & 2)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[1], M.v[2],
                                       intersectionList);
      if (edgeTable[cubeState] & 4)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[2], M.v[3],
                                       intersectionList);
      if (edgeTable[cubeState] & 8)
        getInterfaceIntersection_layer(itf.npoint, itf.xloc.data(),
                                       itf.elevation.data(), M.v[3], M.v[0],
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
      std::vector<Point2> SubGrid = MeshSubdivide(M);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_layer_point(i, k, SubGrid[isg], lm, media_type, var);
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

// ---------------------------------------------------------------------------
// Grid har/ari
// ---------------------------------------------------------------------------

void grid_ac_iso_har(Medium& md, const Grid& g, const GridModel& gm,
                     int media_type) {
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
        int on = assign_grid_point(i, k, P, gm, ACOUSTIC_ISOTROPIC, xvec,
                                   layer_indx, var);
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
        int on = assign_grid_point(i, k, P, gm, ACOUSTIC_ISOTROPIC, xvec,
                                   layer_indx, var);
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
        int on = assign_grid_point(i, k, P, gm, ELASTIC_ISOTROPIC, xvec,
                                   layer_indx, var);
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
        int on = assign_grid_point(i, k, P, gm, ELASTIC_ISOTROPIC, xvec,
                                   layer_indx, var);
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
        int on = assign_grid_point(i, k, P, gm, media_type, xvec, layer_indx,
                                   var);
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
        int on = assign_grid_point(i, k, P, gm, media_type, xvec, layer_indx,
                                   var);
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
        int on = assign_grid_point(i, k, P, gm, media_type, xvec, layer_indx,
                                   var);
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
        int on = assign_grid_point(i, k, P, gm, media_type, xvec, layer_indx,
                                   var);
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
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, gm.NL) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = std::accumulate(v.begin(), v.end(), 0);
      int interNum = -1;
      sum = sum / 4 + 1;
      for (auto& sign : v) {
        interNum = std::max(interNum, sign);
        sign -= sum;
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
      std::vector<Point2> SubGrid = MeshSubdivide(M);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, SubGrid[isg], gm, ELASTIC_ISOTROPIC,
                                   xvec, layer_indx, var);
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
      std::vector<int> v(4);
      v[0] = MaterNum[indx - 1 - g.nx];
      v[1] = MaterNum[indx - g.nx];
      v[2] = MaterNum[indx];
      v[3] = MaterNum[indx - 1];
      if (NumOfValues(v, gm.NL) != 2) continue;
      Mesh2 M = GenerateHalfMesh(GRID_CURV, i, k, indx, g.nx, g.nx * g.nz, Hx,
                                 Hz);
      int sum = std::accumulate(v.begin(), v.end(), 0);
      int interNum = -1;
      sum = sum / 4 + 1;
      for (auto& sign : v) {
        interNum = std::max(interNum, sign);
        sign -= sum;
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
      std::vector<Point2> SubGrid = MeshSubdivide(M);
      int nsg = (NG_SUB + 1) * (NG_SUB + 1);
      int num_dis = nsg;
      for (int isg = 0; isg < nsg; isg++) {
        float var[8] = {0};
        int on = assign_grid_point(i, k, SubGrid[isg], gm, media_type, xvec,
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

} // namespace

void Medium::set_layer(const Grid& g, const LayerModel& lm,
                       const std::string& method) {
  int mt = lm.media_type_code;
  if (kind == MediumKind::ViscoelasticIso) {
    throw std::runtime_error(
        "viscoelastic_iso layer media input is not supported by original C");
  }
  if (kind == MediumKind::AcousticIso && mt != ACOUSTIC_ISOTROPIC) {
    throw std::runtime_error("layer media_type is not acoustic_isotropic");
  }
  if (kind == MediumKind::ElasticIso && mt != ELASTIC_ISOTROPIC) {
    throw std::runtime_error("layer media_type is not elastic_isotropic");
  }
  if (kind == MediumKind::ElasticVti &&
      !(mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
        mt == ELASTIC_VTI_CIJ)) {
    throw std::runtime_error("layer media_type is not a VTI format");
  }
  if (kind == MediumKind::ElasticAniso) {
    if (!(mt == ELASTIC_ISOTROPIC || mt == ELASTIC_VTI_PREM ||
          mt == ELASTIC_VTI_THOMSEN || mt == ELASTIC_VTI_CIJ ||
          mt == ELASTIC_TTI_THOMSEN || mt == ELASTIC_TTI_BOND ||
          mt == ELASTIC_ANISO_CIJ)) {
      throw std::runtime_error("layer media_type is not supported for aniso");
    }
  }
  if (method == "loc") {
    layer_loc_medium(*this, g, lm, mt);
  } else if (method == "har") {
    if (kind == MediumKind::AcousticIso) layer_ac_iso_har(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticIso) layer_el_iso_har(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticVti) layer_el_vti_har(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) layer_el_iso_har(*this, g, lm, mt);
      else if (is_vti_format(mt)) layer_el_vti_har(*this, g, lm, mt);
      else layer_el_aniso_har(*this, g, lm, mt);
    }
  } else if (method == "ari") {
    if (kind == MediumKind::AcousticIso) layer_ac_iso_ari(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticIso) layer_el_iso_ari(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticVti) layer_el_vti_ari(*this, g, lm, mt);
    else if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) layer_el_iso_ari(*this, g, lm, mt);
      else if (is_vti_format(mt)) layer_el_vti_ari(*this, g, lm, mt);
      else layer_el_aniso_ari(*this, g, lm, mt);
    }
  } else if (method == "tti") {
    if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) {
        layer_el_iso_tti(*this, g, lm, mt);
      } else if (mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
                 mt == ELASTIC_VTI_CIJ) {
        layer_el_vti_tti(*this, g, lm, mt);
      } else {
        // TODO in original C: direct anisotropic tti method is a no-op.
      }
    } else if (kind == MediumKind::ElasticVti) {
      // Original media_layer2model_el_vti rejects tti; but media_function
      // el_aniso uses it. Keep original rejection for elastic_vti.
      throw std::runtime_error("tti method not supported for elastic_vti");
    } else {
      throw std::runtime_error("tti method not supported for this medium");
    }
  } else {
    throw std::runtime_error("Unknown equivalent_medium_method: " + method);
  }
  if (kind == MediumKind::ElasticAniso &&
      (method == "loc" || method == "har" || method == "ari")) {
    if (mt == ELASTIC_ISOTROPIC) {
      for (int k = 0; k < g.nz; k++) {
        for (int i = 0; i < g.nx; i++) {
          size_t indx = static_cast<size_t>(i) +
                        static_cast<size_t>(k) * g.siz_iz;
          c11[indx] = c13[indx] + 2.0 * c55[indx];
          c33[indx] = c11[indx];
          c15[indx] = 0.0f;
          c35[indx] = 0.0f;
        }
      }
    } else if (is_vti_format(mt)) {
      for (size_t indx = 0; indx < g.siz_icmp; indx++) {
        c15[indx] = 0.0f;
        c35[indx] = 0.0f;
      }
    }
  }
}

void Medium::set_grid(const Grid& g, const GridModel& gm,
                      const std::string& method) {
  int mt = gm.media_type_code;
  if (kind == MediumKind::ViscoelasticIso) {
    throw std::runtime_error(
        "viscoelastic_iso grid media input is not supported by original C");
  }
  if (kind == MediumKind::AcousticIso && mt != ACOUSTIC_ISOTROPIC) {
    throw std::runtime_error("grid media_type is not acoustic_isotropic");
  }
  if (kind == MediumKind::ElasticIso && mt != ELASTIC_ISOTROPIC) {
    throw std::runtime_error("grid media_type is not elastic_isotropic");
  }
  if (kind == MediumKind::ElasticVti &&
      !(mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
        mt == ELASTIC_VTI_CIJ)) {
    throw std::runtime_error("grid media_type is not a VTI format");
  }
  if (kind == MediumKind::ElasticAniso) {
    if (!(mt == ELASTIC_ISOTROPIC || mt == ELASTIC_VTI_PREM ||
          mt == ELASTIC_VTI_THOMSEN || mt == ELASTIC_VTI_CIJ ||
          mt == ELASTIC_TTI_THOMSEN || mt == ELASTIC_TTI_BOND ||
          mt == ELASTIC_ANISO_CIJ)) {
      throw std::runtime_error("grid media_type is not supported for aniso");
    }
  }
  if (method == "loc") {
    grid_loc_medium(*this, g, gm, mt);
  } else if (method == "har") {
    if (kind == MediumKind::AcousticIso) grid_ac_iso_har(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticIso) grid_el_iso_har(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticVti) grid_el_vti_har(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) grid_el_iso_har(*this, g, gm, mt);
      else if (is_vti_format(mt)) grid_el_vti_har(*this, g, gm, mt);
      else grid_el_aniso_har(*this, g, gm, mt);
    }
  } else if (method == "ari") {
    if (kind == MediumKind::AcousticIso) grid_ac_iso_ari(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticIso) grid_el_iso_ari(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticVti) grid_el_vti_ari(*this, g, gm, mt);
    else if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) grid_el_iso_ari(*this, g, gm, mt);
      else if (is_vti_format(mt)) grid_el_vti_ari(*this, g, gm, mt);
      else grid_el_aniso_ari(*this, g, gm, mt);
    }
  } else if (method == "tti") {
    if (kind == MediumKind::ElasticAniso) {
      if (mt == ELASTIC_ISOTROPIC) {
        grid_el_iso_tti(*this, g, gm, mt);
      } else if (mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
                 mt == ELASTIC_VTI_CIJ) {
        // Original media_grid2model_el_aniso VTI branch calls el_iso_tti
        // (bug); implement the available VTI TTI routine instead.
        grid_el_vti_tti(*this, g, gm, mt);
      } else {
        // TODO in original C: direct anisotropic tti method is a no-op.
      }
    } else if (kind == MediumKind::ElasticVti) {
      throw std::runtime_error("tti method not supported for elastic_vti");
    } else {
      throw std::runtime_error("tti method not supported for this medium");
    }
  } else {
    throw std::runtime_error("Unknown equivalent_medium_method: " + method);
  }
  if (kind == MediumKind::ElasticAniso &&
      (method == "loc" || method == "har" || method == "ari")) {
    if (mt == ELASTIC_ISOTROPIC) {
      for (int k = 0; k < g.nz; k++) {
        for (int i = 0; i < g.nx; i++) {
          size_t indx = static_cast<size_t>(i) +
                        static_cast<size_t>(k) * g.siz_iz;
          c11[indx] = c13[indx] + 2.0 * c55[indx];
          c33[indx] = c11[indx];
          c15[indx] = 0.0f;
          c35[indx] = 0.0f;
        }
      }
    } else if (is_vti_format(mt)) {
      for (size_t indx = 0; indx < g.siz_icmp; indx++) {
        c15[indx] = 0.0f;
        c35[indx] = 0.0f;
      }
    }
  }
}

} // namespace cgfd2d
