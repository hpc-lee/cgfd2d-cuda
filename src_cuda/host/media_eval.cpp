#include "media_internal.hpp"

namespace cgfd2d {
namespace media_detail {

namespace {

const char* const* media_field_names(int media_type, int& n) {
  static const char* const k_one[] = {"var"};
  static const char* const k_acoustic[] = {"rho", "vp"};
  static const char* const k_iso[] = {"rho", "vp", "vs"};
  static const char* const k_vti_prem[] = {"rho", "vph", "vpv", "vsv", "eta"};
  static const char* const k_vti_thomsen[] = {"rho", "vp0", "vs0", "epsilon",
                                              "delta"};
  static const char* const k_vti_cij[] = {"rho", "c11", "c33", "c55", "c13"};
  static const char* const k_tti_thomsen[] = {"rho", "vp0", "vs0", "epsilon",
                                              "delta", "dip"};
  static const char* const k_tti_bond[] = {"rho", "c11", "c33", "c55", "c13",
                                           "dip"};
  static const char* const k_aniso_cij[] = {"rho", "c11", "c13", "c15",
                                            "c33", "c35", "c55"};
  switch (media_type) {
    case ONE_COMPONENT:
      n = 1;
      return k_one;
    case ACOUSTIC_ISOTROPIC:
      n = 2;
      return k_acoustic;
    case ELASTIC_ISOTROPIC:
      n = 3;
      return k_iso;
    case ELASTIC_VTI_PREM:
      n = 5;
      return k_vti_prem;
    case ELASTIC_VTI_THOMSEN:
      n = 5;
      return k_vti_thomsen;
    case ELASTIC_VTI_CIJ:
      n = 5;
      return k_vti_cij;
    case ELASTIC_TTI_THOMSEN:
      n = 6;
      return k_tti_thomsen;
    case ELASTIC_TTI_BOND:
      n = 6;
      return k_tti_bond;
    case ELASTIC_ANISO_CIJ:
      n = 7;
      return k_aniso_cij;
    default:
      n = 0;
      return nullptr;
  }
}

} // namespace

LayerFieldCache::LayerFieldCache(const LayerModel& lm, int media_type) {
  const char* const* names = media_field_names(media_type, nprop);
  if (names == nullptr) {
    throw std::runtime_error("Error: Unknow media");
  }
  slices.resize(static_cast<size_t>(lm.NI));
  for (int ni = 0; ni < lm.NI; ni++) {
    const LayerInterface& itf = lm.interfaces[ni];
    LayerFieldSlice& sl = slices[static_cast<size_t>(ni)];
    sl.xloc = itf.xloc.data();
    sl.elevation = itf.elevation.data();
    sl.npoint = itf.npoint;
    for (int p = 0; p < nprop; p++) {
      sl.base[p] = itf.get(names[p]).data();
      sl.grad[p] = itf.get(std::string(names[p]) + "_grad").data();
      sl.pow[p] = itf.get(std::string(names[p]) + "_pow").data();
    }
  }
}

GridFieldCache::GridFieldCache(const GridModel& gm, int media_type) {
  const char* const* names = media_field_names(media_type, nprop);
  if (names == nullptr) {
    throw std::runtime_error("Error: Unknow media!");
  }
  NI = gm.NI;
  NX = gm.NX;
  MINX = gm.MINX;
  DX = gm.DX;
  elevation = gm.get("elevation").data();
  for (int p = 0; p < nprop; p++) {
    field[p] = gm.get(names[p]).data();
  }
}

void eval_layer_fields(const Point2& A, const float* elevation,
                       const int* internum, int nelev, int mi,
                       float* var, const LayerFieldCache& cache) {
  float dz = 0.0f;
  if (mi >= 0) {
    dz = static_cast<float>(static_cast<double>(elevation[mi]) - A.z);
  }
  float ax = static_cast<float>(A.x);
  if (mi == -1) {
    int mi2 = findLastGreaterEqualIndex(elevation[0], elevation, nelev);
    int k = internum[mi2];
    const LayerFieldSlice& sl = cache.slices[static_cast<size_t>(k)];
    for (int p = 0; p < cache.nprop; p++) {
      var[p] = LinearInterp(sl.npoint, sl.xloc, sl.base[p], ax);
    }
    return;
  }
  int k = internum[mi];
  const LayerFieldSlice& sl = cache.slices[static_cast<size_t>(k)];
  for (int p = 0; p < cache.nprop; p++) {
    float b = LinearInterp(sl.npoint, sl.xloc, sl.base[p], ax);
    float g = LinearInterp(sl.npoint, sl.xloc, sl.grad[p], ax);
    float pw = LinearInterp(sl.npoint, sl.xloc, sl.pow[p], ax);
    var[p] = b + pow(dz, pw) * g;
  }
  if (isEqual(dz, 0.0)) {
    int fi = findFirstGreaterEqualIndex(static_cast<float>(A.z), elevation,
                                        nelev) - 1;
    if (fi >= 0) {
      int k2 = internum[fi];
      const LayerFieldSlice& sl2 = cache.slices[static_cast<size_t>(k2)];
      float dz2 = static_cast<float>(static_cast<double>(elevation[fi]) - A.z);
      for (int p = 0; p < cache.nprop; p++) {
        float b = LinearInterp(sl2.npoint, sl2.xloc, sl2.base[p], ax);
        float g = LinearInterp(sl2.npoint, sl2.xloc, sl2.grad[p], ax);
        float pw = LinearInterp(sl2.npoint, sl2.xloc, sl2.pow[p], ax);
        float top = b + pow(dz2, pw) * g;
        var[p] = static_cast<float>(
            (static_cast<double>(var[p]) + static_cast<double>(top)) / 2.0);
      }
    }
  }
}

int assign_layer_point(size_t ix, size_t iz, const Point2& A,
                       const LayerFieldCache& cache, float* var) {
  const int NI = static_cast<int>(cache.slices.size());
  int num_out_range = 0;
  int isPointOnInter = 0;
  SmallVec<float, 16> elevation;
  SmallVec<int, 16> internum4elev;
  for (int ni = 0; ni < NI; ni++) {
    const LayerFieldSlice& sl = cache.slices[static_cast<size_t>(ni)];
    int npoint = sl.npoint;
    float MINX = sl.xloc[0];
    float MAXX = sl.xloc[npoint - 1];
    if (A.x < MINX || A.x > MAXX) {
      num_out_range++;
    } else {
      float elev = LinearInterp(npoint, sl.xloc, sl.elevation,
                                static_cast<float>(A.x));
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
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z),
                                     elevation.data(), elevation.size());
  if (mi > -1 && isEqual(static_cast<float>(A.z), elevation[mi])) {
    isPointOnInter = 1;
  }
  eval_layer_fields(A, elevation.data(), internum4elev.data(),
                    elevation.size(), mi, var, cache);
  return isPointOnInter;
}

void eval_grid_fields(const Point2& A, const std::vector<float>& xvec,
                      const float* elevation, int nelev,
                      const std::set<int>& layer_indx, int mi,
                      float* var, const GridFieldCache& cache) {
  int NI = cache.NI;
  int NX = cache.NX;
  float dis_r = 1.0 / 2.0;
  if (mi >= 0 && mi + 1 < NI) {
    if (std::fabs(elevation[mi + 1] - elevation[mi]) > 1e-6) {
      dis_r = static_cast<float>((A.z - elevation[mi]) /
                                 (elevation[mi + 1] - elevation[mi]));
    }
  }
  (void)nelev;
  auto interp_row = [&](int row, int prop) -> float {
    return LinearInterpolation(
        xvec, cache.field[prop] + static_cast<size_t>(row) * NX,
        static_cast<float>(A.x));
  };

  if (mi == -1) {
    int mi2 = findLastGreaterEqualIndex(elevation[0], elevation, nelev);
    for (int p = 0; p < cache.nprop; p++) {
      var[p] = interp_row(mi2, p);
    }
  } else if (mi == NI - 1) {
    for (int p = 0; p < cache.nprop; p++) {
      var[p] = interp_row(mi, p);
    }
  } else {
    if (mi > 0 && isEqual(elevation[mi], static_cast<float>(A.z)) &&
        layer_indx.count(mi)) {
      mi--;
      dis_r = 1.0 / 2.0;
    }
    for (int p = 0; p < cache.nprop; p++) {
      float v0 = interp_row(mi, p);
      float v1 = interp_row(mi + 1, p);
      var[p] = v0 + (v1 - v0) * dis_r;
    }
  }
}

int assign_grid_point(size_t ix, size_t iz, const Point2& A,
                      const GridFieldCache& cache,
                      const std::vector<float>& xvec,
                      const std::set<int>& layer_indx, float* var) {
  int NI = cache.NI;
  int NX = cache.NX;
  float MINX = cache.MINX;
  float DX = cache.DX;
  float MAXX = MINX + (NX - 1) * DX;
  int isPointOnInter = 0;
  if (A.x < MINX || A.x > MAXX) {
    throw std::runtime_error(
        "Error: Grid(" + std::to_string(ix) + ", " + std::to_string(iz) +
        ") = (" + std::to_string(A.x) + ", " + std::to_string(A.z) +
        ") is out of the MEDIA GRID MESH area.");
  }
  SmallVec<float, 16> elevation;
  elevation.assign(NI, -FLT_MAX);
  for (int ni = 0; ni < NI; ni++) {
    elevation[ni] = LinearInterpolation(
        xvec, cache.elevation + static_cast<size_t>(ni) * NX,
        static_cast<float>(A.x));
  }
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z),
                                     elevation.data(), NI);
  if (layer_indx.count(mi) &&
      isEqual(static_cast<float>(A.z), elevation[mi])) {
    isPointOnInter = 1;
  }
  eval_grid_fields(A, xvec, elevation.data(), NI, layer_indx, mi, var,
                   cache);
  return isPointOnInter;
}

// ---------------------------------------------------------------------------
// Layer two-step averaging infrastructure
// ---------------------------------------------------------------------------
void MarkInterfaceNumber(int grid_type, const std::vector<float>& Hx,
                         const std::vector<float>& Hz, size_t nx, size_t nz,
                         int* MaterNum, const LayerModel& lm) {
  size_t NI = lm.NI;
  std::vector<const float*> xloc_ptrs(NI);
  std::vector<const float*> elev_ptrs(NI);
  std::vector<int> npoints(NI);
  for (size_t ni = 0; ni < NI; ni++) {
    const LayerInterface& itf = lm.interfaces[ni];
    xloc_ptrs[ni] = itf.xloc.data();
    elev_ptrs[ni] = itf.elevation.data();
    npoints[ni] = itf.npoint;
  }
  SmallVec<float, 16> elevation;
  SmallVec<int, 16> internum4elev;
  for (int k = 0; k < static_cast<int>(nz); k++) {
    for (int i = 0; i < static_cast<int>(nx); i++) {
      int indx = i + k * static_cast<int>(nx);
      int indx_x = indx, indx_z = indx;
      if (grid_type != GRID_CURV) indx_x = i;
      if (grid_type == GRID_CART) indx_z = k;
      elevation.clear();
      internum4elev.clear();
      for (size_t ni = 0; ni < NI; ni++) {
        int n = npoints[ni];
        const float* xl = xloc_ptrs[ni];
        if (Hx[indx_x] >= xl[0] && Hx[indx_x] <= xl[n - 1]) {
          float elev = LinearInterp(n, xl, elev_ptrs[ni], Hx[indx_x]);
          elevation.push_back(elev);
          internum4elev.push_back(static_cast<int>(ni));
        }
      }
      int mi = findLastGreaterEqualIndex(Hz[indx_z], elevation.data(),
                                         elevation.size());
      if (mi == -1) {
        mi = findLastGreaterEqualIndex(elevation[0], elevation.data(),
                                       elevation.size());
      }
      MaterNum[indx] = internum4elev[mi];
    }
  }
}

// ---------------------------------------------------------------------------
// Grid averaging infrastructure
// ---------------------------------------------------------------------------
namespace {

int layer_number_at_point_impl(const Point2& A, int NL,
                               const std::vector<int>& NGz, int NX,
                               const std::vector<float>& xvec,
                               const float* elev_arr) {
  SmallVec<float, 16> elevation;
  elevation.assign(NL, -FLT_MAX);
  int ni = 0;
  for (int nl = 0; nl < NL; nl++) {
    elevation[nl] = LinearInterpolation(
        xvec, elev_arr + static_cast<size_t>(ni) * NX,
        static_cast<float>(A.x));
    ni += NGz[nl];
  }
  int mi = findLastGreaterEqualIndex(static_cast<float>(A.z),
                                     elevation.data(), NL);
  if (mi == -1) {
    mi = findLastGreaterEqualIndex(elevation[0], elevation.data(), NL);
  }
  return mi;
}

} // namespace

int LayerNumberAtPoint(const Point2& A, int NL, const std::vector<int>& NGz,
                       const GridModel& gm) {
  int NX = gm.NX;
  std::vector<float> XVEC(NX);
  for (int i = 0; i < NX; i++) XVEC[i] = gm.MINX + gm.DX * i;
  const auto& arr = gm.get("elevation");
  return layer_number_at_point_impl(A, NL, NGz, NX, XVEC, arr.data());
}

void MarkLayerNumber(int grid_type, const std::vector<float>& Hx,
                     const std::vector<float>& Hz, size_t nx, size_t nz,
                     int NL, const std::vector<int>& NGz, int* MaterNum,
                     const GridModel& gm) {
  int NX = gm.NX;
  std::vector<float> XVEC(NX);
  for (int i = 0; i < NX; i++) XVEC[i] = gm.MINX + gm.DX * i;
  const float* elev_arr = gm.get("elevation").data();
  size_t siz_slice = nx * nz;
  if (grid_type == GRID_CART) {
    for (size_t k = 0; k < nz; k++)
      for (size_t i = 0; i < nx; i++) {
        size_t indx = i + k * nx;
        MaterNum[indx] = layer_number_at_point_impl(
            Point2(Hx[i], Hz[k]), NL, NGz, NX, XVEC, elev_arr);
      }
  } else if (grid_type == GRID_VMAP) {
    for (size_t k = 0; k < nz; k++)
      for (size_t i = 0; i < nx; i++) {
        size_t indx = i + k * nx;
        MaterNum[indx] = layer_number_at_point_impl(
            Point2(Hx[i], Hz[indx]), NL, NGz, NX, XVEC, elev_arr);
      }
  } else if (grid_type == GRID_CURV) {
    for (size_t i = 0; i < siz_slice; i++) {
      MaterNum[i] = layer_number_at_point_impl(
          Point2(Hx[i], Hz[i]), NL, NGz, NX, XVEC, elev_arr);
    }
  }
}

// ---------------------------------------------------------------------------
// Geometry intersections for TTI equivalent methods
// ---------------------------------------------------------------------------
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
bool is_vti_format(int mt) {
  return mt == ELASTIC_VTI_PREM || mt == ELASTIC_VTI_THOMSEN ||
         mt == ELASTIC_VTI_CIJ;
}

bool is_direct_tti_format(int mt) {
  return mt == ELASTIC_TTI_THOMSEN || mt == ELASTIC_TTI_BOND ||
         mt == ELASTIC_ANISO_CIJ;
}

void store_iso_results(Medium& md, size_t indx, float lam, float mu,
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

void convert_point_var_to_medium(Medium& md, size_t indx,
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


} // namespace media_detail
} // namespace cgfd2d
