#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "constants.hpp"
#include "grid.hpp"

namespace cgfd2d {

// Media-type codes matching the original media file format type constants.
enum MediaFileType {
  ONE_COMPONENT = 0,
  ACOUSTIC_ISOTROPIC = 10,
  ELASTIC_ISOTROPIC = 21,
  ELASTIC_VTI_PREM = 22,
  ELASTIC_VTI_THOMSEN = 23,
  ELASTIC_VTI_CIJ = 24,
  ELASTIC_TTI_THOMSEN = 25,
  ELASTIC_TTI_BOND = 26,
  ELASTIC_ANISO_CIJ = 27
};

enum class MediumKind : int {
  AcousticIso = 1,
  ElasticIso = 2,
  ElasticVti = 3,
  ElasticAniso = 4,
  ViscoelasticIso = 5
};

enum class ViscoKind : int { None = 0, Graves = 1, GMB = 2 };

struct LayerInterface {
  int npoint = 0;
  std::vector<float> xloc;
  std::vector<float> elevation;
  // Property arrays keyed by exact C field names (rho, rho_grad, vp, ...).
  std::unordered_map<std::string, std::vector<float>> fields;

  const std::vector<float>& get(const std::string& name) const {
    auto it = fields.find(name);
    if (it == fields.end()) {
      throw std::runtime_error("missing layer media field: " + name);
    }
    return it->second;
  }
  bool has(const std::string& name) const {
    return fields.find(name) != fields.end();
  }
};

struct LayerModel {
  int media_type_code = -1;
  int NI = 0;
  std::vector<LayerInterface> interfaces;
};

struct GridModel {
  int media_type_code = -1;
  int NL = 0;
  std::vector<int> NGz;
  int NI = 0;
  int NX = 0;
  float MINX = 0.0f;
  float DX = 0.0f;
  // Fields flattened as (NI, NX), keyed by field name (elevation, rho, vp, ...).
  std::unordered_map<std::string, std::vector<float>> fields;

  const std::vector<float>& get(const std::string& name) const {
    auto it = fields.find(name);
    if (it == fields.end()) {
      throw std::runtime_error("missing grid media field: " + name);
    }
    return it->second;
  }
  bool has(const std::string& name) const {
    return fields.find(name) != fields.end();
  }
};

struct DtEstimate {
  float dtmax = 0.0f;
  float Vp = 0.0f;
  float L = 0.0f;
  int i = 0;
  int k = 0;
};

struct Medium {
  MediumKind kind = MediumKind::ElasticIso;
  ViscoKind visco_kind = ViscoKind::None;
  int nmaxwell = 0;

  int nx = 0, nz = 0;
  int ni = 0, nk = 0;
  size_t siz_iz = 0;
  size_t siz_icmp = 0;

  // Stored for the full grid including ghosts. After run() starts, rho holds
  // slowness (1/rho), matching the original solver.
  std::vector<float> rho;
  std::vector<float> kappa;   // acoustic
  std::vector<float> lambda;  // elastic iso / visco
  std::vector<float> mu;      // elastic iso / visco
  std::vector<float> c11, c13, c15, c33, c35, c55; // vti / aniso
  std::vector<float> Qp, Qs;  // visco
  std::vector<std::vector<float>> Ylam, Ymu; // visco GMB
  std::vector<float> wl;      // visco GMB relaxation frequencies
  float visco_Qs_freq = 0.0f;
  float visco_GMB_freq = 0.0f;
  float visco_GMB_fmin = 0.0f;
  float visco_GMB_fmax = 0.0f;

  explicit Medium(const Grid& g, MediumKind kind_ = MediumKind::ElasticIso,
                  ViscoKind visco_kind_ = ViscoKind::None,
                  int nmaxwell_ = 0);

  // Code-generated media (matching md_gen_test_*)
  void set_code();
  void set_code_el_iso();
  void set_code_ac_iso();
  void set_code_el_vti();
  void set_code_el_aniso();
  void set_code_vis_iso(float visco_Qs_freq_, float fr, float fmin,
                        float fmax);
  void set_visco_Qs_freq(float f) { visco_Qs_freq = f; }

  // Import helpers
  void import_el_iso(const Grid& g, const float* rho_phys,
                     const float* lam_phys, const float* mu_phys);
  void set_component_physical(const Grid& g, const std::string& name,
                              const float* phys);

  // Layer/grid discretization (implemented in media_discretize.cpp)
  void set_layer(const Grid& g, const LayerModel& lm,
                 const std::string& method);
  void set_grid(const Grid& g, const GridModel& gm,
                const std::string& method);

  // Backwards-compatible wrappers
  void set_layer_el_iso(const Grid& g, const LayerModel& lm) {
    set_layer(g, lm, "loc");
  }
  void set_grid_el_iso(const Grid& g, const GridModel& gm) {
    set_grid(g, gm, "loc");
  }

  std::vector<std::string> component_names() const;
  bool has_component(const std::string& name) const;
  std::vector<float> export_component(const std::string& name) const;

  std::vector<float> export_rho() const;
  std::vector<float> export_lambda() const;
  std::vector<float> export_mu() const;
  std::vector<float> export_kappa() const;

  void rho_to_slow();
  void cal_gmb_coeffs(float fr, float fmin, float fmax);
  DtEstimate estimate_dtmax(const Grid& g, float CFL) const;
};

} // namespace cgfd2d
