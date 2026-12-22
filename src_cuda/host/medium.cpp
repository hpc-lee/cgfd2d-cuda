#include "medium.hpp"

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace cgfd2d {

namespace {

std::vector<float> export_medium_physical(const std::vector<float>& v, int nx,
                                          int nz, size_t siz_iz) {
  int ni = nx - 6;
  int nk = nz - 6;
  std::vector<float> out(static_cast<size_t>(ni) * static_cast<size_t>(nk));
  if (v.empty()) return out;
  for (int k = 3; k <= nz - 4; k++) {
    for (int i = 3; i <= nx - 4; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      size_t iptr1 = static_cast<size_t>(i - 3) +
                     static_cast<size_t>(ni) * static_cast<size_t>(k - 3);
      out[iptr1] = v[iptr];
    }
  }
  return out;
}

void copy_physical_and_symmetrize(const Grid& g, std::vector<float>& dst,
                                  const float* src) {
  dst.assign(g.siz_icmp, 0.0f);
  for (int k = g.nk1; k <= g.nk2; k++) {
    for (int i = g.ni1; i <= g.ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * g.siz_iz;
      size_t iptr1 = static_cast<size_t>(i - 3) +
                     static_cast<size_t>(g.ni) * static_cast<size_t>(k - 3);
      dst[iptr] = src[iptr1];
    }
  }
  g.geometric_symmetry(dst);
}

} // namespace

Medium::Medium(const Grid& g, MediumKind kind_, ViscoKind visco_kind_,
               int nmaxwell_)
    : kind(kind_),
      visco_kind(visco_kind_),
      nmaxwell(nmaxwell_),
      nx(g.nx),
      nz(g.nz),
      ni(g.ni),
      nk(g.nk),
      siz_iz(g.siz_iz),
      siz_icmp(g.siz_icmp) {
  rho.assign(siz_icmp, 0.0f);
  if (kind == MediumKind::AcousticIso) {
    kappa.assign(siz_icmp, 0.0f);
  } else if (kind == MediumKind::ElasticIso) {
    lambda.assign(siz_icmp, 0.0f);
    mu.assign(siz_icmp, 0.0f);
  } else if (kind == MediumKind::ElasticVti) {
    c11.assign(siz_icmp, 0.0f);
    c13.assign(siz_icmp, 0.0f);
    c33.assign(siz_icmp, 0.0f);
    c55.assign(siz_icmp, 0.0f);
  } else if (kind == MediumKind::ElasticAniso) {
    c11.assign(siz_icmp, 0.0f);
    c13.assign(siz_icmp, 0.0f);
    c15.assign(siz_icmp, 0.0f);
    c33.assign(siz_icmp, 0.0f);
    c35.assign(siz_icmp, 0.0f);
    c55.assign(siz_icmp, 0.0f);
  } else if (kind == MediumKind::ViscoelasticIso) {
    lambda.assign(siz_icmp, 0.0f);
    mu.assign(siz_icmp, 0.0f);
    Qs.assign(siz_icmp, 0.0f);
    if (visco_kind == ViscoKind::GMB) {
      if (nmaxwell <= 0) {
        throw std::runtime_error("GMB viscoelastic medium requires nmaxwell > 0");
      }
      Qp.assign(siz_icmp, 0.0f);
      Ylam.assign(nmaxwell, std::vector<float>(siz_icmp, 0.0f));
      Ymu.assign(nmaxwell, std::vector<float>(siz_icmp, 0.0f));
      wl.assign(nmaxwell, 0.0f);
    }
  }
}

std::vector<std::string> Medium::component_names() const {
  std::vector<std::string> names;
  names.push_back("rho");
  if (kind == MediumKind::AcousticIso) {
    names.push_back("kappa");
  } else if (kind == MediumKind::ElasticIso) {
    names.push_back("lambda");
    names.push_back("mu");
  } else if (kind == MediumKind::ElasticVti) {
    names.push_back("c11");
    names.push_back("c13");
    names.push_back("c33");
    names.push_back("c55");
  } else if (kind == MediumKind::ElasticAniso) {
    names.push_back("c11");
    names.push_back("c13");
    names.push_back("c15");
    names.push_back("c33");
    names.push_back("c35");
    names.push_back("c55");
  } else if (kind == MediumKind::ViscoelasticIso) {
    names.push_back("lambda");
    names.push_back("mu");
    if (visco_kind == ViscoKind::GMB) {
      names.push_back("Qp");
      names.push_back("Qs");
      for (int n = 0; n < nmaxwell; n++) {
        names.push_back("Ylam" + std::to_string(n + 1));
        names.push_back("Ymu" + std::to_string(n + 1));
      }
    } else {
      names.push_back("Qs");
    }
  }
  return names;
}

bool Medium::has_component(const std::string& name) const {
  for (const auto& nm : component_names()) {
    if (nm == name) return true;
  }
  return false;
}

std::vector<float> Medium::export_component(const std::string& name) const {
  const std::vector<float>* v = nullptr;
  if (name == "rho") v = &rho;
  else if (name == "kappa") v = &kappa;
  else if (name == "lambda") v = &lambda;
  else if (name == "mu") v = &mu;
  else if (name == "c11") v = &c11;
  else if (name == "c13") v = &c13;
  else if (name == "c15") v = &c15;
  else if (name == "c33") v = &c33;
  else if (name == "c35") v = &c35;
  else if (name == "c55") v = &c55;
  else if (name == "Qp") v = &Qp;
  else if (name == "Qs") v = &Qs;
  else if (name.rfind("Ylam", 0) == 0 || name.rfind("Ymu", 0) == 0) {
    bool is_lam = name.rfind("Ylam", 0) == 0;
    int idx = std::stoi(name.substr(is_lam ? 4 : 3)) - 1;
    if (idx >= 0 && idx < nmaxwell) {
      v = is_lam ? &Ylam[idx] : &Ymu[idx];
    }
  }
  if (v == nullptr) {
    throw std::runtime_error("unknown medium component: " + name);
  }
  return export_medium_physical(*v, nx, nz, siz_iz);
}

std::vector<float> Medium::raw_component(const std::string& name) const {
  const std::vector<float>* v = nullptr;
  if (name == "rho") v = &rho;
  else if (name == "kappa") v = &kappa;
  else if (name == "lambda") v = &lambda;
  else if (name == "mu") v = &mu;
  else if (name == "c11") v = &c11;
  else if (name == "c13") v = &c13;
  else if (name == "c15") v = &c15;
  else if (name == "c33") v = &c33;
  else if (name == "c35") v = &c35;
  else if (name == "c55") v = &c55;
  else if (name == "Qp") v = &Qp;
  else if (name == "Qs") v = &Qs;
  else if (name.rfind("Ylam", 0) == 0 || name.rfind("Ymu", 0) == 0) {
    bool is_lam = name.rfind("Ylam", 0) == 0;
    int idx = std::stoi(name.substr(is_lam ? 4 : 3)) - 1;
    if (idx >= 0 && idx < nmaxwell) {
      v = is_lam ? &Ylam[idx] : &Ymu[idx];
    }
  }
  if (v == nullptr) {
    throw std::runtime_error("unknown medium component: " + name);
  }
  return *v;
}

std::vector<float> Medium::export_rho() const {
  return export_medium_physical(rho, nx, nz, siz_iz);
}
std::vector<float> Medium::export_lambda() const {
  return export_medium_physical(lambda, nx, nz, siz_iz);
}
std::vector<float> Medium::export_mu() const {
  return export_medium_physical(mu, nx, nz, siz_iz);
}
std::vector<float> Medium::export_kappa() const {
  return export_medium_physical(kappa, nx, nz, siz_iz);
}

void Medium::set_component_physical(const Grid& g, const std::string& name,
                                    const float* phys) {
  if (!has_component(name)) {
    throw std::runtime_error("medium component not present: " + name);
  }
  if (name == "rho") copy_physical_and_symmetrize(g, rho, phys);
  else if (name == "kappa") copy_physical_and_symmetrize(g, kappa, phys);
  else if (name == "lambda") copy_physical_and_symmetrize(g, lambda, phys);
  else if (name == "mu") copy_physical_and_symmetrize(g, mu, phys);
  else if (name == "c11") copy_physical_and_symmetrize(g, c11, phys);
  else if (name == "c13") copy_physical_and_symmetrize(g, c13, phys);
  else if (name == "c15") copy_physical_and_symmetrize(g, c15, phys);
  else if (name == "c33") copy_physical_and_symmetrize(g, c33, phys);
  else if (name == "c35") copy_physical_and_symmetrize(g, c35, phys);
  else if (name == "c55") copy_physical_and_symmetrize(g, c55, phys);
  else if (name == "Qp") copy_physical_and_symmetrize(g, Qp, phys);
  else if (name == "Qs") copy_physical_and_symmetrize(g, Qs, phys);
  else {
    bool is_lam = name.rfind("Ylam", 0) == 0;
    int idx = std::stoi(name.substr(is_lam ? 4 : 3)) - 1;
    if (is_lam) {
      copy_physical_and_symmetrize(g, Ylam[idx], phys);
    } else {
      copy_physical_and_symmetrize(g, Ymu[idx], phys);
    }
  }
}

void Medium::set_component_full_grid(const std::string& name,
                                     const float* full) {
  if (!has_component(name)) {
    throw std::runtime_error("medium component not present: " + name);
  }
  std::vector<float>* dst = nullptr;
  if (name == "rho") dst = &rho;
  else if (name == "kappa") dst = &kappa;
  else if (name == "lambda") dst = &lambda;
  else if (name == "mu") dst = &mu;
  else if (name == "c11") dst = &c11;
  else if (name == "c13") dst = &c13;
  else if (name == "c15") dst = &c15;
  else if (name == "c33") dst = &c33;
  else if (name == "c35") dst = &c35;
  else if (name == "c55") dst = &c55;
  else if (name == "Qp") dst = &Qp;
  else if (name == "Qs") dst = &Qs;
  else {
    bool is_lam = name.rfind("Ylam", 0) == 0;
    int idx = std::stoi(name.substr(is_lam ? 4 : 3)) - 1;
    if (idx >= 0 && idx < nmaxwell) {
      dst = is_lam ? &Ylam[idx] : &Ymu[idx];
    }
  }
  if (dst == nullptr) {
    throw std::runtime_error("medium component not present: " + name);
  }
  if (dst->size() != siz_icmp) {
    dst->assign(siz_icmp, 0.0f);
  }
  if (siz_icmp > 0) {
    if (full == nullptr) {
      throw std::runtime_error("imported medium component is null: " + name);
    }
    for (size_t i = 0; i < siz_icmp; i++) {
      (*dst)[i] = full[i];
    }
  }
}

void Medium::import_el_iso(const Grid& g, const float* rho_phys,
                           const float* lam_phys, const float* mu_phys) {
  set_component_physical(g, "rho", rho_phys);
  set_component_physical(g, "lambda", lam_phys);
  set_component_physical(g, "mu", mu_phys);
}

void Medium::set_code_ac_iso() {
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float Vp = 3000.0;
      float rho_l = 1500.0;
      float kappa_l = Vp * Vp * rho_l;
      kappa[iptr] = kappa_l;
      rho[iptr] = rho_l;
    }
  }
}

void Medium::set_code_el_iso() {
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float Vp = 3000.0;
      float Vs = 2000.0;
      float rho_l = 1500.0;
      float mu_l = Vs * Vs * rho_l;
      float lam_l = Vp * Vp * rho_l - 2.0 * mu_l;
      lambda[iptr] = lam_l;
      mu[iptr] = mu_l;
      rho[iptr] = rho_l;
    }
  }
}

void Medium::set_code_el_vti() {
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float rho_l = 1500.0;
      rho[iptr] = rho_l;
      c11[iptr] = static_cast<float>(25.2 * 1e9);
      c13[iptr] = static_cast<float>(10.9620 * 1e9);
      c33[iptr] = static_cast<float>(18.0 * 1e9);
      c55[iptr] = static_cast<float>(5.12 * 1e9);
    }
  }
}

void Medium::set_code_el_aniso() {
  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float rho_l = 1500.0;
      rho[iptr] = rho_l;
      c11[iptr] = static_cast<float>(25.2 * 1e9);
      c13[iptr] = static_cast<float>(10.9620 * 1e9);
      c15[iptr] = 0.0f;
      c33[iptr] = static_cast<float>(18.0 * 1e9);
      c35[iptr] = 0.0f;
      c55[iptr] = static_cast<float>(5.12 * 1e9);
    }
  }
}

void Medium::set_code_vis_iso(float Qs_freq, float fr, float fmin, float fmax) {
  visco_Qs_freq = Qs_freq;
  if (visco_kind == ViscoKind::GMB) {
    for (int k = 0; k < nz; k++) {
      for (int i = 0; i < nx; i++) {
        size_t iptr = static_cast<size_t>(i) +
                      static_cast<size_t>(k) * siz_iz;
        float Vp = 3000.0;
        float Vs = 2000.0;
        float rho_l = 1500.0;
        float mu_l = Vs * Vs * rho_l;
        float lam_l = Vp * Vp * rho_l - 2.0 * mu_l;
        lambda[iptr] = lam_l;
        mu[iptr] = mu_l;
        rho[iptr] = rho_l;
        Qs[iptr] = 40.0f;
        Qp[iptr] = 80.0f;
      }
    }
    (void)fr;
    (void)fmin;
    (void)fmax;
  } else {
    // Graves Qs: elastic isotropic background with Qs = 20 (md_gen_test_Qs)
    for (int k = 0; k < nz; k++) {
      for (int i = 0; i < nx; i++) {
        size_t iptr = static_cast<size_t>(i) +
                      static_cast<size_t>(k) * siz_iz;
        float Vp = 3000.0;
        float Vs = 2000.0;
        float rho_l = 1500.0;
        float mu_l = Vs * Vs * rho_l;
        float lam_l = Vp * Vp * rho_l - 2.0 * mu_l;
        lambda[iptr] = lam_l;
        mu[iptr] = mu_l;
        rho[iptr] = rho_l;
        Qs[iptr] = 20.0f;
      }
    }
  }
}

void Medium::set_code() {
  switch (kind) {
    case MediumKind::AcousticIso:
      set_code_ac_iso();
      break;
    case MediumKind::ElasticIso:
      set_code_el_iso();
      break;
    case MediumKind::ElasticVti:
      set_code_el_vti();
      break;
    case MediumKind::ElasticAniso:
      set_code_el_aniso();
      break;
    case MediumKind::ViscoelasticIso:
      set_code_vis_iso(visco_Qs_freq, visco_GMB_freq, visco_GMB_fmin,
                       visco_GMB_fmax);
      break;
  }
}

void Medium::rho_to_slow() {
  for (size_t iptr = 0; iptr < siz_icmp; iptr++) {
    if (rho[iptr] > 1e-10f) {
      rho[iptr] = static_cast<float>(1.0 / rho[iptr]);
    } else {
      rho[iptr] = 0.0f;
    }
  }
}

// ---------------------------------------------------------------------------
// GMB coefficient fitting (md_vis_GMB_cal_Y / md_visco_LS / mat_inv)
// ---------------------------------------------------------------------------
namespace {

constexpr int VISCO_LS_MAXSIZE = 20;

void visco_LS_mat_inv(float matrix[][VISCO_LS_MAXSIZE],
                      float inverse[][VISCO_LS_MAXSIZE], int n) {
  float tmp;
  int j = 0;
  for (int k = 0; k < n; k++) {
    if (matrix[k][k] == 0) {
      for (int jj = k + 1; jj < n; jj++) {
        j = jj;
        if (matrix[j][k] != 0) break;
      }
      if (j == n) {
        throw std::runtime_error(
            "Error: Matrix is not inversible(Cal of visco coef)");
      }
      for (int i = 0; i < n; i++) {
        tmp = matrix[k][i];
        matrix[k][i] = matrix[j][i];
        matrix[j][i] = tmp;
        tmp = inverse[k][i];
        inverse[k][i] = inverse[j][i];
        inverse[j][i] = tmp;
      }
    }
    tmp = matrix[k][k];
    for (int j2 = 0; j2 < n; j2++) {
      matrix[k][j2] = matrix[k][j2] / tmp;
      inverse[k][j2] = inverse[k][j2] / tmp;
    }
    for (int i = 0; i < n; i++) {
      tmp = matrix[i][k];
      for (j = 0; j < n; j++) {
        if (i == k) break;
        matrix[i][j] = matrix[i][j] - matrix[k][j] * tmp;
        inverse[i][j] = inverse[i][j] - inverse[k][j] * tmp;
      }
    }
  }
}

void visco_LS(std::vector<std::vector<float>>& input,
              std::vector<float>& output, float d, int m, int n) {
  float trans[VISCO_LS_MAXSIZE][VISCO_LS_MAXSIZE];
  float multi[VISCO_LS_MAXSIZE][VISCO_LS_MAXSIZE];
  float inver[VISCO_LS_MAXSIZE][VISCO_LS_MAXSIZE];

  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      inver[i][j] = (i == j) ? 1.0f : 0.0f;
    }
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      trans[i][j] = input[j][i];
    }
  }
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < n; j++) {
      multi[i][j] = 0.0f;
      for (int k = 0; k < m; k++) {
        multi[i][j] = multi[i][j] + trans[i][k] * input[k][j];
      }
    }
  }
  visco_LS_mat_inv(multi, inver, n);
  for (int i = 0; i < n; i++) {
    for (int j = 0; j < m; j++) {
      multi[i][j] = 0.0f;
      for (int k = 0; k < n; k++) {
        multi[i][j] = multi[i][j] + inver[i][k] * trans[k][j];
      }
    }
  }
  for (int i = 0; i < n; i++) {
    float sum = 0.0f;
    for (int j = 0; j < m; j++) {
      sum = sum + multi[i][j] * d;
    }
    output[i] = sum;
  }
}

} // namespace

void Medium::cal_gmb_coeffs(float freq, float fmin, float fmax) {
  visco_GMB_freq = freq;
  visco_GMB_fmin = fmin;
  visco_GMB_fmax = fmax;
  int kmax = 2 * nmaxwell - 1;
  float wr = static_cast<float>(2 * PI_D * visco_GMB_freq);
  float wmin = static_cast<float>(2 * PI_D * visco_GMB_fmin);
  float wmax = static_cast<float>(2 * PI_D * visco_GMB_fmax);
  float wratio = wmax / wmin;

  std::vector<float> wk(kmax, 0.0f);
  std::vector<float> YP(nmaxwell, 0.0f);
  std::vector<float> YS(nmaxwell, 0.0f);
  std::vector<std::vector<float>> GP(kmax,
                                     std::vector<float>(nmaxwell, 0.0f));
  std::vector<std::vector<float>> GS(kmax,
                                     std::vector<float>(nmaxwell, 0.0f));
  for (int k = 0; k < kmax; k++) {
    float expo = static_cast<float>(k) / static_cast<float>(kmax - 1);
    wk[k] = static_cast<float>(static_cast<double>(wmin) *
                               std::pow(static_cast<double>(wratio),
                                        static_cast<double>(expo)));
  }
  for (int n = 0; n < nmaxwell; n++) {
    wl[n] = wk[2 * n];
  }

  for (int k = 0; k < nz; k++) {
    for (int i = 0; i < nx; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * siz_iz;
      float QP1 = static_cast<float>(1.0 / static_cast<double>(Qp[iptr]));
      float QS1 = static_cast<float>(1.0 / static_cast<double>(Qs[iptr]));
      float lam = lambda[iptr];
      float muu = mu[iptr];
      for (int m = 0; m < kmax; m++) {
        for (int n = 0; n < nmaxwell; n++) {
          float prod_f = wl[n] * wk[m];
          double wl2 = std::pow(static_cast<double>(wl[n]), 2.0);
          double wk2 = std::pow(static_cast<double>(wk[m]), 2.0);
          double den = wl2 + wk2;
          GP[m][n] = static_cast<float>(
              (static_cast<double>(prod_f) + wl2 * static_cast<double>(QP1)) /
              den);
          GS[m][n] = static_cast<float>(
              (static_cast<double>(prod_f) + wl2 * static_cast<double>(QS1)) /
              den);
        }
      }

      visco_LS(GP, YP, QP1, kmax, nmaxwell);
      visco_LS(GS, YS, QS1, kmax, nmaxwell);

      // P
      float theta1 = 0.0f, theta2 = 0.0f, thetatmp = 0.0f;
      for (int n = 0; n < nmaxwell; n++) {
        float ratio = wr / wl[n];
        thetatmp = static_cast<float>(
            static_cast<double>(thetatmp) +
            static_cast<double>(YP[n]) /
                (1.0 + std::pow(static_cast<double>(ratio), 2.0)));
      }
      theta1 = 1 - thetatmp;
      thetatmp = 0.0f;
      for (int n = 0; n < nmaxwell; n++) {
        float ratio = wr / wl[n];
        float prod_f = YP[n] * wr / wl[n];
        thetatmp = static_cast<float>(
            static_cast<double>(thetatmp) +
            static_cast<double>(prod_f) /
                (1.0 + std::pow(static_cast<double>(ratio), 2.0)));
      }
      theta2 = thetatmp;
      float R = static_cast<float>(std::sqrt(
          std::pow(static_cast<double>(theta1), 2.0) +
          std::pow(static_cast<double>(theta2), 2.0)));
      float num_k = (lam + 2 * muu) * (R + theta1);
      float kappa_l = static_cast<float>(
          static_cast<double>(num_k) /
          (2.0 * std::pow(static_cast<double>(R), 2.0)));

      // S
      theta1 = 0.0f;
      theta2 = 0.0f;
      thetatmp = 0.0f;
      for (int n = 0; n < nmaxwell; n++) {
        float ratio = wr / wl[n];
        thetatmp = static_cast<float>(
            static_cast<double>(thetatmp) +
            static_cast<double>(YS[n]) /
                (1.0 + std::pow(static_cast<double>(ratio), 2.0)));
      }
      theta1 = 1 - thetatmp;
      thetatmp = 0.0f;
      for (int n = 0; n < nmaxwell; n++) {
        float ratio = wr / wl[n];
        float prod_f = YS[n] * wr / wl[n];
        thetatmp = static_cast<float>(
            static_cast<double>(thetatmp) +
            static_cast<double>(prod_f) /
                (1.0 + std::pow(static_cast<double>(ratio), 2.0)));
      }
      theta2 = thetatmp;
      R = static_cast<float>(std::sqrt(
          std::pow(static_cast<double>(theta1), 2.0) +
          std::pow(static_cast<double>(theta2), 2.0)));
      float num_m = muu * (R + theta1);
      float muunrelax = static_cast<float>(
          static_cast<double>(num_m) /
          (2.0 * std::pow(static_cast<double>(R), 2.0)));

      mu[iptr] = muunrelax;
      lambda[iptr] = kappa_l - 2 * muunrelax;
      for (int n = 0; n < nmaxwell; n++) {
        float ratio_coef = 2 * mu[iptr] / lambda[iptr];
        Ylam[n][iptr] = (1 + ratio_coef) * YP[n] - ratio_coef * YS[n];
        Ymu[n][iptr] = YS[n];
        if (Ylam[n][iptr] > 1 || Ymu[n][iptr] > 1) {
          std::printf("attention, the coef over the normal range!");
          std::printf("Ylam[%d][%d][%d]=%f,Ymu[%d][%d][%d]=%f\n", n, i, k,
                      Ylam[n][iptr], n, i, k, Ymu[n][iptr]);
        }
      }
    }
  }
}

DtEstimate Medium::estimate_dtmax(const Grid& g, float CFL) const {
  DtEstimate est;
  float dtmax_local = 1.0e10f;
  float Vp = 0.0f;
  est.i = 0;
  est.k = 0;
  est.Vp = 0.0f;
  est.L = 0.0f;

  auto dist_point2line = [](float x0, float z0, const float* p1,
                            const float* p2) -> float {
    float A, B, C;
    A = p2[1] - p1[1];
    B = p1[0] - p2[0];
    C = -p1[1] * B - p1[0] * A;
    float num = A * x0 + B * z0 + C;
    float den2 = A * A + B * B;
    float L = static_cast<float>(
        std::fabs(static_cast<double>(num) /
                  std::sqrt(static_cast<double>(den2))));
    if (L < 1e-6f) {
      std::fprintf(stderr, "ERROR: L=%g\n", L);
      std::fprintf(stderr, "   x0=%g,z0=%g,p1=[%g,%g],p2=[%g,%g]\n", x0, z0,
                   p1[0], p1[1], p2[0], p2[1]);
      std::fprintf(stderr, "   A,B,C=%g,%g,%g\n", A, B, C);
    }
    return L;
  };

  for (int k = g.nk1; k <= g.nk2; k++) {
    for (int i = g.ni1; i <= g.ni2; i++) {
      size_t iptr = static_cast<size_t>(i) +
                    static_cast<size_t>(k) * g.siz_iz;

      if (kind == MediumKind::AcousticIso) {
        Vp = static_cast<float>(
            std::sqrt(static_cast<double>(kappa[iptr] / rho[iptr])));
      } else if (kind == MediumKind::ElasticIso ||
                 (kind == MediumKind::ViscoelasticIso &&
                  visco_kind == ViscoKind::Graves)) {
        Vp = static_cast<float>(std::sqrt(
            (lambda[iptr] + 2.0 * mu[iptr]) / rho[iptr]));
      } else if (kind == MediumKind::ViscoelasticIso &&
                 visco_kind == ViscoKind::GMB) {
        Vp = static_cast<float>(std::sqrt(
            (lambda[iptr] + 2.0 * mu[iptr]) / rho[iptr]));
        if (nmaxwell > 0 && !Ylam.empty()) {
          float Ymax = Ylam[0][iptr];
          for (int n = 0; n < nmaxwell; n++) {
            Ymax = Ymax > Ylam[n][iptr] ? Ymax : Ylam[n][iptr];
            Ymax = Ymax > Ymu[n][iptr] ? Ymax : Ymu[n][iptr];
          }
          float V_vis = static_cast<float>(
              static_cast<double>(Vp) *
              (1.0 + std::sqrt(static_cast<double>(
                             static_cast<float>(nmaxwell) * Ymax))));
          Vp = V_vis > Vp ? V_vis : Vp;
        }
      } else if (kind == MediumKind::ElasticVti) {
        float Vpv = static_cast<float>(
            std::sqrt(static_cast<double>(c33[iptr] / rho[iptr])));
        float Vph = static_cast<float>(
            std::sqrt(static_cast<double>(c11[iptr] / rho[iptr])));
        Vp = Vph > Vpv ? Vph : Vpv;
      } else if (kind == MediumKind::ElasticAniso) {
        Vp = static_cast<float>(
            std::sqrt(static_cast<double>(c11[iptr] / rho[iptr])));
      }

      float dtLe = 1.0e20f;
      float x0 = g.x2d[iptr];
      float z0 = g.z2d[iptr];

      for (int kk = -1; kk <= 1; kk++) {
        for (int ii = -1; ii <= 1; ii++) {
          if (ii != 0 && kk != 0) {
            long idx1 = static_cast<long>(iptr) - ii;
            long idx2 = static_cast<long>(iptr) -
                        static_cast<long>(kk) * static_cast<long>(g.siz_iz);
            float p1[2] = {g.x2d[idx1], g.z2d[idx1]};
            float p2[2] = {g.x2d[idx2], g.z2d[idx2]};
            float L = dist_point2line(x0, z0, p1, p2);
            if (dtLe > L) dtLe = L;
          }
        }
      }

      float dt_point = CFL / Vp * dtLe;
      if (dt_point < dtmax_local) {
        dtmax_local = dt_point;
        est.i = i;
        est.k = k;
        est.Vp = Vp;
        est.L = dtLe;
      }
    }
  }
  est.dtmax = dtmax_local;
  return est;
}

} // namespace cgfd2d
