#include "media_internal.hpp"

namespace cgfd2d {
namespace media_detail {

} // namespace media_detail

using namespace media_detail;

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
