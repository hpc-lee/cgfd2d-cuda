#pragma once

#include <cstddef>

namespace cgfd2d {

constexpr int NCMP = 5; // Vx, Vz, Txx, Tzz, Txz
constexpr int kAcousticWaveCmp = 3; // Vx, Vz, P
constexpr int kGmbMemoryComponents = 3; // Jxx, Jzz, Jxz
constexpr int kMaxMaxwell = 10;
constexpr int kMinMaxwell = 2;
constexpr int kMediumAcousticIso = 1;
constexpr int kMediumViscoelasticIso = 5;
constexpr int kMaxWaveCmp = NCMP + kGmbMemoryComponents * kMaxMaxwell;
constexpr int kMetricScaleXiX = 0;
constexpr int kMetricScaleXiZ = 1;
constexpr int kMetricScaleZetaX = 2;
constexpr int kMetricScaleZetaZ = 3;
constexpr int kMetricScaleJac = 4;
constexpr int kMetricScaleCount = 5;
constexpr int kMediumScaleRho = 0;
constexpr int kMediumScaleKappa = 1;
constexpr int kMediumScaleLambda = 2;
constexpr int kMediumScaleMu = 3;
constexpr int kMediumScaleC11 = 4;
constexpr int kMediumScaleC13 = 5;
constexpr int kMediumScaleC15 = 6;
constexpr int kMediumScaleC33 = 7;
constexpr int kMediumScaleC35 = 8;
constexpr int kMediumScaleC55 = 9;
constexpr int kMediumScaleQp = 10;
constexpr int kMediumScaleQs = 11;
constexpr int kMediumScaleCount = 12;
constexpr int kMetricScaleBase = kMaxWaveCmp;
constexpr int kMediumScaleBase = kMaxWaveCmp + kMetricScaleCount;
constexpr int kGmbJxx = 0;
constexpr int kGmbJzz = 1;
constexpr int kGmbJxz = 2;
constexpr int NUM_RK_STAGES = 4;
constexpr int NUM_RK_PAIRS = 4;

inline int solver_ncmp_for(int medium_kind, int nmaxwell) {
  if (medium_kind == kMediumAcousticIso) return kAcousticWaveCmp;
  if (medium_kind == kMediumViscoelasticIso && nmaxwell > 0) {
    return NCMP + kGmbMemoryComponents * nmaxwell;
  }
  return NCMP;
}

inline int atten_component(int m, int which) {
  return NCMP + kGmbMemoryComponents * m + which;
}

} // namespace cgfd2d
