#pragma once

#include <stddef.h>
#include <cuda_runtime.h>

void halo_pack_x_apply_device(const float* w, int ncmp, int nz,
                              size_t siz_iz, size_t siz_icmp, int ni1,
                              int ni2, float* left, float* right,
                              int has_left, int has_right,
                              cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);
void halo_unpack_x_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* left, const float* right,
                                int has_left, int has_right,
                                cudaStream_t stream,
                                int quantized = 0,
                                const float* scales = nullptr);
void halo_pack_z_apply_device(const float* w, int ncmp, int nx,
                              size_t siz_iz, size_t siz_icmp, int nk1,
                              int nk2, float* low, float* high,
                              int has_low, int has_high,
                              cudaStream_t stream,
                              int quantized = 0,
                              const float* scales = nullptr);
void halo_unpack_z_apply_device(float* w, int ncmp, int nx, int nz,
                                size_t siz_iz, size_t siz_icmp,
                                const float* low, const float* high,
                                int has_low, int has_high,
                                cudaStream_t stream,
                                int quantized = 0,
                                const float* scales = nullptr);
