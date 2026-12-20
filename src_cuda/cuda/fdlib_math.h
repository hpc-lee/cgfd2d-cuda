#ifndef FDLIB_MATH_H
#define FDLIB_MATH_H

/*
 * Minimal device-side math helpers used by the CUDA kernels.
 * Implementations follow src/lib/fdlib_math.cu of the original solver,
 * kept inline so that kernels do not require relocatable device code.
 */

__host__ __device__ static inline void fdlib_math_invert2x2(float matrix[2][2]) {
  for (int k = 0; k < 2; k++) {
    float con = matrix[k][k];
    matrix[k][k] = 1.0;

    for (int i = 0; i < 2; i++) {
      matrix[k][i] = matrix[k][i] / con;
    }

    for (int i = 0; i < 2; i++) {
      if (i != k) {
        con = matrix[i][k];
        matrix[i][k] = 0.0;
        for (int j = 0; j < 2; j++) {
          matrix[i][j] = matrix[i][j] - matrix[k][j] * con;
        }
      }
    }
  }
}

__host__ __device__ static inline void fdlib_math_matmul2x2(
    float A[][2], float B[][2], float C[][2]) {
  int i, j, k;
  for (i = 0; i < 2; i++)
    for (j = 0; j < 2; j++) {
      C[i][j] = 0.0;
      for (k = 0; k < 2; k++) C[i][j] += A[i][k] * B[k][j];
    }
}

#endif
