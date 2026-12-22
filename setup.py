import os
import subprocess
import sys

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

import pybind11

CUDAHOME = os.environ.get("CUDAHOME", "/usr/local/cuda-11.8")
SMCODE = os.environ.get("SMCODE", "sm_86")
MPI_HOME = os.environ.get(
    "MPI_HOME", "/data/apps/openmpi/4.1.5-cuda-aware"
)
NVCC = os.path.join(CUDAHOME, "bin", "nvcc")

HOST_SOURCES = [
    "src_cuda/host/fd_operators.cpp",
    "src_cuda/host/grid.cpp",
    "src_cuda/host/medium.cpp",
    "src_cuda/host/media_geometry.cpp",
    "src_cuda/host/media_convert.cpp",
    "src_cuda/host/media_eval.cpp",
    "src_cuda/host/media_grid.cpp",
    "src_cuda/host/media_dispatch.cpp",
    "src_cuda/host/boundary.cpp",
    "src_cuda/bindings/converters.cpp",
    "src_cuda/bindings/torch_tensor.cpp",
    "src_cuda/pybind_module.cpp",
]

CUDA_SOURCES = [
    "src_cuda/cuda/cuda_common.cu",
    "src_cuda/cuda/alloc.cu",
    "src_cuda/cuda/kernels_extra.cu",
    "src_cuda/cuda/sv_curv_col_el_gpu.cu",
    "src_cuda/cuda/sv_curv_col_el_iso_gpu.cu",
    "src_cuda/cuda/sv_curv_col_el_vti_gpu.cu",
    "src_cuda/cuda/sv_curv_col_el_aniso_gpu.cu",
    "src_cuda/cuda/sv_curv_col_ac_iso_gpu.cu",
    "src_cuda/solver_cuda.cu",
]


class CudaBuildExt(build_ext):
    def build_extensions(self):
        for ext in self.extensions:
            cu_objs = []
            obj_dir = os.path.join(self.build_temp, "cuda_objs")
            os.makedirs(obj_dir, exist_ok=True)
            include_dirs = [
                "src_cuda/include",
                "src_cuda/cuda",
                os.path.join(CUDAHOME, "include"),
                os.path.join(MPI_HOME, "include"),
            ]
            for src in CUDA_SOURCES:
                obj = os.path.join(
                    obj_dir,
                    os.path.basename(src).replace(".cu", ".o"),
                )
                cmd = [
                    NVCC,
                    "-O3",
                    "-std=c++17",
                    "-arch=" + SMCODE,
                    "-w",
                    "-Xcompiler",
                    "-fPIC",
                ]
                for inc in include_dirs:
                    cmd += ["-I", inc]
                cmd += ["-c", src, "-o", obj]
                subprocess.check_call(cmd)
                cu_objs.append(obj)
            ext.extra_objects.extend(cu_objs)
        super().build_extensions()


ext_modules = [
    Extension(
        "cgfd2d._cuda",
        sources=HOST_SOURCES,
        depends=CUDA_SOURCES,
        include_dirs=[
            "src_cuda/include",
            "src_cuda/host",
            "src_cuda/cuda",
            "src_cuda/bindings",
            os.path.join(MPI_HOME, "include"),
            pybind11.get_include(),
        ],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3"],
        library_dirs=[
            os.path.join(CUDAHOME, "lib64"),
            os.path.join(MPI_HOME, "lib"),
        ],
        libraries=["cudart", "mpi"],
        extra_link_args=[
            "-Wl,-rpath," + os.path.join(CUDAHOME, "lib64"),
            "-Wl,-rpath," + os.path.join(MPI_HOME, "lib"),
            "-L" + os.path.join(CUDAHOME, "lib64"),
            "-L" + os.path.join(MPI_HOME, "lib"),
            "-lcudart",
            "-lmpi",
        ],
    )
]

setup(
    name="cgfd2d",
    version="0.1.0",
    description="2D curvilinear-grid elastic wave simulator (CUDA, Python + C++)",
    packages=find_packages(),
    ext_modules=ext_modules,
    cmdclass={"build_ext": CudaBuildExt},
    python_requires=">=3.8",
)
