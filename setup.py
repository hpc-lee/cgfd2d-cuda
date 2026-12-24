import glob
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

import pybind11

def _detect_cudahome():
    env = os.environ.get("CUDAHOME")
    if env:
        return env
    candidates = ["/usr/local/cuda"]
    candidates += sorted(glob.glob("/usr/local/cuda-12*"), reverse=True)
    candidates += sorted(glob.glob("/usr/local/cuda-*"), reverse=True)
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(
            os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
        )
    for path in candidates:
        if os.path.isfile(os.path.join(path, "bin", "nvcc")):
            return os.path.normpath(path)
    raise RuntimeError(
        "Could not locate CUDA toolkit (bin/nvcc); set CUDAHOME"
    )


def _detect_mpi_home():
    env = os.environ.get("MPI_HOME")
    if env:
        return env
    candidates = [
        "/opt/hpcx/ompi",
        "/usr/lib/x86_64-linux-gnu/openmpi",
        "/data/apps/openmpi/4.1.5-cuda-aware",
    ]
    for tool in ("mpirun", "mpicc"):
        exe = shutil.which(tool)
        if exe:
            prefix = os.path.dirname(
                os.path.dirname(os.path.realpath(exe))
            )
            if prefix not in candidates:
                candidates.append(prefix)
    for path in candidates:
        if os.path.isfile(os.path.join(path, "include", "mpi.h")):
            return os.path.normpath(path)
    raise RuntimeError(
        "Could not locate OpenMPI (include/mpi.h); set MPI_HOME"
    )


CUDAHOME = _detect_cudahome()
SMCODE = os.environ.get("SMCODE", "sm_86")
MPI_HOME = _detect_mpi_home()
NVCC = os.path.join(CUDAHOME, "bin", "nvcc")

HOST_SOURCES = [
    "src_cuda/bindings/torch_tensor.cpp",
    "src_cuda/pybind_module.cpp",
]

CUDA_SOURCES = [
    "src_cuda/cuda/halo_exchange.cu",
    "src_cuda/cuda/sample_gather.cu",
    "src_cuda/cuda/sv_curv_col_boundary_gpu.cu",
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
            nvcc_extra = shlex.split(os.environ.get("CGFD2D_NVCC_EXTRA", ""))

            def compile_one(src):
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
                cmd += nvcc_extra
                cmd += ["-c", src, "-o", obj]
                subprocess.check_call(cmd)
                return obj

            max_workers = min(len(CUDA_SOURCES), os.cpu_count() or 1)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                cu_objs = list(pool.map(compile_one, CUDA_SOURCES))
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
