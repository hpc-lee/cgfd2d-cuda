#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <string>
#include <vector>

namespace py = pybind11;

namespace cgfd2d {
namespace bindings {

// Borrowed view of a CPU contiguous PyTorch tensor obtained through
// pybind11's array/buffer interface.  The underlying Python array view keeps
// the torch storage alive for the duration of the C++ call; no copy is made.
template <typename T>
class TypedTensorView {
 public:
  TypedTensorView() = default;
  TypedTensorView(const py::handle& obj, const char* name);

  const T* data() const { return data_; }
  int ndim() const { return static_cast<int>(shape_.size()); }
  int64_t shape(int dim) const { return shape_.at(static_cast<size_t>(dim)); }
  int64_t size() const;

 private:
  py::array array_;
  const T* data_ = nullptr;
  std::vector<int64_t> shape_;
};

// Borrowed writable view of a contiguous CPU float32 PyTorch tensor.  Used by
// mpi4py halo buffers so C++ pack/unpack operators avoid extra copies.
class FloatTensorViewMut {
 public:
  FloatTensorViewMut(const py::handle& obj, const char* name);
  float* data() const { return data_; }
  int64_t size() const { return size_; }

 private:
  py::array array_;
  float* data_ = nullptr;
  int64_t size_ = 0;
};

using TensorView = TypedTensorView<float>;
using IntTensorView = TypedTensorView<int>;

bool is_tensor_like(const py::handle& obj);
void check_2d_tensor(const TensorView& tensor, int64_t rows, int64_t cols,
                     const char* name);
std::vector<float> tensor_to_vec(const py::handle& obj, const char* name);

// Wrap a C++ float buffer in a PyTorch CPU float32 tensor through pybind11's
// array ownership (zero-copy conversion on the Python side).
py::object vec_to_tensor(const std::vector<float>& data,
                         const std::vector<int64_t>& shape);

} // namespace bindings
} // namespace cgfd2d
