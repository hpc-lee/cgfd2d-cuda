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

using TensorView = TypedTensorView<float>;
using IntTensorView = TypedTensorView<int>;


// Wrap a C++ float buffer in a PyTorch CPU float32 tensor through pybind11's
// array ownership (zero-copy conversion on the Python side).
py::object vec_to_tensor(const std::vector<float>& data,
                         const std::vector<int64_t>& shape);

} // namespace bindings
} // namespace cgfd2d
