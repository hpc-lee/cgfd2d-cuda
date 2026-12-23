#include "torch_tensor.hpp"

#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace cgfd2d {
namespace bindings {

bool is_tensor_like(const py::handle& obj) {
  return py::hasattr(obj, "__dlpack__") || py::hasattr(obj, "__array__") ||
         py::isinstance<py::array>(obj);
}

namespace {
template <typename T>
const char* tensor_dtype_name() {
  if constexpr (std::is_same<T, float>::value) {
    return "torch.float32";
  } else {
    return "torch.int32";
  }
}

template <typename T>
py::array ensure_contiguous_tensor_array(const py::handle& obj,
                                         const char* name) {
  if (!is_tensor_like(obj)) {
    throw std::runtime_error(std::string(name) +
                             ": expected a torch.Tensor");
  }
  // py::array::ensure accepts a torch tensor through its array interface and
  // returns a view sharing the tensor storage.
  py::array arr = py::array::ensure(obj);
  if (!arr) {
    throw std::runtime_error(std::string(name) +
                             ": failed to obtain array view of tensor");
  }
  if (!arr.dtype().is(py::dtype::of<T>())) {
    throw std::runtime_error(std::string(name) +
                             ": tensor must have dtype " +
                             tensor_dtype_name<T>());
  }
  if (!(arr.flags() & py::array::c_style)) {
    throw std::runtime_error(std::string(name) +
                             ": tensor must be contiguous");
  }
  return arr;
}
} // namespace

template <typename T>
TypedTensorView<T>::TypedTensorView(const py::handle& obj, const char* name) {
  array_ = ensure_contiguous_tensor_array<T>(obj, name);
  shape_.assign(array_.shape(), array_.shape() + array_.ndim());
  data_ = static_cast<const T*>(array_.data());
}

template <typename T>
int64_t TypedTensorView<T>::size() const {
  int64_t n = 1;
  for (int64_t d : shape_) n *= d;
  return n;
}

namespace {
py::object torch_as_tensor() {
  static py::object* fn =
      new py::object(py::module_::import("torch").attr("as_tensor"));
  return *fn;
}
} // namespace

py::object vec_to_tensor(const std::vector<float>& data,
                         const std::vector<int64_t>& shape) {
  int64_t expected = 1;
  for (int64_t d : shape) expected *= d;
  if (expected != static_cast<int64_t>(data.size())) {
    throw std::runtime_error("vec_to_tensor: data/shape size mismatch");
  }
  py::array_t<float> arr(shape);
  if (!data.empty()) {
    std::memcpy(arr.mutable_data(), data.data(), data.size() * sizeof(float));
  }
  return torch_as_tensor()(arr);
}

template class TypedTensorView<float>;
template class TypedTensorView<int>;

} // namespace bindings
} // namespace cgfd2d
