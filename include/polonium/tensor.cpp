// include/polonium/tensor.cpp
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#include "tensor.h"
#include "device.cuh"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {

int64_t linear_to_offset(
    int64_t linear_idx,
    const std::vector<int64_t>& shape,
    const std::vector<int64_t>& strides)
{
    if (shape.empty()) return 0;

    int64_t offset = 0;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
        const int64_t dim = shape[d];
        const int64_t idx = linear_idx % dim;
        linear_idx /= dim;
        offset += idx * strides[d];
    }
    return offset;
}

void copy_strided(const Tensor& src, const Tensor& dst) {
    if (src.numel() != dst.numel()) {
        throw std::runtime_error("copy_strided(): numel mismatch");
    }
    if (src.dtype != dst.dtype) {
        throw std::runtime_error("copy_strided(): dtype mismatch");
    }
    if (src.device != dst.device) {
        throw std::runtime_error("copy_strided(): device mismatch");
    }
    if (!src.device.is_cpu()) {
        throw std::runtime_error("copy_strided(): CUDA path is not implemented");
    }

    const size_t elem_size = src.element_size();
    auto* src_bytes = static_cast<uint8_t*>(src.data_ptr());
    auto* dst_bytes = static_cast<uint8_t*>(dst.data_ptr());

    for (int64_t i = 0; i < src.numel(); ++i) {
        const int64_t src_off = linear_to_offset(i, src.shape, src.strides);
        const int64_t dst_off = linear_to_offset(i, dst.shape, dst.strides);
        std::memcpy(
            dst_bytes + static_cast<size_t>(dst_off) * elem_size,
            src_bytes + static_cast<size_t>(src_off) * elem_size,
            elem_size);
    }
}

void fill_scalar(const Tensor& t, float value) {
    if (!t.device.is_cpu()) {
        throw std::runtime_error("fill_scalar(): CUDA path is not implemented");
    }

    const int64_t n = t.numel();
    switch (t.dtype) {
        case DType::FLOAT32: {
            auto* p = static_cast<float*>(t.data_ptr());
            for (int64_t i = 0; i < n; ++i) p[i] = value;
            return;
        }
        case DType::INT32: {
            auto* p = static_cast<int32_t*>(t.data_ptr());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int32_t>(value);
            return;
        }
        case DType::INT16: {
            auto* p = static_cast<int16_t*>(t.data_ptr());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int16_t>(value);
            return;
        }
        case DType::INT8: {
            auto* p = static_cast<int8_t*>(t.data_ptr());
            for (int64_t i = 0; i < n; ++i) p[i] = static_cast<int8_t>(value);
            return;
        }
        case DType::BOOL: {
            auto* p = static_cast<bool*>(t.data_ptr());
            const bool v = (value != 0.0f);
            for (int64_t i = 0; i < n; ++i) p[i] = v;
            return;
        }
        case DType::FLOAT16:
        case DType::BFLOAT16:
            throw std::runtime_error("fill_scalar(): float16/bfloat16 on CPU not implemented");
        default:
            throw std::runtime_error("fill_scalar(): unsupported dtype");
    }
}

double read_value_as_double(const Tensor& t, int64_t idx) {
    switch (t.dtype) {
        case DType::FLOAT32:
            return static_cast<double>(static_cast<float*>(t.data_ptr())[idx]);
        case DType::INT32:
            return static_cast<double>(static_cast<int32_t*>(t.data_ptr())[idx]);
        case DType::INT16:
            return static_cast<double>(static_cast<int16_t*>(t.data_ptr())[idx]);
        case DType::INT8:
            return static_cast<double>(static_cast<int8_t*>(t.data_ptr())[idx]);
        case DType::BOOL:
            return static_cast<double>(static_cast<bool*>(t.data_ptr())[idx] ? 1.0 : 0.0);
        case DType::FLOAT16:
        case DType::BFLOAT16:
            throw std::runtime_error("to(dtype): source float16/bfloat16 on CPU is not implemented");
        default:
            throw std::runtime_error("to(dtype): unsupported source dtype");
    }
}

void write_value_from_double(Tensor& t, int64_t idx, double value) {
    switch (t.dtype) {
        case DType::FLOAT32:
            static_cast<float*>(t.data_ptr())[idx] = static_cast<float>(value);
            return;
        case DType::INT32:
            static_cast<int32_t*>(t.data_ptr())[idx] = static_cast<int32_t>(value);
            return;
        case DType::INT16:
            static_cast<int16_t*>(t.data_ptr())[idx] = static_cast<int16_t>(value);
            return;
        case DType::INT8:
            static_cast<int8_t*>(t.data_ptr())[idx] = static_cast<int8_t>(value);
            return;
        case DType::BOOL:
            static_cast<bool*>(t.data_ptr())[idx] = (value != 0.0);
            return;
        case DType::FLOAT16:
        case DType::BFLOAT16:
            throw std::runtime_error("to(dtype): target float16/bfloat16 on CPU is not implemented");
        default:
            throw std::runtime_error("to(dtype): unsupported target dtype");
    }
}

}  // namespace

Storage::Storage(size_t nbytes, Device dev)
    : ptr(nullptr), n_bytes(nbytes), device(dev)
{
    if (nbytes == 0) return;

    if (dev.is_cuda()) {
        cuda_malloc_or_throw(&ptr, nbytes);
    } else {
        ptr = std::malloc(nbytes);
        if (!ptr) throw std::bad_alloc();
    }
}

Storage::~Storage() {
    if (!ptr) return;

    if (device.is_cuda()) {
        cuda_free_no_throw(ptr);
    } else {
        std::free(ptr);
    }
    ptr = nullptr;
}

Storage::Storage(Storage&& other) noexcept
    : ptr(other.ptr), n_bytes(other.n_bytes), device(other.device)
{
    other.ptr = nullptr;
    other.n_bytes = 0;
}

Storage& Storage::operator=(Storage&& other) noexcept {
    if (this == &other) return *this;

    this->~Storage();
    ptr = other.ptr;
    n_bytes = other.n_bytes;
    device = other.device;
    other.ptr = nullptr;
    other.n_bytes = 0;
    return *this;
}

Tensor::Tensor(
    const std::vector<int64_t>& shape_,
    DType dtype_,
    Device device_,
    bool requires_grad_)
    : shape(shape_)
    , strides(make_strides(shape))
    , offset(0)
    , dtype(dtype_)
    , device(device_)
    , requires_grad(requires_grad_)
    , is_leaf(true)
{
    const size_t n = static_cast<size_t>(numel()) * itemsize(dtype);
    storage = std::make_shared<Storage>(n, device);
}

Tensor::Tensor(
    std::shared_ptr<Storage> storage_,
    std::vector<int64_t> shape_,
    std::vector<int64_t> strides_,
    int64_t offset_,
    DType dtype_,
    Device device_)
    : shape(std::move(shape_))
    , strides(std::move(strides_))
    , offset(offset_)
    , dtype(dtype_)
    , device(device_)
    , storage(std::move(storage_))
    , requires_grad(false)
    , is_leaf(false)
    , grad_fn(nullptr)
{}

int64_t Tensor::numel() const {
    if (shape.empty()) return 1;
    int64_t n = 1;
    for (const int64_t s : shape) n *= s;
    return n;
}

bool Tensor::is_contiguous() const {
    if (shape.empty()) return true;

    int64_t expected = 1;
    for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
        if (shape[i] == 1) continue;
        if (strides[i] != expected) return false;
        expected *= shape[i];
    }
    return true;
}

void* Tensor::data_ptr() const {
    if (!storage || !storage->ptr) return nullptr;
    auto* base = static_cast<uint8_t*>(storage->ptr);
    return base + static_cast<size_t>(offset) * itemsize(dtype);
}

float* Tensor::data_ptr_float32() const {
    if (dtype != DType::FLOAT32) {
        throw std::runtime_error(
            "dtype is not float32, got " + dtype_to_string(dtype));
    }
    return static_cast<float*>(data_ptr());
}

int32_t* Tensor::data_ptr_int32() const {
    if (dtype != DType::INT32) {
        throw std::runtime_error(
            "dtype is not int32, got " + dtype_to_string(dtype));
    }
    return static_cast<int32_t*>(data_ptr());
}

float Tensor::item_f32(std::vector<int64_t> idx) const {
    if (!device.is_cpu()) {
        throw std::runtime_error("item() requires CPU tensor");
    }
    if (dtype != DType::FLOAT32) {
        throw std::runtime_error("item_f32() requires dtype=float32");
    }
    if (idx.size() != shape.size()) {
        throw std::runtime_error("item_f32(): invalid number of indices");
    }

    int64_t flat = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (idx[i] < 0 || idx[i] >= shape[i]) {
            throw std::out_of_range("item_f32(): index out of range");
        }
        flat += idx[i] * strides[i];
    }
    return data_ptr_float32()[flat];
}

float Tensor::item() const {
    if (numel() != 1) {
        throw std::runtime_error("item() requires tensor with exactly one element");
    }
    return item_f32(std::vector<int64_t>(shape.size(), 0));
}

Tensor Tensor::transpose(int dim0_, int dim1_) const {
    const int64_t d0 = normalize_dim(dim0_);
    const int64_t d1 = normalize_dim(dim1_);

    if (d0 == d1) return *this;

    auto new_shape = shape;
    auto new_strides = strides;
    std::swap(new_shape[d0], new_shape[d1]);
    std::swap(new_strides[d0], new_strides[d1]);

    return Tensor(storage, new_shape, new_strides, offset, dtype, device);
}

Tensor Tensor::view(std::vector<int64_t> new_shape) const {
    if (!is_contiguous()) {
        throw std::runtime_error(
            "view() requires contiguous tensor; use reshape() or contiguous().view()");
    }

    int64_t inferred = -1;
    int64_t known_product = 1;
    const int64_t total = numel();

    for (size_t i = 0; i < new_shape.size(); ++i) {
        if (new_shape[i] == -1) {
            if (inferred != -1) throw std::runtime_error("view(): only one -1 is allowed");
            inferred = static_cast<int64_t>(i);
            continue;
        }
        if (new_shape[i] < 0) throw std::runtime_error("view(): shape values must be >= -1");
        known_product *= new_shape[i];
    }

    if (inferred != -1) {
        if (known_product == 0 || total % known_product != 0) {
            throw std::runtime_error("view(): shape is not compatible with numel()");
        }
        new_shape[inferred] = total / known_product;
    } else if (known_product != total) {
        throw std::runtime_error("view(): shape is not compatible with numel()");
    }

    return Tensor(storage, new_shape, make_strides(new_shape), offset, dtype, device);
}

Tensor Tensor::reshape(std::vector<int64_t> new_shape) const {
    if (is_contiguous()) return view(std::move(new_shape));
    return contiguous().view(std::move(new_shape));
}

Tensor Tensor::slice(int dim_, int64_t start, int64_t end, int64_t step) const {
    const int64_t d = normalize_dim(dim_);
    if (step <= 0) throw std::runtime_error("slice(): step must be > 0");

    if (start < 0) start += shape[d];
    if (end < 0) end += shape[d];

    start = std::max<int64_t>(0, std::min(start, shape[d]));
    end = std::max<int64_t>(0, std::min(end, shape[d]));
    const int64_t new_size = std::max<int64_t>(0, (end - start + step - 1) / step);

    auto new_shape = shape;
    auto new_strides = strides;
    new_shape[d] = new_size;
    new_strides[d] = strides[d] * step;
    const int64_t new_offset = offset + start * strides[d];

    return Tensor(storage, new_shape, new_strides, new_offset, dtype, device);
}

Tensor Tensor::squeeze(int dim_) const {
    if (dim_ == -1) {
        std::vector<int64_t> new_shape;
        std::vector<int64_t> new_strides;
        for (size_t i = 0; i < shape.size(); ++i) {
            if (shape[i] != 1) {
                new_shape.push_back(shape[i]);
                new_strides.push_back(strides[i]);
            }
        }
        return Tensor(storage, new_shape, new_strides, offset, dtype, device);
    }

    const int64_t d = normalize_dim(dim_);
    if (shape[d] != 1) return *this;

    auto new_shape = shape;
    auto new_strides = strides;
    new_shape.erase(new_shape.begin() + d);
    new_strides.erase(new_strides.begin() + d);
    return Tensor(storage, new_shape, new_strides, offset, dtype, device);
}

Tensor Tensor::unsqueeze(int dim_) const {
    int64_t d = dim_;
    if (d < 0) d += ndim() + 1;
    if (d < 0 || d > ndim()) throw std::out_of_range("unsqueeze(): dim out of range");

    auto new_shape = shape;
    auto new_strides = strides;

    const int64_t new_stride = (d < ndim()) ? shape[d] * strides[d] : 1;
    new_shape.insert(new_shape.begin() + d, 1);
    new_strides.insert(new_strides.begin() + d, new_stride);

    return Tensor(storage, new_shape, new_strides, offset, dtype, device);
}

Tensor Tensor::expand(std::vector<int64_t> new_shape) const {
    const int64_t ndim_new = static_cast<int64_t>(new_shape.size());
    const int64_t ndim_old = ndim();
    if (ndim_new < ndim_old) {
        throw std::runtime_error("expand(): target shape has fewer dimensions");
    }

    std::vector<int64_t> padded_shape(ndim_new, 1);
    std::vector<int64_t> padded_strides(ndim_new, 0);

    const int64_t shift = ndim_new - ndim_old;
    for (int64_t i = 0; i < ndim_old; ++i) {
        padded_shape[shift + i] = shape[i];
        padded_strides[shift + i] = strides[i];
    }

    for (int64_t i = 0; i < ndim_new; ++i) {
        if (new_shape[i] == -1) {
            new_shape[i] = padded_shape[i];
        } else if (new_shape[i] == padded_shape[i]) {
            continue;
        } else if (padded_shape[i] == 1) {
            padded_strides[i] = 0;
        } else {
            throw std::runtime_error("expand(): incompatible shape");
        }
    }

    return Tensor(storage, new_shape, padded_strides, offset, dtype, device);
}

Tensor Tensor::permute(const std::vector<int64_t>& dims) const {
    if (static_cast<int64_t>(dims.size()) != ndim()) {
        throw std::runtime_error("permute(): invalid number of dimensions");
    }

    std::vector<bool> used(static_cast<size_t>(ndim()), false);
    auto new_shape = shape;
    auto new_strides = strides;
    for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
        const int64_t d = normalize_dim(static_cast<int>(dims[i]));
        if (used[d]) throw std::runtime_error("permute(): duplicate dimension");
        used[d] = true;
        new_shape[i] = shape[d];
        new_strides[i] = strides[d];
    }

    return Tensor(storage, new_shape, new_strides, offset, dtype, device);
}

Tensor Tensor::contiguous() const {
    if (is_contiguous()) return *this;

    if (device.is_cuda()) {
        if (numel() == 0) {
            return Tensor(shape, dtype, device);
        }
        int64_t min_offset = 0;
        int64_t max_offset = 0;
        for (size_t i = 0; i < shape.size(); ++i) {
            int64_t dim_max = shape[i] - 1;
            if (dim_max > 0) {
                if (strides[i] > 0) max_offset += dim_max * strides[i];
                else min_offset += dim_max * strides[i];
            }
        }

        size_t span_size = (max_offset - min_offset + 1) * element_size();
        auto cpu_storage = std::make_shared<Storage>(span_size, Device::cpu());

        const uint8_t* raw_src = static_cast<const uint8_t*>(storage->ptr) + (offset + min_offset) * element_size();
        cuda_memcpy_or_throw(cpu_storage->ptr, raw_src, span_size, Device::cpu(), device);

        int64_t cpu_offset = -min_offset;
        Tensor cpu_strided(cpu_storage, shape, strides, cpu_offset, dtype, Device::cpu());

        Tensor cpu_contig(shape, dtype, Device::cpu());
        copy_strided(cpu_strided, cpu_contig);

        return cpu_contig.to(device);
    }

    Tensor out(shape, dtype, device);
    copy_strided(*this, out);
    return out;
}

std::vector<int64_t> Tensor::broadcast_shape(
    const std::vector<int64_t>& a,
    const std::vector<int64_t>& b)
{
    const int64_t out_ndim = std::max<int64_t>(
        static_cast<int64_t>(a.size()),
        static_cast<int64_t>(b.size()));
    std::vector<int64_t> out(out_ndim, 1);

    for (int64_t i = 0; i < out_ndim; ++i) {
        const int64_t ia = static_cast<int64_t>(a.size()) - out_ndim + i;
        const int64_t ib = static_cast<int64_t>(b.size()) - out_ndim + i;
        const int64_t da = ia >= 0 ? a[ia] : 1;
        const int64_t db = ib >= 0 ? b[ib] : 1;

        if (da == db) out[i] = da;
        else if (da == 1) out[i] = db;
        else if (db == 1) out[i] = da;
        else throw std::runtime_error("broadcast_shape(): incompatible shapes");
    }
    return out;
}

std::pair<Tensor, Tensor> Tensor::broadcast_tensors(const Tensor& a, const Tensor& b) {
    const auto out_shape = broadcast_shape(a.shape, b.shape);
    return {a.expand(out_shape), b.expand(out_shape)};
}

Tensor Tensor::detach() const {
    Tensor out(storage, shape, strides, offset, dtype, device);
    out.requires_grad = false;
    out.is_leaf = true;
    out.grad_fn = nullptr;
    return out;
}

void Tensor::zero_grad() {
    grad = nullptr;
}

void Tensor::backward() {
    backward(Tensor());
}

void Tensor::backward(Tensor grad_output) {
    if (!requires_grad) {
        throw std::runtime_error("backward() called on tensor with requires_grad=false");
    }

    if (!grad_output.storage) {
        if (numel() != 1) {
            throw std::runtime_error("backward() without grad only works for scalars");
        }
        grad_output = ones(shape, dtype, device);
    }

    std::vector<Tensor*> order;
    std::unordered_set<Tensor*> visited;
    topo_sort(order, visited);
    std::reverse(order.begin(), order.end());

    grad = std::make_shared<Tensor>(grad_output);
    for (Tensor* t : order) {
        if (!t->grad_fn) continue;
        assert(t->grad && "missing gradient during backward()");
        t->grad_fn->backward(*t->grad);
    }
}

void Tensor::topo_sort(
    std::vector<Tensor*>& order,
    std::unordered_set<Tensor*>& visited)
{
    if (visited.count(this)) return;
    visited.insert(this);

    if (grad_fn) {
        for (auto& weak : grad_fn->inputs) {
            if (auto t = weak.lock()) t->topo_sort(order, visited);
        }
    }
    order.push_back(this);
}

Tensor Tensor::to(Device new_device) const {
    if (device == new_device) return *this;

    Tensor src = is_contiguous() ? *this : contiguous();
    Tensor out(src.shape, src.dtype, new_device, src.requires_grad);
    const size_t n = src.nbytes();
    cuda_memcpy_or_throw(out.data_ptr(), src.data_ptr(), n, new_device, src.device);
    return out;
}

Tensor Tensor::to(DType new_dtype) const {
    if (dtype == new_dtype) return *this;
    if (!device.is_cpu()) {
        throw std::runtime_error("to(dtype) currently supports CPU tensors only");
    }

    Tensor src = is_contiguous() ? *this : contiguous();
    Tensor out(shape, new_dtype, device, requires_grad);

    for (int64_t i = 0; i < src.numel(); ++i) {
        const double v = read_value_as_double(src, i);
        write_value_from_double(out, i, v);
    }
    return out;
}

std::string Tensor::repr() const {
    std::ostringstream oss;
    oss << "Tensor(shape=[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << shape[i];
    }
    oss << "], dtype=" << dtype_to_string(dtype)
        << ", device=" << device.str();
    if (requires_grad) oss << ", requires_grad=True";
    oss << ")";
    return oss.str();
}

void Tensor::print() const {
    std::cout << repr() << "\n";
}

void Tensor::dump() const {
    std::cout << "=== Tensor dump ===\n"
              << "  repr:    " << repr() << "\n"
              << "  strides: [";
    for (size_t i = 0; i < strides.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << strides[i];
    }
    std::cout << "]\n"
              << "  offset:  " << offset << "\n"
              << "  numel:   " << numel() << "\n"
              << "  nbytes:  " << nbytes() << "\n"
              << "  storage: " << storage.get() << "\n"
              << "  is_contiguous: " << (is_contiguous() ? "true" : "false") << "\n"
              << "  is_leaf:       " << (is_leaf ? "true" : "false") << "\n"
              << "  grad_fn:       " << (grad_fn ? grad_fn->name() : "None") << "\n";
}

std::vector<int64_t> Tensor::make_strides(const std::vector<int64_t>& shape_) {
    if (shape_.empty()) return {};

    const int n = static_cast<int>(shape_.size());
    std::vector<int64_t> out(static_cast<size_t>(n), 1);
    for (int i = n - 2; i >= 0; --i) {
        out[i] = out[i + 1] * shape_[i + 1];
    }
    return out;
}

int64_t Tensor::normalize_dim(int dim) const {
    int64_t d = dim;
    if (d < 0) d += ndim();
    if (d < 0 || d >= ndim()) {
        throw std::out_of_range("normalize_dim(): dim out of range");
    }
    return d;
}

Tensor full(const std::vector<int64_t>& shape, float value, DType dtype, Device device) {
    Tensor t(shape, dtype, device);
    fill_scalar(t, value);
    return t;
}

Tensor zeros(const std::vector<int64_t>& shape, DType dtype, Device device) {
    return full(shape, 0.0f, dtype, device);
}

Tensor ones(const std::vector<int64_t>& shape, DType dtype, Device device) {
    return full(shape, 1.0f, dtype, device);
}

Tensor rand_uniform(const std::vector<int64_t>& shape, Device device) {
    Tensor t(shape, DType::FLOAT32, Device::cpu());
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    auto* p = t.data_ptr_float32();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return device.is_cuda() ? t.to(device) : t;
}

Tensor rand_normal(const std::vector<int64_t>& shape, Device device) {
    Tensor t(shape, DType::FLOAT32, Device::cpu());
    std::mt19937 rng(std::random_device{}());
    std::normal_distribution<float> dist(0.0f, 1.0f);
    auto* p = t.data_ptr_float32();
    for (int64_t i = 0; i < t.numel(); ++i) p[i] = dist(rng);
    return device.is_cuda() ? t.to(device) : t;
}

Tensor arange(int64_t start, int64_t end, int64_t step, Device device) {
    if (step == 0) throw std::runtime_error("arange(): step must be non-zero");
    if ((step > 0 && start >= end) || (step < 0 && start <= end)) {
        return Tensor({0}, DType::FLOAT32, device);
    }

    const int64_t n = (end - start + step + (step > 0 ? -1 : 1)) / step;
    Tensor t({n}, DType::FLOAT32, Device::cpu());
    auto* p = t.data_ptr_float32();
    int64_t v = start;
    for (int64_t i = 0; i < n; ++i, v += step) p[i] = static_cast<float>(v);
    return device.is_cuda() ? t.to(device) : t;
}

Tensor from_data(const float* data, const std::vector<int64_t>& shape, Device device) {
    Tensor t(shape, DType::FLOAT32, Device::cpu());
    std::memcpy(t.data_ptr(), data, t.nbytes());
    return device.is_cuda() ? t.to(device) : t;
}

Tensor scalar_tensor(float value, Device device) {
    return full({}, value, DType::FLOAT32, device);
}
