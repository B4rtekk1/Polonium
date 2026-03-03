// include/polonium/tensor.h
//
// Created by Bartosz Kasyna on 01.03.2026.
//

#pragma once
#include "dtype.h"
#include "device.h"
#include "export.h"
#include <vector>
#include <memory>
#include <cstdint>
#include <string>
#include <functional>
#include <unordered_set>

class Tensor;
struct GradFN;

struct Storage {
    void* ptr = nullptr;
    size_t n_bytes = 0; // in bytes
    Device device;

    Storage(size_t nbytes, Device device);
    ~Storage();

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;

    Storage(Storage&& other) noexcept;
    Storage& operator=(Storage&& other) noexcept;
};

struct GradFN {
    std::vector<std::weak_ptr<Tensor>> inputs;

    virtual std::string name() const = 0;
    virtual void backward(const Tensor& grad_output) = 0;

    virtual ~GradFN() = default;
};

class POLONIUM_API Tensor : public std::enable_shared_from_this<Tensor> {
    public:

    std::vector<int64_t> shape;
    std::vector<int64_t> strides; // in elements, not bytes
    int64_t offset;
    DType dtype;
    Device device;

    std::shared_ptr<Storage> storage;

    bool requires_grad = false;
    bool is_leaf = true;
    std::shared_ptr<Tensor> grad;
    std::shared_ptr<GradFN> grad_fn;

    Tensor() = default;

    explicit Tensor(const std::vector<int64_t>& shape, DType dtype = DType::FLOAT16, Device device = Device::cuda(), bool requires_grad = false);

    Tensor(
        std::shared_ptr<Storage> storage,
        std::vector<int64_t> shape,
        std::vector<int64_t> strides,
        int64_t offset,
        DType dtype,
        Device device
    );


    Tensor(const Tensor&) = default;
    Tensor& operator=(const Tensor&) = default;
    Tensor(Tensor&&) = default;
    Tensor& operator=(Tensor&&) = default;

    int64_t ndim() const {
        return static_cast<int64_t>(shape.size());
    }

    int64_t numel() const;

    size_t nbytes() const {
        return static_cast<size_t>(numel()) * itemsize(dtype);
    }

    size_t element_size() const {
        return itemsize(dtype);
    }

    bool is_contiguous() const;

    bool is_scalar() const {
        return shape.empty();
    }

    void* data_ptr() const;

    float* data_ptr_float32() const;
    int32_t* data_ptr_int32() const;

    float item_f32(std::vector<int64_t> indices) const;
    float item() const;

    Tensor transpose(int dim0, int dim1) const;

    Tensor t() const {
        return transpose(0, 1);
    }

    Tensor view(std::vector<int64_t> new_shape) const;
    Tensor reshape(std::vector<int64_t> new_shape) const;

    Tensor slice(int dim, int64_t start, int64_t end, int64_t step = 1) const;

    Tensor squeeze(int dim = -1) const;
    Tensor unsqueeze(int dim) const;

    Tensor expand(std::vector<int64_t> new_shape) const;

    Tensor permute(const std::vector<int64_t>& dims) const;

    Tensor contiguous() const;

    Tensor flatten() const {
        return reshape({numel()});
    }


    static std::vector<int64_t> broadcast_shape(
        const std::vector<int64_t>& a,
        const std::vector<int64_t>& b
    );

    static std::pair<Tensor, Tensor> broadcast_tensors(
        const Tensor& a,
        const Tensor& b
    );

    Tensor to(Device new_device) const;
    Tensor to(DType  new_dtype)  const;

    Tensor cuda(int8_t index = 0) const { return to(Device::cuda(index)); }
    Tensor cpu()                  const { return to(Device::cpu());        }

    Tensor float32()  const { return to(DType::FLOAT32);  }
    Tensor float16()  const { return to(DType::FLOAT16);  }
    Tensor bfloat16() const { return to(DType::BFLOAT16); }
    Tensor int32()    const { return to(DType::INT32);    }

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator/(const Tensor& other) const;
    Tensor operator-()                    const;

    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

    Tensor& operator+=(const Tensor& other);
    Tensor& operator-=(const Tensor& other);
    Tensor& operator*=(const Tensor& other);
    Tensor& operator/=(const Tensor& other);


    Tensor matmul(const Tensor& other) const;

    Tensor sum (int dim = -1, bool keepdim = false) const;
    Tensor mean(int dim = -1, bool keepdim = false) const;
    Tensor max (int dim = -1, bool keepdim = false) const;
    Tensor min (int dim = -1, bool keepdim = false) const;

    void backward();
    void backward(Tensor grad_output);

    void zero_grad();

    Tensor detach() const;

    bool is_leaf_tensor() const {
        return is_leaf || !grad_fn;
    }

    Tensor operator==(const Tensor& other) const;
    Tensor operator!=(const Tensor& other) const;
    Tensor operator< (const Tensor& other) const;
    Tensor operator<=(const Tensor& other) const;
    Tensor operator> (const Tensor& other) const;
    Tensor operator>=(const Tensor& other) const;

    std::string repr() const;
    void print() const;

    void dump() const;

private:
    static std::vector<int64_t> make_strides(const std::vector<int64_t>& shape);

    int64_t normalize_dim(int dim) const;

    void topo_sort(std::vector<Tensor*>& order, std::unordered_set<Tensor*>& visited);

};

inline Tensor operator+(float scalar, const Tensor& t) { return t + scalar; }
inline Tensor operator*(float scalar, const Tensor& t) { return t * scalar; }

POLONIUM_API Tensor zeros(const std::vector<int64_t>& shape,
             DType   dtype  = DType::FLOAT32,
             Device  device = Device::cuda());

POLONIUM_API Tensor ones(const std::vector<int64_t>& shape,
            DType   dtype  = DType::FLOAT32,
            Device  device = Device::cuda());

POLONIUM_API Tensor full(const std::vector<int64_t>& shape,
            float   value,
            DType   dtype  = DType::FLOAT32,
            Device  device = Device::cuda());

POLONIUM_API Tensor rand_uniform(const std::vector<int64_t>& shape,
                    Device device = Device::cuda());

POLONIUM_API Tensor rand_normal(const std::vector<int64_t>& shape,
                   Device device = Device::cuda());

POLONIUM_API Tensor arange(int64_t start,
              int64_t end,
              int64_t step   = 1,
              Device  device = Device::cuda());

POLONIUM_API Tensor from_data(const float*                  data,
                 const std::vector<int64_t>&  shape,
                 Device                       device = Device::cuda());

POLONIUM_API Tensor scalar_tensor(float value, Device device = Device::cuda());

