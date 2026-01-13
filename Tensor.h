#ifndef TENSOR_H
#define TENSOR_H

#include <vector>
#include <iostream>
#include <stdexcept>
#include <random>
#include <cmath>

class TensorTransform {
public:
    virtual double apply(double x) const = 0;
    virtual ~TensorTransform() = default;
};

class ReLU : public TensorTransform {
public:
    double apply(double x) const override {
        return x > 0 ? x : 0;
    }
};

class Sigmoid : public TensorTransform {
public:
    double apply(double x) const override {
        return 1.0 / (1.0 + std::exp(-x));
    }
};

class Tensor {
private:
    std::vector<size_t> shape;
    double* data;
    size_t total_size;
    bool owns_data;

    size_t calculate_size() const;
    size_t get_linear_index(const std::vector<size_t>& indices) const;

public:
    Tensor(const std::vector<size_t>& shape, const std::vector<double>& values);
    Tensor(const std::vector<size_t>& new_shape, double* existing_data, bool owns);
    ~Tensor();
    Tensor(const Tensor& other);
    Tensor& operator=(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(Tensor&& other) noexcept;

    static Tensor zeros(const std::vector<size_t>& shape);
    static Tensor ones(const std::vector<size_t>& shape);
    static Tensor random(const std::vector<size_t>& shape, double min, double max);
    static Tensor arange(double start, double end);

    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator*(double scalar) const;
    friend Tensor operator*(double scalar, const Tensor& tensor);

    Tensor view(const std::vector<size_t>& new_shape) const;
    Tensor unsqueeze(size_t dim) const;

    static Tensor concat(const std::vector<Tensor>& tensors, size_t axis);

    friend Tensor dot(const Tensor& a, const Tensor& b);
    friend Tensor matmul(const Tensor& a, const Tensor& b);

    Tensor apply(const TensorTransform& transform) const;

    const std::vector<size_t>& get_shape() const { return shape; }
    size_t get_total_size() const { return total_size; }
    double get(const std::vector<size_t>& indices) const;
    void set(const std::vector<size_t>& indices, double value);
    void print() const;
};

Tensor dot(const Tensor& a, const Tensor& b);
Tensor matmul(const Tensor& a, const Tensor& b);

#endif
