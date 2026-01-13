#include "Tensor.h"
#include <algorithm>
#include <iomanip>

size_t Tensor::calculate_size() const {
    size_t size = 1;
    for (size_t dim : shape) {
        size *= dim;
    }
    return size;
}

size_t Tensor::get_linear_index(const std::vector<size_t>& indices) const {
    if (indices.size() != shape.size()) {
        throw std::invalid_argument("Numero de indices no coincide con dimensiones");
    }

    size_t linear_idx = 0;
    size_t multiplier = 1;

    for (int i = shape.size() - 1; i >= 0; --i) {
        if (indices[i] >= shape[i]) {
            throw std::out_of_range("Indice fuera de rango");
        }
        linear_idx += indices[i] * multiplier;
        multiplier *= shape[i];
    }

    return linear_idx;
}

Tensor::Tensor(const std::vector<size_t>& shape, const std::vector<double>& values)
    : shape(shape), owns_data(true) {

    if (shape.size() > 3) {
        throw std::invalid_argument("Tensor no puede tener mas de 3 dimensiones");
    }

    total_size = calculate_size();

    if (values.size() != total_size) {
        throw std::invalid_argument("Tamaño de valores no coincide con dimensiones");
    }

    data = new double[total_size];
    std::copy(values.begin(), values.end(), data);
}

Tensor::Tensor(const std::vector<size_t>& new_shape, double* existing_data, bool owns)
    : shape(new_shape), data(existing_data), owns_data(owns) {

    if (shape.size() > 3) {
        throw std::invalid_argument("Tensor no puede tener mas de 3 dimensiones");
    }

    total_size = calculate_size();
}

Tensor::~Tensor() {

    if (owns_data && data != nullptr) {
        delete[] data;
    }
}

Tensor::Tensor(const Tensor& other)
    : shape(other.shape), total_size(other.total_size), owns_data(true) {

    data = new double[total_size];
    std::copy(other.data, other.data + total_size, data);
}

Tensor& Tensor::operator=(const Tensor& other) {
    if (this != &other) {
        if (owns_data && data != nullptr) {
            delete[] data;
        }

        shape = other.shape;
        total_size = other.total_size;
        owns_data = true;

        data = new double[total_size];
        std::copy(other.data, other.data + total_size, data);
    }
    return *this;
}

Tensor::Tensor(Tensor&& other) noexcept
    : shape(std::move(other.shape)), data(other.data),
      total_size(other.total_size), owns_data(other.owns_data) {

    other.data = nullptr;
    other.total_size = 0;
    other.owns_data = false;
}

Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
        if (owns_data && data != nullptr) {
            delete[] data;
        }

        shape = std::move(other.shape);
        data = other.data;
        total_size = other.total_size;
        owns_data = other.owns_data;

        other.data = nullptr;
        other.total_size = 0;
        other.owns_data = false;
    }
    return *this;
}

Tensor Tensor::zeros(const std::vector<size_t>& shape) {
    size_t size = 1;
    for (size_t dim : shape) {
        size *= dim;
    }

    std::vector<double> values(size, 0.0);
    return Tensor(shape, values);
}

Tensor Tensor::ones(const std::vector<size_t>& shape) {
    size_t size = 1;
    for (size_t dim : shape) {
        size *= dim;
    }

    std::vector<double> values(size, 1.0);
    return Tensor(shape, values);
}

Tensor Tensor::random(const std::vector<size_t>& shape, double min, double max) {
    size_t size = 1;
    for (size_t dim : shape) {
        size *= dim;
    }

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> dist(min, max);

    std::vector<double> values(size);
    for (size_t i = 0; i < size; ++i) {
        values[i] = dist(gen);
    }

    return Tensor(shape, values);
}

Tensor Tensor::arange(double start, double end) {
    if (end <= start) {
        throw std::invalid_argument("end debe ser mayor que start");
    }

    size_t size = static_cast<size_t>(end - start);
    std::vector<double> values(size);

    for (size_t i = 0; i < size; ++i) {
        values[i] = start + i;
    }

    return Tensor({size}, values);
}

Tensor Tensor::operator+(const Tensor& other) const {
    if (shape != other.shape) {
        throw std::invalid_argument("Dimensiones incompatibles para suma");
    }

    std::vector<double> result_values(total_size);

    for (size_t i = 0; i < total_size; ++i) {
        result_values[i] = data[i] + other.data[i];
    }

    return Tensor(shape, result_values);
}

Tensor Tensor::operator-(const Tensor& other) const {
    if (shape != other.shape) {
        throw std::invalid_argument("Dimensiones incompatibles para resta");
    }

    std::vector<double> result_values(total_size);

    for (size_t i = 0; i < total_size; ++i) {
        result_values[i] = data[i] - other.data[i];
    }

    return Tensor(shape, result_values);
}

Tensor Tensor::operator*(const Tensor& other) const {
    if (shape != other.shape) {
        throw std::invalid_argument("Dimensiones incompatibles para multiplicacion");
    }

    std::vector<double> result_values(total_size);

    for (size_t i = 0; i < total_size; ++i) {
        result_values[i] = data[i] * other.data[i];
    }

    return Tensor(shape, result_values);
}

Tensor Tensor::operator*(double scalar) const {
    std::vector<double> result_values(total_size);

    for (size_t i = 0; i < total_size; ++i) {
        result_values[i] = data[i] * scalar;
    }

    return Tensor(shape, result_values);
}

Tensor operator*(double scalar, const Tensor& tensor) {
    return tensor * scalar;
}

Tensor Tensor::view(const std::vector<size_t>& new_shape) const {
    if (new_shape.size() > 3) {
        throw std::invalid_argument("No se puede tener mas de 3 dimensiones");
    }

    // Verificar que el tamaño total sea el mismo
    size_t new_size = 1;
    for (size_t dim : new_shape) {
        new_size *= dim;
    }

    if (new_size != total_size) {
        throw std::invalid_argument("Tamaño total debe ser constante en view");
    }


    std::vector<double> values(data, data + total_size);
    return Tensor(new_shape, values);
}

Tensor Tensor::unsqueeze(size_t dim) const {
    if (dim > shape.size()) {
        throw std::invalid_argument("Dimension fuera de rango");
    }

    std::vector<size_t> new_shape = shape;
    new_shape.insert(new_shape.begin() + dim, 1);

    if (new_shape.size() > 3) {
        throw std::invalid_argument("No se puede exceder 3 dimensiones");
    }

    std::vector<double> values(data, data + total_size);
    return Tensor(new_shape, values);
}

Tensor Tensor::concat(const std::vector<Tensor>& tensors, size_t axis) {
    if (tensors.empty()) {
        throw std::invalid_argument("Lista de tensores vacia");
    }

    // Verificar que todos tengan el mismo numero de dimensiones
    size_t num_dims = tensors[0].shape.size();
    for (const auto& t : tensors) {
        if (t.shape.size() != num_dims) {
            throw std::invalid_argument("Todos los tensores deben tener igual numero de dimensiones");
        }
    }

    if (axis >= num_dims) {
        throw std::invalid_argument("Eje fuera de rango");
    }

    for (size_t i = 0; i < num_dims; ++i) {
        if (i == axis) continue;

        size_t dim_size = tensors[0].shape[i];
        for (const auto& t : tensors) {
            if (t.shape[i] != dim_size) {
                throw std::invalid_argument("Dimensiones incompatibles para concat");
            }
        }
    }

    std::vector<size_t> new_shape = tensors[0].shape;
    new_shape[axis] = 0;
    for (const auto& t : tensors) {
        new_shape[axis] += t.shape[axis];
    }

    size_t total = 1;
    for (size_t dim : new_shape) {
        total *= dim;
    }

    std::vector<double> result_values;
    result_values.reserve(total);

    if (axis == 0) {
        for (const auto& t : tensors) {
            result_values.insert(result_values.end(), t.data, t.data + t.total_size);
        }
    } else {
        if (num_dims == 2 && axis == 1) {
            size_t rows = new_shape[0];

            for (size_t row = 0; row < rows; ++row) {
                for (const auto& t : tensors) {
                    size_t cols = t.shape[1];
                    for (size_t col = 0; col < cols; ++col) {
                        result_values.push_back(t.data[row * t.shape[1] + col]);
                    }
                }
            }
        } else {
            throw std::runtime_error("Concatenacion en este eje aun no implementada");
        }
    }

    return Tensor(new_shape, result_values);
}

Tensor dot(const Tensor& a, const Tensor& b) {
    if (a.shape != b.shape) {
        throw std::invalid_argument("Tensores deben tener mismas dimensiones para dot product");
    }

    double sum = 0.0;
    for (size_t i = 0; i < a.total_size; ++i) {
        sum += a.data[i] * b.data[i];
    }

    return Tensor({1}, {sum});
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    // Verificar que ambos sean 2D
    if (a.shape.size() != 2 || b.shape.size() != 2) {
        throw std::invalid_argument("matmul requiere tensores 2D");
    }

    size_t m = a.shape[0];  // filas de A
    size_t n = a.shape[1];
    size_t p = b.shape[1];

    if (n != b.shape[0]) {
        throw std::invalid_argument("Dimensiones incompatibles para matmul");
    }

    std::vector<double> result_values(m * p, 0.0);

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < p; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < n; ++k) {
                sum += a.data[i * n + k] * b.data[k * p + j];
            }
            result_values[i * p + j] = sum;
        }
    }

    return Tensor({m, p}, result_values);
}

Tensor Tensor::apply(const TensorTransform& transform) const {
    std::vector<double> result_values(total_size);

    for (size_t i = 0; i < total_size; ++i) {
        result_values[i] = transform.apply(data[i]);
    }

    return Tensor(shape, result_values);
}

double Tensor::get(const std::vector<size_t>& indices) const {
    size_t idx = get_linear_index(indices);
    return data[idx];
}

void Tensor::set(const std::vector<size_t>& indices, double value) {
    size_t idx = get_linear_index(indices);
    data[idx] = value;
}

void Tensor::print() const {
    std::cout << "Tensor(shape: [";
    for (size_t i = 0; i < shape.size(); ++i) {
        std::cout << shape[i];
        if (i < shape.size() - 1) std::cout << ", ";
    }
    std::cout << "])" << std::endl;


    if (shape.size() == 1) {
        std::cout << "[";
        for (size_t i = 0; i < total_size; ++i) {
            std::cout << std::fixed << std::setprecision(4) << data[i];
            if (i < total_size - 1) std::cout << ", ";
        }
        std::cout << "]" << std::endl;
    } else if (shape.size() == 2) {
        std::cout << "[" << std::endl;
        for (size_t i = 0; i < shape[0]; ++i) {
            std::cout << "  [";
            for (size_t j = 0; j < shape[1]; ++j) {
                std::cout << std::fixed << std::setprecision(4) << data[i * shape[1] + j];
                if (j < shape[1] - 1) std::cout << ", ";
            }
            std::cout << "]";
            if (i < shape[0] - 1) std::cout << ",";
            std::cout << std::endl;
        }
        std::cout << "]" << std::endl;
    } else if (shape.size() == 3) {
        std::cout << "[" << std::endl;
        for (size_t i = 0; i < shape[0]; ++i) {
            std::cout << "  [" << std::endl;
            for (size_t j = 0; j < shape[1]; ++j) {
                std::cout << "    [";
                for (size_t k = 0; k < shape[2]; ++k) {
                    std::cout << std::fixed << std::setprecision(4)
                             << data[i * shape[1] * shape[2] + j * shape[2] + k];
                    if (k < shape[2] - 1) std::cout << ", ";
                }
                std::cout << "]";
                if (j < shape[1] - 1) std::cout << ",";
                std::cout << std::endl;
            }
            std::cout << "  ]";
            if (i < shape[0] - 1) std::cout << ",";
            std::cout << std::endl;
        }
        std::cout << "]" << std::endl;
    }
}
