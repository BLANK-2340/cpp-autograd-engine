#pragma once

#include "autograd/scalar.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace autograd {

// A small dense row-major tensor whose elements are Scalar handles. The tape
// owns the graph; a Tensor is only a shaped view over handles and must not
// outlive its tape.
class Tensor {
    friend Tensor matmul(const Tensor& lhs, const Tensor& rhs);
    static constexpr std::size_t kMaxRank = 8;
    static constexpr std::size_t kMaxElements = 1000000;

    Tape* tape_;
    std::vector<std::size_t> shape_;
    std::vector<Scalar> elements_;

    struct ScalarElementsTag {};

    Tensor(Tape& tape, std::vector<std::size_t> shape,
           std::vector<Scalar> elements, ScalarElementsTag)
        : tape_(&tape), shape_(std::move(shape)), elements_(std::move(elements)) {
        if (elements_.size() != checked_numel(shape_))
            throw std::invalid_argument("Tensor element count does not match shape");
        for (const Scalar element : elements_) tape.require(element);
    }

    static std::size_t checked_numel(const std::vector<std::size_t>& shape) {
        if (shape.empty() || shape.size() > kMaxRank)
            throw std::invalid_argument("Tensor rank must be between 1 and 8");
        bool zero = false;
        for (const std::size_t dimension : shape) {
            if (dimension > kMaxElements)
                throw std::invalid_argument("Tensor dimension exceeds resource limit");
            zero = zero || dimension == 0;
        }
        // Validate every axis first, then count elements. A zero anywhere
        // makes the tensor empty regardless of the preceding dimensions.
        if (zero) return 0;
        std::size_t count = 1;
        for (const std::size_t dimension : shape) {
            if (count > kMaxElements / dimension)
                throw std::invalid_argument("Tensor exceeds element limit");
            count *= dimension;
        }
        return count;
    }

public:
    Tensor(Tape& tape, std::vector<std::size_t> shape,
           const std::vector<double>& values)
        : tape_(&tape), shape_(std::move(shape)) {
        const std::size_t count = checked_numel(shape_);
        if (values.size() != count)
            throw std::invalid_argument("Tensor value count does not match shape");
        elements_.reserve(count);
        for (const double value : values) elements_.push_back(tape.scalar(value));
    }

    static Tensor from_scalars(Tape& tape, std::vector<std::size_t> shape,
                               std::vector<Scalar> elements) {
        return Tensor(tape, std::move(shape), std::move(elements), ScalarElementsTag{});
    }

    Tape& tape() const { return *tape_; }
    const std::vector<std::size_t>& shape() const { return shape_; }
    std::size_t rank() const { return shape_.size(); }
    std::size_t size() const { return elements_.size(); }
    bool empty() const { return elements_.empty(); }

    Scalar operator[](std::size_t index) const { return elements_.at(index); }

    Scalar at(std::size_t row, std::size_t column) const {
        if (rank() != 2) throw std::invalid_argument("Two indices require a matrix");
        if (row >= shape_[0] || column >= shape_[1])
            throw std::out_of_range("Tensor index out of range");
        return elements_[row * shape_[1] + column];
    }

    std::vector<double> values() const {
        std::vector<double> result;
        result.reserve(size());
        for (const Scalar element : elements_) result.push_back(element.value());
        return result;
    }

    std::vector<double> gradients() const {
        std::vector<double> result;
        result.reserve(size());
        for (const Scalar element : elements_) result.push_back(element.grad());
        return result;
    }
};

inline void require_compatible(const Tensor& lhs, const Tensor& rhs) {
    if (&lhs.tape() != &rhs.tape())
        throw std::invalid_argument("Tensors belong to different tapes");
    if (lhs.shape() != rhs.shape())
        throw std::invalid_argument("Tensor shapes differ");
}

inline Tensor operator+(const Tensor& lhs, const Tensor& rhs) {
    require_compatible(lhs, rhs);
    std::vector<Scalar> result;
    result.reserve(lhs.size());
    for (std::size_t index = 0; index < lhs.size(); ++index)
        result.push_back(lhs[index] + rhs[index]);
    return Tensor::from_scalars(lhs.tape(), lhs.shape(), std::move(result));
}

inline Tensor operator*(const Tensor& lhs, const Tensor& rhs) {
    require_compatible(lhs, rhs);
    std::vector<Scalar> result;
    result.reserve(lhs.size());
    for (std::size_t index = 0; index < lhs.size(); ++index)
        result.push_back(lhs[index] * rhs[index]);
    return Tensor::from_scalars(lhs.tape(), lhs.shape(), std::move(result));
}

// Adds one rank-1 row to every row of a rank-2 matrix. Keeping broadcasting
// explicit avoids hidden shape rules while allowing shared bias gradients to
// accumulate naturally through the scalar tape.
inline Tensor add_rowwise(const Tensor& matrix, const Tensor& row) {
    if (&matrix.tape() != &row.tape())
        throw std::invalid_argument("Tensors belong to different tapes");
    if (matrix.rank() != 2 || row.rank() != 1)
        throw std::invalid_argument("Row-wise addition requires a matrix and a vector");
    if (matrix.shape()[1] != row.shape()[0])
        throw std::invalid_argument("Row width differs from matrix columns");

    std::vector<Scalar> result;
    result.reserve(matrix.size());
    for (std::size_t matrix_row = 0; matrix_row < matrix.shape()[0]; ++matrix_row) {
        for (std::size_t column = 0; column < matrix.shape()[1]; ++column)
            result.push_back(matrix.at(matrix_row, column) + row[column]);
    }
    return Tensor::from_scalars(matrix.tape(), matrix.shape(), std::move(result));
}

inline Tensor tanh(const Tensor& input) {
    std::vector<Scalar> result;
    result.reserve(input.size());
    for (std::size_t index = 0; index < input.size(); ++index)
        result.push_back(autograd::tanh(input[index]));
    return Tensor::from_scalars(input.tape(), input.shape(), std::move(result));
}

inline Tensor relu(const Tensor& input) {
    std::vector<Scalar> result;
    result.reserve(input.size());
    for (std::size_t index = 0; index < input.size(); ++index)
        result.push_back(autograd::relu(input[index]));
    return Tensor::from_scalars(input.tape(), input.shape(), std::move(result));
}

inline Tensor matmul(const Tensor& lhs, const Tensor& rhs) {
    if (&lhs.tape() != &rhs.tape())
        throw std::invalid_argument("Tensors belong to different tapes");
    if (lhs.rank() != 2 || rhs.rank() != 2)
        throw std::invalid_argument("Matrix multiplication requires rank-2 tensors");
    const std::size_t rows = lhs.shape()[0];
    const std::size_t inner = lhs.shape()[1];
    const std::size_t columns = rhs.shape()[1];
    if (inner != rhs.shape()[0])
        throw std::invalid_argument("Matrix inner dimensions differ");

    // Validate the result with the constructor's exact resource contract before
    // reserving handles or appending any scalar nodes to the shared tape.
    const std::size_t output_count = Tensor::checked_numel({rows, columns});
    std::vector<Scalar> result;
    result.reserve(output_count);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            Scalar total = lhs.tape().scalar(0.0);
            for (std::size_t index = 0; index < inner; ++index)
                total = total + lhs.at(row, index) * rhs.at(index, column);
            result.push_back(total);
        }
    }
    return Tensor::from_scalars(lhs.tape(), {rows, columns}, std::move(result));
}

inline Scalar sum(const Tensor& input) {
    Scalar total = input.tape().scalar(0.0);
    for (std::size_t index = 0; index < input.size(); ++index)
        total = total + input[index];
    return total;
}

inline Scalar mean(const Tensor& input) {
    if (input.empty()) throw std::domain_error("Mean requires a non-empty tensor");
    // Keep the original grouping for finite sums, including subnormal values.
    // A representable mean need not have a representable unscaled sum.
    double unscaled = 0.0;
    for (std::size_t index = 0; index < input.size(); ++index)
        unscaled += input[index].value();
    if (std::isfinite(unscaled))
        return sum(input) / input.tape().scalar(static_cast<double>(input.size()));
    const Scalar count = input.tape().scalar(static_cast<double>(input.size()));
    Scalar total = input.tape().scalar(0.0);
    for (std::size_t index = 0; index < input.size(); ++index)
        total = total + input[index] / count;
    return total;
}

inline void require_classification_logits(const Tensor& logits) {
    if (logits.rank() != 2)
        throw std::invalid_argument("Classification logits must be rank 2");
    if (logits.shape()[1] == 0)
        throw std::domain_error("Classification logits require at least one class");
    for (std::size_t index = 0; index < logits.size(); ++index) {
        if (!std::isfinite(logits[index].value()))
            throw std::domain_error("Classification logits must be finite");
    }
}

// Normalizes every matrix row independently. Subtracting the row maximum as a
// constant keeps exponent arguments non-positive without changing softmax or
// its derivatives.
inline Tensor softmax_rows(const Tensor& logits) {
    require_classification_logits(logits);
    const std::size_t rows = logits.shape()[0];
    const std::size_t columns = logits.shape()[1];
    std::vector<Scalar> probabilities;
    probabilities.reserve(logits.size());

    for (std::size_t row = 0; row < rows; ++row) {
        double maximum = logits.at(row, 0).value();
        for (std::size_t column = 1; column < columns; ++column) {
            const double value = logits.at(row, column).value();
            if (value > maximum) maximum = value;
        }
        const Scalar shift = logits.tape().scalar(maximum);
        std::vector<Scalar> exponentials;
        exponentials.reserve(columns);
        Scalar denominator = logits.tape().scalar(0.0);
        for (std::size_t column = 0; column < columns; ++column) {
            const Scalar exponential = autograd::exp(logits.at(row, column) - shift);
            exponentials.push_back(exponential);
            denominator = denominator + exponential;
        }
        for (const Scalar exponential : exponentials)
            probabilities.push_back(exponential / denominator);
    }
    return Tensor::from_scalars(logits.tape(), logits.shape(),
                                std::move(probabilities));
}

// Mean sparse categorical cross-entropy. Shifted log-sum-exp avoids log(0).
// Average row losses before accumulation to avoid an overflowing batch sum.
// Individual row gaps/losses must still be representable in double arithmetic.
inline Scalar cross_entropy(const Tensor& logits,
                            const std::vector<std::size_t>& targets) {
    require_classification_logits(logits);
    const std::size_t rows = logits.shape()[0];
    const std::size_t columns = logits.shape()[1];
    if (rows == 0)
        throw std::domain_error("Cross-entropy requires at least one example");
    if (targets.size() != rows)
        throw std::invalid_argument("Cross-entropy target count differs from rows");
    for (const std::size_t target : targets) {
        if (target >= columns)
            throw std::out_of_range("Cross-entropy target is outside class range");
    }

    Scalar total = logits.tape().scalar(0.0);
    const Scalar row_count = logits.tape().scalar(static_cast<double>(rows));
    for (std::size_t row = 0; row < rows; ++row) {
        double maximum = logits.at(row, 0).value();
        for (std::size_t column = 1; column < columns; ++column) {
            const double value = logits.at(row, column).value();
            if (value > maximum) maximum = value;
        }
        const Scalar shift = logits.tape().scalar(maximum);
        Scalar denominator = logits.tape().scalar(0.0);
        for (std::size_t column = 0; column < columns; ++column)
            denominator = denominator +
                          autograd::exp(logits.at(row, column) - shift);
        const Scalar row_loss = autograd::log(denominator) -
                                (logits.at(row, targets[row]) - shift);
        total = total + row_loss / row_count;
    }
    return total;
}

} // namespace autograd
