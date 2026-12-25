#include "autograd/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void near(double actual, double expected, const std::string& message,
          double tolerance = 2e-6) {
    require(std::isfinite(actual) && std::isfinite(expected) &&
                std::abs(actual - expected) <= tolerance * (1.0 + std::abs(expected)),
            message);
}

template <typename Exception = std::invalid_argument, typename Function>
void rejects(Function function) {
    bool caught = false;
    try {
        function();
    } catch (const Exception&) {
        caught = true;
    }
    require(caught, "Expected validation exception");
}

double objective(const std::vector<double>& x,
                 const std::vector<double>& weights,
                 const std::vector<double>& bias) {
    double loss = 0.0;
    for (std::size_t row = 0; row < 2; ++row) {
        for (std::size_t column = 0; column < 2; ++column) {
            double value = bias[row * 2 + column];
            for (std::size_t inner = 0; inner < 3; ++inner)
                value += x[row * 3 + inner] * weights[inner * 2 + column];
            const double activation = std::tanh(value);
            loss += activation * activation / 4.0;
        }
    }
    return loss;
}

void finite_difference_checks() {
    using namespace autograd;
    const std::vector<double> x_values{0.2, -0.4, 0.7, 0.5, 0.1, -0.3};
    const std::vector<double> weight_values{0.3, -0.2, 0.6, 0.4, -0.5, 0.8};
    const std::vector<double> bias_values{0.1, -0.1, 0.2, 0.05};

    Tape tape;
    Tensor x(tape, {2, 3}, x_values);
    Tensor weights(tape, {3, 2}, weight_values);
    Tensor bias(tape, {2, 2}, bias_values);
    const Tensor activation = tanh(matmul(x, weights) + bias);
    const Scalar loss = mean(activation * activation);
    near(loss.value(), objective(x_values, weight_values, bias_values),
         "Forward objective mismatch", 1e-12);
    tape.backward(loss);

    const double step = 1e-5;
    const auto check_group = [&](const std::vector<double>& values,
                                 const std::vector<double>& gradients,
                                 int group) {
        for (std::size_t index = 0; index < values.size(); ++index) {
            auto plus_x = x_values, minus_x = x_values;
            auto plus_w = weight_values, minus_w = weight_values;
            auto plus_b = bias_values, minus_b = bias_values;
            std::vector<double>* plus[] = {&plus_x, &plus_w, &plus_b};
            std::vector<double>* minus[] = {&minus_x, &minus_w, &minus_b};
            (*plus[group])[index] += step;
            (*minus[group])[index] -= step;
            const double numeric =
                (objective(plus_x, plus_w, plus_b) -
                 objective(minus_x, minus_w, minus_b)) /
                (2.0 * step);
            near(gradients[index], numeric,
                 "Finite-difference gradient mismatch at group " +
                     std::to_string(group) + " index " + std::to_string(index));
        }
    };
    check_group(x_values, x.gradients(), 0);
    check_group(weight_values, weights.gradients(), 1);
    check_group(bias_values, bias.gradients(), 2);

    const auto first_gradients = x.gradients();
    tape.backward(loss);
    require(x.gradients() == first_gradients, "Repeated backward did not reset gradients");
}

void primitive_checks() {
    using namespace autograd;
    Tape tape;
    Tensor lhs(tape, {2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor rhs(tape, {3, 2}, {7, 8, 9, 10, 11, 12});
    const Tensor product = matmul(lhs, rhs);
    require(product.shape() == std::vector<std::size_t>({2, 2}),
            "Matrix output shape mismatch");
    require(product.values() == std::vector<double>({58, 64, 139, 154}),
            "Known matrix product mismatch");
    require(product.at(1, 0).value() == 139, "Matrix indexing mismatch");

    Tensor values(tape, {2}, {-2.0, 3.0});
    require(relu(values).values() == std::vector<double>({0.0, 3.0}),
            "Tensor ReLU mismatch");
    const Tensor repeated = values * values + values;
    const Scalar total = sum(repeated);
    tape.backward(total);
    require(values.gradients() == std::vector<double>({-3.0, 7.0}),
            "Elementwise repeated-operand gradient mismatch");

    Tensor empty_lhs(tape, {2, 0}, {});
    Tensor empty_rhs(tape, {0, 3}, {});
    require(matmul(empty_lhs, empty_rhs).values() == std::vector<double>(6, 0.0),
            "Zero-inner-dimension product mismatch");
}

void representable_mean_checks() {
    using namespace autograd;
    const auto check = [](const std::vector<double>& values, double expected) {
        Tape tape;
        Tensor input(tape, {values.size()}, values);
        const Scalar output = mean(input);
        require(std::isfinite(output.value()), "Representable tensor mean overflowed");
        // Normalize before comparison so the test itself cannot overflow.
        near(output.value() / 1e308, expected / 1e308,
             "Analytic large-value mean mismatch", 1e-14);
        for (const double seed : {1.0, -3.0}) {
            tape.backward(output, seed);
            for (const double gradient : input.gradients())
                near(gradient, seed / static_cast<double>(values.size()),
                     "Mean gradient mismatch", 1e-14);
        }
        require(input.values() == values, "Mean mutated its input");
    };
    check({1e308, 1e308}, 1e308);
    check({-1e308, -1e308}, -1e308);
    check(std::vector<double>(3, 9e307), 9e307);
    check(std::vector<double>(32, 1e308), 1e308);
    check({1e308, 1e308, -1e308, -1e308}, 0.0);
    check({1e308, 1e308, 0.0, 0.0}, 5e307);
    check({1e308}, 1e308);
    // Always scaling first would erase these representable subnormal means.
    Tape tiny_tape;
    const double tiny = std::numeric_limits<double>::denorm_min();
    Tensor tiny_input(tiny_tape, {2}, {tiny, tiny});
    const Scalar tiny_output = mean(tiny_input);
    require(tiny_output.value() == tiny, "Subnormal mean was lost");
    tiny_tape.backward(tiny_output);
    require(tiny_input.gradients() == std::vector<double>({.5, .5}),
            "Subnormal mean gradients differ");
    Tape shared_tape;
    const Scalar shared = shared_tape.scalar(1e308);
    const Scalar shared_mean = mean(Tensor::from_scalars(shared_tape, {2}, {shared, shared}));
    shared_tape.backward(shared_mean);
    require(shared_mean.value() == 1e308 && shared.grad() == 1.0,
            "Repeated-handle mean value or accumulated gradient differs");
}

void validation_checks() {
    using namespace autograd;
    Tape tape, other;
    rejects([&] { Tensor invalid(tape, {}, {}); });
    rejects([&] { Tensor invalid(tape, {2, 2}, {1.0}); });
    rejects([&] {
        Tensor invalid(tape, {1000000, 2}, std::vector<double>{});
    });
    rejects([&] {
        Tensor invalid(tape, {1000001}, std::vector<double>{});
    });

    Tensor a(tape, {2}, {1, 2});
    Tensor b(tape, {1, 2}, {1, 2});
    Tensor c(other, {2}, {1, 2});
    rejects([&] { (void)(a + b); });
    rejects([&] { (void)(a + c); });
    rejects([&] { (void)matmul(a, b); });
    rejects<std::out_of_range>([&] { (void)b.at(1, 0); });

    Tensor matrix(tape, {2, 3}, {1, 2, 3, 4, 5, 6});
    Tensor wrong_inner(tape, {2, 2}, {1, 2, 3, 4});
    rejects([&] { (void)matmul(matrix, wrong_inner); });
    Tensor empty(tape, {0}, {});
    rejects<std::domain_error>([&] { (void)mean(empty); });
}

void matmul_resource_checks() {
    using namespace autograd;
    // Each operand is legal, but their result is just beyond the tensor limit.
    // A rejected shape must not append even a constant to the shared tape.
    const auto reject_output = [](std::size_t rows, std::size_t inner,
                                  std::size_t columns) {
        Tape tape;
        Tensor lhs(tape, {rows, inner}, std::vector<double>(rows * inner, 2.0));
        Tensor rhs(tape, {inner, columns}, std::vector<double>(inner * columns, 3.0));
        const Scalar sentinel = tape.scalar(7.0);
        tape.backward(sentinel, 2.0);
        const auto lhs_values = lhs.values(), rhs_values = rhs.values();
        const auto lhs_gradients = lhs.gradients(), rhs_gradients = rhs.gradients();
        rejects([&] { (void)matmul(lhs, rhs); });
        require(tape.scalar(9.0).id() == sentinel.id() + 1,
                "Oversized matmul appended nodes before rejecting its output shape");
        require(lhs.values() == lhs_values && rhs.values() == rhs_values &&
                    lhs.gradients() == lhs_gradients && rhs.gradients() == rhs_gradients &&
                    sentinel.value() == 7.0 && sentinel.grad() == 2.0,
                "Rejected matmul changed existing values or gradients");
    };
    reject_output(1001, 0, 1000);
    reject_output(1000, 1, 1001);
    reject_output(1000000, 0, 2);
    reject_output(1000000, 0, 1000000);

    {
        // The inclusive boundary is still valid and creates exactly one
        // independent zero constant per output when the inner dimension is zero.
        Tape tape;
        Tensor lhs(tape, {1000, 0}, {}), rhs(tape, {0, 1000}, {});
        const Scalar before = tape.scalar(4.0);
        const Tensor output = matmul(lhs, rhs);
        require(output.shape() == std::vector<std::size_t>({1000, 1000}) &&
                    output.size() == 1000000,
                "Exactly one million output elements must remain supported");
        for (std::size_t i = 0; i < output.size(); ++i)
            require(output[i].value() == 0.0 && output[i].id() == before.id() + 1 + i,
                    "Zero-inner boundary output has incorrect values or node count");
        tape.backward(output[output.size() - 1], 3.0);
        require(output[0].grad() == 0.0 && output[output.size() - 1].grad() == 3.0 &&
                    before.grad() == 0.0,
                "Boundary output constants must remain independent");
    }
    {
        Tape tape;
        Tensor lhs(tape, {1000000, 0}, {}), rhs(tape, {0, 0}, {});
        const Scalar before = tape.scalar(4.0);
        const Tensor output = matmul(lhs, rhs);
        require(output.shape() == std::vector<std::size_t>({1000000, 0}) && output.empty() &&
                    tape.scalar(5.0).id() == before.id() + 1,
                "Legal empty output must not add tape nodes");
    }
}

void empty_shape_resource_checks() {
    using namespace autograd;
    Tape tape;
    const Scalar sentinel = tape.scalar(7.0);
    tape.backward(sentinel, 2.0);
    std::vector<std::size_t> shape{0, 2, 1000000, 1000000};
    do {
        const Tensor values(tape, shape, {});
        const Tensor handles = Tensor::from_scalars(tape, shape, {});
        require(values.empty() && values.shape() == shape &&
                    handles.empty() && handles.shape() == shape,
                "Zero in any position must make a bounded shape empty");
    } while (std::next_permutation(shape.begin(), shape.end()));

    // A late zero determines the count without multiplying a prefix that
    // would overflow even a 64-bit size_t.
    const Tensor rank_eight(tape, {1000000, 1000000, 1000000, 1000000,
                                   1000000, 1000000, 1000000, 0}, {});
    require(rank_eight.rank() == 8 && rank_eight.empty(),
            "Rank-eight empty tensor should be representable");
    rejects([&] { Tensor invalid(tape, {0, 1000001}, {}); });
    rejects([&] { Tensor invalid(tape, {1000001, 0}, {}); });
    rejects([&] { Tensor invalid(tape, {0, 1, 1, 1, 1, 1, 1, 1, 1}, {}); });
    rejects([&] { Tensor invalid(tape, {1000000, 2}, {}); });
    rejects([&] { Tensor invalid(tape, {1000000, 2, 0}, {1.0}); });
    rejects([&] {
        (void)Tensor::from_scalars(tape, {1000000, 2, 0}, {sentinel});
    });
    require(tape.scalar(9.0).id() == sentinel.id() + 1 &&
                sentinel.value() == 7.0 && sentinel.grad() == 2.0,
            "Empty shapes and rejected constructors must not change the tape");
}
} // namespace

int main() {
    finite_difference_checks();
    primitive_checks();
    representable_mean_checks();
    validation_checks();
    matmul_resource_checks();
    empty_shape_resource_checks();
    std::cout << "PASS: tensor elementwise ops, reductions, matmul, validation, "
                 "output resource boundaries, representable large/subnormal means "
                 "and 16 finite-difference gradients\n";
}
