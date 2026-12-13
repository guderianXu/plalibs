#include "five_point_essential.hpp"

#include <plamatrix/dense/svd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

namespace plasfm::initialization
{

namespace
{

using Polynomial = std::array<double, 20>;
using ZPolynomial = std::array<double, 11>;
using TargetLinearPolynomial = std::array<double, 4>;
using TargetQuadraticPolynomial = std::array<double, 10>;

TargetQuadraticPolynomial targetLinearProduct(const TargetLinearPolynomial& a,
                                               const TargetLinearPolynomial& b)
{
    return {{a[0] * b[0],
             a[0] * b[1] + a[1] * b[0],
             a[0] * b[2] + a[2] * b[0],
             a[0] * b[3] + a[3] * b[0],
             a[1] * b[1],
             a[2] * b[2],
             a[3] * b[3],
             a[1] * b[2] + a[2] * b[1],
             a[1] * b[3] + a[3] * b[1],
             a[2] * b[3] + a[3] * b[2]}};
}

Polynomial targetQuadraticLinearProduct(const TargetQuadraticPolynomial& q,
                                         const TargetLinearPolynomial& l)
{
    Polynomial r{};
    r[16] = q[0] * l[0];
    r[10] = q[0] * l[1] + q[1] * l[0];
    r[13] = q[0] * l[2] + q[2] * l[0];
    r[17] = q[0] * l[3] + q[3] * l[0];
    r[5] = q[1] * l[1] + q[4] * l[0];
    r[7] = q[2] * l[2] + q[5] * l[0];
    r[18] = q[3] * l[3] + q[6] * l[0];
    r[9] = q[1] * l[2] + q[2] * l[1] + q[7] * l[0];
    r[11] = q[1] * l[3] + q[3] * l[1] + q[8] * l[0];
    r[14] = q[2] * l[3] + q[3] * l[2] + q[9] * l[0];
    r[0] = q[4] * l[1];
    r[1] = q[5] * l[2];
    r[19] = q[6] * l[3];
    r[2] = q[4] * l[2] + q[7] * l[1];
    r[4] = q[4] * l[3] + q[8] * l[1];
    r[3] = q[7] * l[2] + q[5] * l[1];
    r[6] = q[5] * l[3] + q[9] * l[2];
    r[12] = q[8] * l[3] + q[6] * l[1];
    r[15] = q[9] * l[3] + q[6] * l[2];
    r[8] = q[7] * l[3] + q[8] * l[2] + q[9] * l[1];
    return r;
}

void eliminate(std::array<std::array<double, 20>, 10>& matrix)
{
    for (std::size_t pivot = 0; pivot < 10; ++pivot)
    {
        const double inverse = 1.0 / matrix[pivot][pivot];
        for (double& coefficient : matrix[pivot])
        {
            coefficient *= inverse;
        }
        for (std::size_t row = pivot + 1; row < 10; ++row)
        {
            const double scale = -matrix[row][pivot];
            for (std::size_t column = 0; column < 20; ++column)
            {
                matrix[row][column] += matrix[pivot][column] * scale;
            }
        }
    }
    for (std::size_t pivot = 9; pivot >= 4; --pivot)
    {
        for (std::size_t row = 0; row < pivot; ++row)
        {
            const double scale = -matrix[row][pivot];
            for (std::size_t column = 0; column < 20; ++column)
            {
                matrix[row][column] += matrix[pivot][column] * scale;
            }
        }
        if (pivot == 4)
        {
            break;
        }
    }
}

double evaluate(const std::vector<double>& polynomial, double x)
{
    double value = polynomial.back();
    for (std::size_t i = polynomial.size() - 1; i-- > 0;)
    {
        value = value * x + polynomial[i];
    }
    return value;
}

// Deterministic real-root isolation used by the original five-point path.
std::vector<double> realRoots(std::vector<double> source)
{
    constexpr double coefficientCutoff = 1.0e-12;
    constexpr double rootTolerance = 1.0e-14;
    constexpr int maximumIterations = 800;
    while (source.size() > 1 && source.back() == 0.0)
    {
        source.pop_back();
    }
    if (source.size() <= 1)
    {
        return {};
    }
    const std::size_t degree = source.size() - 1;
    std::vector<std::vector<double>> chain;
    chain.push_back(source);
    const double derivativeScale = std::abs(static_cast<double>(degree) * source.back());
    if (derivativeScale == 0.0 || !std::isfinite(derivativeScale))
    {
        return {};
    }
    std::vector<double> derivative(degree);
    for (std::size_t i = 1; i <= degree; ++i)
    {
        derivative[i - 1] = static_cast<double>(i) * source[i] / derivativeScale;
    }
    chain.push_back(std::move(derivative));

    auto variations = [&](double x) {
        int result = 0;
        double previous = evaluate(chain.front(), x);
        for (std::size_t i = 1; i < chain.size(); ++i)
        {
            const double current = evaluate(chain[i], x);
            if (previous == 0.0 || previous * current < 0.0)
            {
                ++result;
            }
            previous = current;
        }
        return result;
    };
    auto variationsAtInfinity = [&](bool negative) {
        int result = 0;
        double previous = 0.0;
        for (const auto& polynomial : chain)
        {
            double sign = polynomial.back();
            if (negative && ((polynomial.size() - 1) & 1U))
            {
                sign = -sign;
            }
            if (previous != 0.0 && previous * sign < 0.0)
            {
                ++result;
            }
            previous = sign;
        }
        return result;
    };

    while (chain.back().size() > 1)
    {
        const auto& dividend = chain[chain.size() - 2];
        const auto& divisor = chain.back();
        std::vector<double> remainder = dividend;
        const std::size_t divisorDegree = divisor.size() - 1;
        for (std::size_t k = remainder.size() - divisor.size() + 1; k-- > 0;)
        {
            const double quotient = remainder[divisorDegree + k] / divisor.back();
            for (std::size_t j = 0; j <= divisorDegree; ++j)
            {
                remainder[j + k] -= quotient * divisor[j];
            }
        }
        std::size_t remainderDegree = divisorDegree;
        while (remainderDegree > 0 && std::abs(remainder[remainderDegree]) < coefficientCutoff)
        {
            remainder[remainderDegree] = 0.0;
            --remainderDegree;
        }
        remainder.resize(remainderDegree + 1);
        const double leadingMagnitude = std::abs(remainder.back());
        if (leadingMagnitude == 0.0)
        {
            break;
        }
        for (double& coefficient : remainder)
        {
            coefficient = -coefficient / leadingMagnitude;
        }
        chain.push_back(std::move(remainder));
    }

    const int negativeInfinity = variationsAtInfinity(true);
    const int positiveInfinity = variationsAtInfinity(false);
    if (negativeInfinity == positiveInfinity)
    {
        return {};
    }

    double left = -1.0;
    for (int i = 0; i < 32 && variations(left) != negativeInfinity; ++i)
    {
        left *= 10.0;
    }
    double right = 1.0;
    for (int i = 0; i < 32 && variations(right) != positiveInfinity; ++i)
    {
        right *= 10.0;
    }

    auto refine = [&](double bracketLeft, double bracketRight, double& root) {
        double valueLeft = evaluate(source, bracketLeft);
        double valueRight = evaluate(source, bracketRight);
        if (valueLeft * valueRight > 0.0)
        {
            return false;
        }
        if (std::abs(valueLeft) < rootTolerance)
        {
            root = bracketLeft;
            return true;
        }
        if (std::abs(valueRight) < rootTolerance)
        {
            root = bracketRight;
            return true;
        }
        double previousValue = valueLeft;
        for (int iteration = 0; iteration < maximumIterations; ++iteration)
        {
            const double candidate = (bracketLeft * valueRight - bracketRight * valueLeft) /
                                      (valueRight - valueLeft);
            const double value = evaluate(source, candidate);
            if ((std::abs(candidate) > rootTolerance && std::abs(value / candidate) < rootTolerance) ||
                (std::abs(candidate) <= rootTolerance && std::abs(value) < rootTolerance))
            {
                root = candidate;
                return true;
            }
            previousValue *= value;
            if (valueLeft * value < 0.0)
            {
                if (previousValue > 0.0)
                {
                    valueLeft *= 0.5;
                }
                bracketRight = candidate;
                valueRight = value;
            }
            else
            {
                if (previousValue > 0.0)
                {
                    valueRight *= 0.5;
                }
                bracketLeft = candidate;
                valueLeft = value;
            }
            previousValue = value;
        }
        return false;
    };

    std::vector<double> roots;
    auto isolate = [&](auto&& self, double bracketLeft, int leftVariations,
                       double bracketRight, int rightVariations) -> void {
        const int count = leftVariations - rightVariations;
        if (count <= 0)
        {
            return;
        }
        if (count == 1)
        {
            double root = 0.0;
            if (refine(bracketLeft, bracketRight, root))
            {
                roots.push_back(root);
                return;
            }
            for (int iteration = 0; iteration < maximumIterations; ++iteration)
            {
                const double midpoint = (bracketLeft + bracketRight) * 0.5;
                const int midpointVariations = variations(midpoint);
                const double width = bracketRight - bracketLeft;
                if ((std::abs(midpoint) > rootTolerance && std::abs(width / midpoint) < rootTolerance) ||
                    (std::abs(midpoint) <= rootTolerance && std::abs(width) < rootTolerance))
                {
                    roots.push_back(midpoint);
                    return;
                }
                if (midpointVariations == rightVariations)
                {
                    bracketRight = midpoint;
                }
                else
                {
                    bracketLeft = midpoint;
                    leftVariations = midpointVariations;
                }
            }
            roots.push_back((bracketLeft + bracketRight) * 0.5);
            return;
        }
        for (int iteration = 0; iteration < maximumIterations; ++iteration)
        {
            const double midpoint = (bracketLeft + bracketRight) * 0.5;
            const int midpointVariations = variations(midpoint);
            if (midpointVariations == leftVariations)
            {
                bracketLeft = midpoint;
                continue;
            }
            if (midpointVariations == rightVariations)
            {
                bracketRight = midpoint;
                continue;
            }
            self(self, bracketLeft, leftVariations, midpoint, midpointVariations);
            self(self, midpoint, midpointVariations, bracketRight, rightVariations);
            return;
        }
        for (int i = 0; i < count; ++i)
        {
            roots.push_back((bracketLeft + bracketRight) * 0.5);
        }
    };
    isolate(isolate, left, negativeInfinity, right, positiveInfinity);
    return roots;
}

} // namespace

std::vector<plamatrix::Matrix3d> fivePointEssentialCandidates(
    const std::array<placamera::Vector3, 5>& first,
    const std::array<placamera::Vector3, 5>& second)
{
    plamatrix::Matrix<double, 5, 9> design;
    for (int row = 0; row < 5; ++row)
    {
        const auto& x = first[static_cast<std::size_t>(row)];
        const auto& y = second[static_cast<std::size_t>(row)];
        const double values[9]{y[0] * x[0], y[0] * x[1], y[0] * x[2],
                               y[1] * x[0], y[1] * x[1], y[1] * x[2],
                               y[2] * x[0], y[2] * x[1], y[2] * x[2]};
        for (int column = 0; column < 9; ++column)
        {
            design(row, column) = values[column];
        }
    }
    // The reference implementation transposes the 5x9 design and extracts
    // the last four columns of the complete left factor.  For a rank-deficient
    // wide matrix this is numerically more stable than asking for full V on
    // the wide input and also preserves the target's null-space orientation.
    plamatrix::Matrix<double, 9, 5> transposed;
    for (int row = 0; row < 5; ++row)
    {
        for (int column = 0; column < 9; ++column)
        {
            transposed(column, row) = design(row, column);
        }
    }
    const auto decomposition = transposed.jacobiSvd<plamatrix::ComputeFullU>();
    if (decomposition.info() != plamatrix::Success)
    {
        return {};
    }
    const auto& fullU = decomposition.matrixU();
    std::array<std::array<double, 9>, 4> basis{};
    for (std::size_t component = 0; component < 4; ++component)
    {
        for (std::size_t entry = 0; entry < 9; ++entry)
        {
            basis[component][entry] = fullU(static_cast<plamatrix::Index>(entry),
                                            static_cast<plamatrix::Index>(5 + component));
        }
    }

    std::array<std::array<TargetLinearPolynomial, 3>, 3> e{};
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            const std::size_t index = row * 3 + column;
            e[row][column] = {{basis[3][index], basis[0][index], basis[1][index], basis[2][index]}};
        }
    }
    std::array<std::array<TargetQuadraticPolynomial, 3>, 3> eet{};
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            for (std::size_t k = 0; k < 3; ++k)
            {
                const auto product = targetLinearProduct(e[row][k], e[column][k]);
                for (std::size_t coefficient = 0; coefficient < 10; ++coefficient)
                {
                    eet[row][column][coefficient] += product[coefficient];
                }
            }
        }
    }
    TargetQuadraticPolynomial trace{};
    for (std::size_t diagonal = 0; diagonal < 3; ++diagonal)
    {
        for (std::size_t coefficient = 0; coefficient < 10; ++coefficient)
        {
            trace[coefficient] += eet[diagonal][diagonal][coefficient];
        }
    }
    std::array<std::array<TargetQuadraticPolynomial, 3>, 3> q = eet;
    for (std::size_t diagonal = 0; diagonal < 3; ++diagonal)
    {
        for (std::size_t coefficient = 0; coefficient < 10; ++coefficient)
        {
            q[diagonal][diagonal][coefficient] -= 0.5 * trace[coefficient];
        }
    }

    std::array<Polynomial, 10> equations{};
    std::size_t equation = 0;
    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            Polynomial value{};
            for (std::size_t k = 0; k < 3; ++k)
            {
                const Polynomial product = targetQuadraticLinearProduct(q[row][k], e[k][column]);
                for (std::size_t coefficient = 0; coefficient < 20; ++coefficient)
                {
                    value[coefficient] += product[coefficient];
                }
            }
            equations[equation++] = value;
        }
    }
    const auto minor20 = [&] {
        auto value = targetLinearProduct(e[0][1], e[1][2]);
        const auto subtract = targetLinearProduct(e[0][2], e[1][1]);
        for (std::size_t i = 0; i < value.size(); ++i)
        {
            value[i] -= subtract[i];
        }
        return value;
    }();
    const auto minor21 = [&] {
        auto value = targetLinearProduct(e[0][2], e[1][0]);
        const auto subtract = targetLinearProduct(e[0][0], e[1][2]);
        for (std::size_t i = 0; i < value.size(); ++i)
        {
            value[i] -= subtract[i];
        }
        return value;
    }();
    const auto minor22 = [&] {
        auto value = targetLinearProduct(e[0][0], e[1][1]);
        const auto subtract = targetLinearProduct(e[0][1], e[1][0]);
        for (std::size_t i = 0; i < value.size(); ++i)
        {
            value[i] -= subtract[i];
        }
        return value;
    }();
    const Polynomial det20 = targetQuadraticLinearProduct(minor20, e[2][0]);
    const Polynomial det21 = targetQuadraticLinearProduct(minor21, e[2][1]);
    const Polynomial det22 = targetQuadraticLinearProduct(minor22, e[2][2]);
    for (std::size_t coefficient = 0; coefficient < 20; ++coefficient)
    {
        equations[9][coefficient] = det20[coefficient] + det21[coefficient] + det22[coefficient];
    }

    std::array<std::array<double, 20>, 10> elimination{};
    for (std::size_t row = 0; row < 10; ++row)
    {
        elimination[row] = equations[row];
    }
    eliminate(elimination);

    auto relation = [&](std::size_t zRow, std::size_t baseRow, std::size_t column,
                        std::size_t count) {
        ZPolynomial result{};
        for (std::size_t degree = 0; degree < count; ++degree)
        {
            result[degree] += elimination[zRow][column + degree];
            result[degree + 1] -= elimination[baseRow][column + degree];
        }
        return result;
    };
    auto multiply = [](const ZPolynomial& left, const ZPolynomial& right) {
        ZPolynomial result{};
        for (std::size_t i = 0; i < result.size(); ++i)
        {
            for (std::size_t j = 0; i + j < result.size(); ++j)
            {
                result[i + j] += left[i] * right[j];
            }
        }
        return result;
    };
    auto addScaled = [](ZPolynomial left, const ZPolynomial& right, double scale) {
        for (std::size_t i = 0; i < left.size(); ++i)
        {
            left[i] += scale * right[i];
        }
        return left;
    };
    const std::array<ZPolynomial, 3> linearX{{relation(4, 5, 10, 3),
                                               relation(6, 7, 10, 3),
                                               relation(8, 9, 10, 3)}};
    const std::array<ZPolynomial, 3> linearY{{relation(4, 5, 13, 3),
                                               relation(6, 7, 13, 3),
                                               relation(8, 9, 13, 3)}};
    const std::array<ZPolynomial, 3> constant{{relation(4, 5, 16, 4),
                                                relation(6, 7, 16, 4),
                                                relation(8, 9, 16, 4)}};
    const ZPolynomial denominator = addScaled(multiply(linearX[0], linearY[1]),
                                              multiply(linearY[0], linearX[1]), -1.0);
    const ZPolynomial numeratorX = addScaled(multiply(linearY[0], constant[1]),
                                             multiply(constant[0], linearY[1]), -1.0);
    const ZPolynomial numeratorY = addScaled(multiply(constant[0], linearX[1]),
                                             multiply(linearX[0], constant[1]), -1.0);
    ZPolynomial rootPolynomial = addScaled(multiply(numeratorX, linearX[2]),
                                           multiply(numeratorY, linearY[2]), 1.0);
    rootPolynomial = addScaled(std::move(rootPolynomial), multiply(denominator, constant[2]), 1.0);
    const std::vector<double> roots = realRoots(std::vector<double>(rootPolynomial.begin(), rootPolynomial.end()));

    auto evaluateZ = [](const ZPolynomial& polynomial, double z) {
        double power = 1.0;
        double value = 0.0;
        for (double coefficient : polynomial)
        {
            value += coefficient * power;
            power *= z;
        }
        return value;
    };
    std::vector<plamatrix::Matrix3d> candidates;
    for (double z : roots)
    {
        const double divisor = evaluateZ(denominator, z);
        if (!std::isfinite(divisor) || std::abs(divisor) <= 1.0e-12)
        {
            continue;
        }
        const double x = evaluateZ(numeratorX, z) / divisor;
        const double y = evaluateZ(numeratorY, z) / divisor;
        if (!std::isfinite(x) || !std::isfinite(y))
        {
            continue;
        }
        plamatrix::Matrix3d candidate;
        for (std::size_t entry = 0; entry < 9; ++entry)
        {
            candidate(static_cast<int>(entry / 3), static_cast<int>(entry % 3)) =
                basis[0][entry] * x + basis[1][entry] * y + basis[2][entry] * z + basis[3][entry];
        }
        if (candidate.allFinite())
        {
            candidates.push_back(candidate);
        }
    }
    return candidates;
}

} // namespace plasfm::initialization
