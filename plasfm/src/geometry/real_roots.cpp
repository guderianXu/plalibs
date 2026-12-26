#include "real_roots.hpp"

#include <cmath>
#include <utility>

namespace plasfm::geometry::detail
{

namespace
{

double evaluate(const std::vector<double>& polynomial, double x)
{
    double value = polynomial.back();
    for (std::size_t i = polynomial.size() - 1; i-- > 0;)
    {
        value = value * x + polynomial[i];
    }
    return value;
}

} // namespace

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

} // namespace plasfm::geometry::detail
