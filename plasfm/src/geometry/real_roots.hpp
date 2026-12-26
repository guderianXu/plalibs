#pragma once

#include <vector>

namespace plasfm::geometry::detail
{

// Deterministic real-root isolation for five-point and P3P polynomials.
// Coefficients are ordered by ascending power.
std::vector<double> realRoots(std::vector<double> coefficients);

} // namespace plasfm::geometry::detail
