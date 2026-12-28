#include "placamera/distortion_fit.h"

#include <plamatrix/dense/matrix.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace placamera
{
    namespace
    {
        bool finite(kernel::Point2 p) { return std::isfinite(p.x) && std::isfinite(p.y); }

        // Use the Y-up millimetre plane as kernel coordinates. The inverse
        // checks its residual in pixels, so its scale is pixels per millimetre.
        kernel::Lens physicalLens(const BrownConradyAffine& c, double pitch)
        {
            kernel::Lens lens;
            lens.fx = lens.fy = 1 / pitch;
            lens.mapping = kernel::Mapping::ObservedToIdeal;
            auto& d = lens.brown;
            d.field = kernel::Field::Metashape;
            d.k1 = c.k1;
            d.k2 = c.k2;
            d.k3 = c.k3;
            d.p1 = c.p1;
            d.p2 = c.p2;
            d.affineX = c.ap1;
            d.affineY = c.ap2;
            return lens;
        }

        struct Errors
        {
            std::vector<double> values;
            double norm = 0;
            double maximum = 0;

            bool append(kernel::Point2 a, kernel::Point2 b, double pitch)
            {
                const double error = std::hypot(a.x - b.x, a.y - b.y) / pitch;
                if (!std::isfinite(error)) return false;
                values.push_back(error);
                norm = std::hypot(norm, error);
                maximum = std::max(maximum, error);
                return std::isfinite(norm);
            }

            RadialErrors summarize()
            {
                const double index = .95 * static_cast<double>(values.size() - 1);
                const auto lower = static_cast<std::size_t>(index);
                auto mid = values.begin() + lower;
                std::nth_element(values.begin(), mid, values.end());
                const double a = *mid;
                const double b = mid + 1 == values.end() ? a : *std::min_element(mid + 1, values.end());
                return {norm / std::sqrt(static_cast<double>(values.size())), a + (index - lower)*(b - a), maximum};
            }
        };
    }

    Result<DistortionFit> fitBrownConradyAffine(const std::vector<DistortionSample>& samples)
    {
        using R = Result<DistortionFit>;
        constexpr int terms = 7;
        const auto rankFailure = [] {
            return R::failure(CameraErrorCode::InvalidDistortion,
                              "rank-deficient point pairs: sample multiple radii and azimuths");
        };
        if (samples.size() < 4) return rankFailure();
        if (samples.size() > static_cast<std::size_t>(std::numeric_limits<plamatrix::Index>::max()) / (2*terms))
            return R::failure(CameraErrorCode::InvalidArgument, "too many distortion samples");

        const auto rows = static_cast<plamatrix::Index>(2 * samples.size());
        plamatrix::MatrixXd design(rows, terms);
        plamatrix::VectorXd delta(rows);
        std::array<double, terms> scales{};
        plamatrix::Index row = 0;
        for (const auto& pair : samples)
        {
            if (!finite(pair.observedMm) || !finite(pair.idealMm))
                return R::failure(CameraErrorCode::InvalidArgument, "non-finite distortion sample");
            const auto [x, y] = pair.observedMm;
            const double q = x*x + y*y, q2 = q*q, q3 = q2*q, xy = 2*x*y;
            // Linear in k1,k2,k3,p1,p2,ap1,ap2. Both affine terms affect X only.
            const double u[terms] = {x*q, x*q2, x*q3, q + 2*x*x, xy, x, y};
            const double v[terms] = {y*q, y*q2, y*q3, xy, q + 2*y*y, 0, 0};
            for (int j = 0; j < terms; ++j)
            {
                design(row, j) = u[j];
                design(row+1, j) = v[j];
                scales[j] = std::hypot(scales[j], std::hypot(u[j], v[j]));
            }
            delta(row) = pair.idealMm.x - x;
            delta(row+1) = pair.idealMm.y - y;
            row += 2;
        }
        if (!delta.allFinite())
            return R::failure(CameraErrorCode::InvalidArgument, "distortion correction overflow");
        for (int j = 0; j < terms; ++j)
        {
            if (!std::isfinite(scales[j]))
                return R::failure(CameraErrorCode::InvalidArgument, "distortion basis overflow");
            if (scales[j] == 0) return rankFailure();
            for (plamatrix::Index i = 0; i < rows; ++i)
                design(i, j) /= scales[j];
        }

        // Thin factors bound storage for dense calibration grids. Use the same
        // relative cutoff as a double-precision least-squares solve on the scaled matrix.
        const auto svd = design.jacobiSvd<plamatrix::ComputeThinU | plamatrix::ComputeThinV>();
        if (svd.info() != plamatrix::Success)
            return R::failure(CameraErrorCode::NonConvergence, "distortion least squares did not converge");
        if (svd.rank() != terms) return rankFailure();
        const auto& singular = svd.singularValues();
        const double condition = singular(0) / singular(terms - 1);
        auto solution = svd.solve(delta);
        for (int j = 0; j < terms; ++j)
            solution(j) /= scales[j];
        if (!solution.allFinite() || !std::isfinite(condition))
            return R::failure(CameraErrorCode::NonConvergence, "non-finite distortion solution");
        return R::success({{solution(0), solution(1), solution(2), solution(3), solution(4),
                            solution(5), solution(6)}, condition});
    }

    Result<DistortionStatistics> measureBrownConradyAffine(const std::vector<DistortionSample>& samples,
                                                         const BrownConradyAffine& coefficients,
                                                         double pixelSizeMm)
    {
        using R = Result<DistortionStatistics>;
        if (samples.empty() || !(pixelSizeMm > 0) || !std::isfinite(pixelSizeMm) || !std::isfinite(1 / pixelSizeMm))
            return R::failure(CameraErrorCode::InvalidArgument, "expected samples and a positive pixel size");
        const auto lens = physicalLens(coefficients, pixelSizeMm);
        Errors forward, inverse, baseline;
        for (auto* group : {&forward, &inverse, &baseline}) group->values.reserve(samples.size());
        for (const auto& pair : samples)
        {
            if (!finite(pair.observedMm) || !finite(pair.idealMm))
                return R::failure(CameraErrorCode::InvalidArgument, "non-finite distortion sample");
            kernel::Point2 ideal{}, observed{};
            if (kernel::undistort(lens, pair.observedMm, ideal) != kernel::Status::Ok)
                return R::failure(CameraErrorCode::InvalidDistortion, "invalid distortion correction");
            if (kernel::distort(lens, pair.idealMm, observed) != kernel::Status::Ok)
                return R::failure(CameraErrorCode::NonConvergence, "inverse distortion did not converge");
            // A zero residual can end Newton before its first Jacobian test.
            // Apply the kernel's singularity criterion at the returned root too.
            const auto j = kernel::detail::derivative(lens.brown, observed.x, observed.y);
            const double det = j.xx*j.yy - j.xy*j.yx;
            if (!std::isfinite(det) || std::abs(det) < 1e-15)
                return R::failure(CameraErrorCode::InvalidDistortion, "singular inverse distortion");
            if (!forward.append(ideal, pair.idealMm, pixelSizeMm) ||
                !inverse.append(observed, pair.observedMm, pixelSizeMm) ||
                !baseline.append(pair.observedMm, pair.idealMm, pixelSizeMm))
                return R::failure(CameraErrorCode::InvalidArgument, "distortion residual overflow");
        }
        return R::success({samples.size(), forward.summarize(), inverse.summarize(), baseline.summarize()});
    }
}
