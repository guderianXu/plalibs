#pragma once

#include "placamera/frame_kernel.h"
#include "placamera/result.h"

#include <cstddef>
#include <vector>

namespace placamera
{
    /** Conjugate points on the same focal plane, in millimetres about the
     * effective principal point. X points right and Y up. For equidistant
     * cameras the ideal radius is focal length times incidence angle.
     */
    struct DistortionSample
    {
        kernel::Point2 observedMm{};
        kernel::Point2 idealMm{};
    };

    /** Physical observed-to-ideal correction, in BrownConradyAffine file order.
     * Radial terms use mm^-2, mm^-4, mm^-6, decentring terms use mm^-1.
     * ap1*x + ap2*y is added to the first coordinate only.
     */
    struct BrownConradyAffine
    {
        double k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0, ap1 = 0, ap2 = 0;
    };

    struct DistortionFit
    {
        BrownConradyAffine coefficients;
        double scaledConditionNumber = 0; ///< Largest/smallest singular value after column scaling.
    };

    /** Euclidean residuals in pixels. The 95th percentile interpolates at 0.95*(n-1). */
    struct RadialErrors
    {
        double rmsePixels = 0, p95Pixels = 0, maxPixels = 0;
    };

    struct DistortionStatistics
    {
        std::size_t sampleCount = 0;
        RadialErrors observationToIdeal;
        RadialErrors idealToObservation;
        RadialErrors zeroDistortion;
    };

    /** Fit all seven coefficients by scaled least squares. The point set must
     * span seven independent columns. Neither focal length nor pose is fitted.
     */
    Result<DistortionFit> fitBrownConradyAffine(const std::vector<DistortionSample>& samples);

    /** Score any nonempty training or independent sample set. A non-finite
     * residual, singular inverse or failed iteration invalidates the whole report.
     */
    Result<DistortionStatistics> measureBrownConradyAffine(const std::vector<DistortionSample>& samples,
                                                         const BrownConradyAffine& coefficients,
                                                         double pixelSizeMm);
}
