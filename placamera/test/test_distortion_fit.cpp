#include <placamera/distortion_fit.h>
#include "result_assertions.h"

#include <cmath>
#include <limits>

namespace
{
    using namespace placamera;

    // Independent polynomial in physical film coordinates, not the fitted forward path.
    DistortionSample sample(double x, double y)
    {
        const double r2 = x*x + y*y;
        const double m = 1 - 2e-5*r2 + 3e-8*r2*r2 - 1e-11*r2*r2*r2;
        return {{x, y}, {x*m + 8e-5*(r2 + 2*x*x) - 8e-5*x*y + .001*x - .002*y,
                         y*m - 4e-5*(r2 + 2*y*y) + 16e-5*x*y}};
    }

    PT_TEST(DistortionFit, RecoversPhysicalCoefficientsOnSeparateGrid)
    {
        std::vector<DistortionSample> training, validation;
        for (int i = -3; i <= 3; ++i)
            for (int j = -3; j <= 3; ++j)
            {
                training.push_back(sample(i*5., j*4.));
                validation.push_back(sample(i*5.1 + .2, j*4.3 - .5));
            }
        const auto fit = fitBrownConradyAffine(training);
        PLACAMERA_ASSERT_OK(fit);
        PT_EXPECT_TRUE(fit->scaledConditionNumber > 1 && fit->scaledConditionNumber < 100);
        const auto& c = fit->coefficients;
        PT_EXPECT_NEAR(c.k1, -2e-5, 1e-16);
        PT_EXPECT_NEAR(c.k2, 3e-8, 1e-18);
        PT_EXPECT_NEAR(c.k3, -1e-11, 1e-20);
        PT_EXPECT_NEAR(c.p1, 8e-5, 1e-16);
        PT_EXPECT_NEAR(c.p2, -4e-5, 1e-16);
        PT_EXPECT_NEAR(c.ap1, .001, 1e-15);
        PT_EXPECT_NEAR(c.ap2, -.002, 1e-15);
        const auto report = measureBrownConradyAffine(validation, c, .01);
        PLACAMERA_ASSERT_OK(report);
        PT_EXPECT_EQ(report->sampleCount, validation.size());
        PT_EXPECT_TRUE(report->observationToIdeal.maxPixels < 1e-8);
        PT_EXPECT_TRUE(report->idealToObservation.maxPixels < 1e-8);
        PT_EXPECT_TRUE(report->zeroDistortion.maxPixels > 1);
    }

    PT_TEST(DistortionFit, InterpolatesRadialQuantilesAndUsesTheSpecifiedPitch)
    {
        const std::vector<DistortionSample> points{{{0,0}, {0,0}}, {{0,0}, {3,4}}, {{0,0}, {0,2}}};
        const auto errors = measureBrownConradyAffine(points, {}, .5);
        PLACAMERA_ASSERT_OK(errors);
        PT_EXPECT_NEAR(errors->observationToIdeal.rmsePixels, std::sqrt(116./3), 1e-12);
        PT_EXPECT_NEAR(errors->idealToObservation.p95Pixels, 9.4, 1e-12);
        PT_EXPECT_EQ(errors->zeroDistortion.maxPixels, 10.);
        BrownConradyAffine coefficients;
        coefficients.ap1 = .25;
        const auto one = measureBrownConradyAffine({{{2,0}, {4,0}}}, coefficients, .5);
        PLACAMERA_ASSERT_OK(one);
        PT_EXPECT_NEAR(one->observationToIdeal.p95Pixels, 3., 1e-13);
        PT_EXPECT_NEAR(one->idealToObservation.p95Pixels, 2.4, 1e-13);
    }

    PT_TEST(DistortionFit, AppliesNewtonToleranceInPixelsForSmallPhysicalCorrections)
    {
        BrownConradyAffine c;
        c.k1 = 5e-5;
        const auto report = measureBrownConradyAffine({{{1,0}, {1.00005,0}}}, c, .005);
        PLACAMERA_ASSERT_OK(report);
        PT_EXPECT_TRUE(report->idealToObservation.maxPixels < 1e-12);
    }

    PT_TEST(DistortionFit, RejectsSingularInverseEvenAtZeroResidual)
    {
        // X is identically zero. Newton starts at an exact root but there
        // are infinitely many observed points for that ideal point.
        BrownConradyAffine collapsed;
        collapsed.ap1 = -1;
        const auto report = measureBrownConradyAffine({{{0,1}, {0,1}}}, collapsed, .005);
        PT_EXPECT_FALSE(report);
    }

    PT_TEST(DistortionFit, RejectsUnderdeterminedRankDeficientAndNonFiniteInput)
    {
        std::vector<DistortionSample> points{sample(1,2), sample(2,3), sample(1,3)};
        PT_EXPECT_FALSE(fitBrownConradyAffine(points));
        points.clear();
        for (int i = 0; i < 32; ++i)
            points.push_back(sample(i, 0));
        PT_EXPECT_FALSE(fitBrownConradyAffine(points));
        points = {sample(3,4), sample(4,3), sample(4,-3), sample(-4,-3), sample(-3,4)};
        PT_EXPECT_FALSE(fitBrownConradyAffine(points));
        points.push_back(sample(1,1));
        points.push_back(sample(2,1));
        points.back().idealMm.y = std::numeric_limits<double>::infinity();
        PT_EXPECT_FALSE(fitBrownConradyAffine(points));
        PT_EXPECT_FALSE(measureBrownConradyAffine(points, {}, .005));
        PT_EXPECT_FALSE(measureBrownConradyAffine({}, {}, .005));
        PT_EXPECT_FALSE(measureBrownConradyAffine({sample(1,2)}, {}, 0));
        BrownConradyAffine singular;
        singular.ap1 = -1;
        PT_EXPECT_FALSE(measureBrownConradyAffine({sample(1,2)}, singular, .005));
    }
}
