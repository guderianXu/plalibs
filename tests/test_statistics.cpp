#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        void minMaxTests()
        {
            using namespace placv;
            const auto check_type = []<typename T>()
            {
                Image image({5, 3, 2, pixelTypeOf<T>()});
                auto roi = image.view().subview({1, 1, 3, 1});
                const T samples[] = {4, 20, 1, 30, 4, 10};
                std::copy(std::begin(samples), std::end(samples), roi.row<T>(0).begin());
                const auto extrema = minMax(roi);
                const auto moments = statistics(roi);
                require(extrema.size() == 2 && extrema[0].count == 3 && extrema[0].minimum == 1 &&
                            extrema[0].maximum == 4 && extrema[0].minimumPosition.x == 1 &&
                            extrema[0].maximumPosition.x == 0 && extrema[0].maximumPosition.y == 0,
                        "Multiband minimum/maximum and first ties failed");
                require(extrema[1].count == 3 && extrema[1].minimum == 10 && extrema[1].maximum == 30 &&
                            extrema[1].minimumPosition.x == 2 && extrema[1].maximumPosition.x == 1,
                        "Multiband extremum positions failed");
                require(moments[0].mean == 3 && moments[1].mean == 20 &&
                            std::abs(moments[1].standardDeviation - std::sqrt(200.0 / 3)) < 1e-12,
                        "Multiband stable statistics failed");
            };
            check_type.template operator()<std::uint8_t>();
            check_type.template operator()<std::int8_t>();
            check_type.template operator()<std::uint16_t>();
            check_type.template operator()<std::int16_t>();
            check_type.template operator()<std::uint32_t>();
            check_type.template operator()<std::int32_t>();
            check_type.template operator()<float>();
            check_type.template operator()<double>();

            const double nan = std::numeric_limits<double>::quiet_NaN();
            Image image({3, 1, 1, PixelType::Float64});
            image.at<double>(0, 0) = nan;
            image.at<double>(1, 0) = 5;
            image.at<double>(2, 0) = nan;
            StatisticsOptions options;
            options.noData = nan;
            options.ignoreNonFinite = false;
            require(minMax(image.view(), options)[0].count == 1 && statistics(image.view(), options)[0].mean == 5,
                    "NaN NoData must be excluded before strict finite validation");
            options.noData.reset();
            throws<placv::ComputationError>([&] { minMax(image.view(), options); });
            options.ignoreNonFinite = true;
            options.noData = 5;
            const auto empty = minMax(image.view(), options)[0];
            require(empty.count == 0 && std::isnan(empty.minimum) && std::isnan(empty.maximum),
                    "Empty min/max selection must contain NaN extrema");
            Image empty_image;
            throws<placv::ArgumentError>([&] { minMax(empty_image.view()); });
        }

        void normalizeDestinationTests()
        {
            using namespace placv;
            const double limit = std::numeric_limits<double>::max();
            const double nan = std::numeric_limits<double>::quiet_NaN();
            Image image({5, 4, 2, PixelType::Float64});
            auto roi = image.view().subview({1, 1, 3, 2});
            const double samples[] = {-limit, limit, 0, 0, limit, -limit};
            for (std::size_t y = 0; y < 2; ++y)
            {
                std::copy(std::begin(samples), std::end(samples), roi.row<double>(y).begin());
            }
            const auto extrema = minMax(roi);
            require(extrema[0].minimum == -limit && extrema[0].maximum == limit && extrema[0].count == 6,
                    "Finite extreme values must remain valid for min/max");
            auto values = normalizeMinMax(roi, -limit, limit, PixelType::Float64);
            require(values.at<double>(0, 0, 0) == -limit && values.at<double>(1, 0, 0) == 0 &&
                        values.at<double>(2, 0, 0) == limit && values.at<double>(0, 0, 1) == limit &&
                        values.at<double>(2, 0, 1) == -limit,
                    "Normalization overflowed extreme input/output spans");
            Image mask_image({6, 5, 1, PixelType::UInt8});
            auto mask = mask_image.view().subview({2, 2, 3, 2});
            std::fill(mask.row<std::uint8_t>(0).begin(), mask.row<std::uint8_t>(0).end(), std::uint8_t{1});
            StatisticsOptions options;
            options.mask = mask;
            Image output({7, 5, 2, PixelType::Float32});
            std::fill(output.samples<float>().begin(), output.samples<float>().end(), 17.0f);
            auto target = output.view().subview({2, 1, 3, 2});
            normalizeMinMax(roi, target, -1, 1, options);
            require(target.at<float>(0, 0, 0) == -1 && target.at<float>(1, 0, 0) == 0 &&
                        target.at<float>(2, 0, 0) == 1 && target.at<float>(0, 0, 1) == 1 &&
                        std::isnan(target.at<float>(1, 1, 1)),
                    "Masked strided destination normalization failed");
            require(output.at<float>(1, 1, 0) == 17 && output.at<float>(5, 1, 0) == 17 &&
                        output.at<float>(2, 0, 0) == 17 && output.at<float>(2, 3, 0) == 17,
                    "Normalization modified pixels outside destination ROI");

            Image tiny({3, 1, 1, PixelType::Float64});
            const double denorm = std::numeric_limits<double>::denorm_min();
            tiny.at<double>(0, 0) = denorm;
            tiny.at<double>(1, 0) = 2 * denorm;
            tiny.at<double>(2, 0) = 3 * denorm;
            const auto tiny_output = normalizeMinMax(tiny.view(), 0, 1, PixelType::Float64);
            require(tiny_output.at<double>(0, 0) == 0 && tiny_output.at<double>(1, 0) == 0.5 &&
                        tiny_output.at<double>(2, 0) == 1,
                    "Subnormal range normalization lost precision");
            Image byte_output({3, 1, 1, PixelType::UInt8});
            std::fill(byte_output.samples<std::uint8_t>().begin(),
                      byte_output.samples<std::uint8_t>().end(),
                      std::uint8_t{42});
            StatisticsOptions strict;
            strict.ignoreNonFinite = false;
            tiny.at<double>(2, 0) = nan;
            throws<placv::ComputationError>([&] { normalizeMinMax(tiny.view(), byte_output.view(), 0, 255, strict); });
            require(std::all_of(byte_output.samples<std::uint8_t>().begin(),
                                byte_output.samples<std::uint8_t>().end(),
                                [](auto sample) { return sample == 42; }),
                    "Normalization changed output before a selected non-finite error");
            strict.noData = nan;
            normalizeMinMax(tiny.view(), byte_output.view(), 1, 255, strict);
            require(byte_output.at<std::uint8_t>(0, 0) == 1 && byte_output.at<std::uint8_t>(1, 0) == 255 &&
                        byte_output.at<std::uint8_t>(2, 0) == 0,
                    "NaN NoData normalization failed with strict finite selection");

            throws<placv::ArgumentError>([&] { normalizeMinMax(roi, roi, 0, 1); });
            require(roi.at<double>(0, 0) == -limit, "Aliased normalization changed source before rejecting");
            auto overlap = image.view().subview({2, 1, 3, 2});
            throws<placv::ArgumentError>([&] { normalizeMinMax(roi, overlap, 0, 1); });
            StatisticsOptions alias_options;
            alias_options.mask = byte_output.view();
            throws<placv::ArgumentError>([&]
                                         { normalizeMinMax(tiny.view(), byte_output.view(), 0, 255, alias_options); });
            require(byte_output.at<std::uint8_t>(0, 0) == 1 && byte_output.at<std::uint8_t>(1, 0) == 255,
                    "Mask/output alias rejection must precede writes");
            throws<placv::ArgumentError>([&] { normalizeMinMax(roi, byte_output.view(), 0, 255); });
            throws<placv::ArgumentError>([&] { normalizeMinMax(tiny.view(), byte_output.view(), 2, 1); });
        }
    } // namespace

    void statisticsTests()
    {
        using namespace placv;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        Image parent({5, 4, 1, PixelType::Float64});
        auto roi = parent.view().subview({1, 1, 3, 2});
        const double row0[] = {10, nan, -999};
        const double row1[] = {20, inf, 10};
        std::copy(std::begin(row0), std::end(row0), roi.row<double>(0).begin());
        std::copy(std::begin(row1), std::end(row1), roi.row<double>(1).begin());
        Image mask_parent({6, 5, 1, PixelType::UInt8});
        auto mask = mask_parent.view().subview({2, 2, 3, 2});
        std::fill(mask.row<std::uint8_t>(0).begin(), mask.row<std::uint8_t>(0).end(), std::uint8_t{255});
        std::fill(mask.row<std::uint8_t>(1).begin(), mask.row<std::uint8_t>(1).end(), std::uint8_t{1});
        StatisticsOptions options;
        options.mask = mask;
        options.noData = -999;
        const auto stats = statistics(roi, options)[0];
        require(stats.count == 3 && stats.minimum == 10 && stats.maximum == 20,
                "Mask/NoData/nonfinite selection failed");
        require(std::abs(stats.mean - 40.0 / 3) < 1e-12 &&
                    std::abs(stats.standardDeviation - std::sqrt(200.0 / 9)) < 1e-12,
                "Selected population moments failed");
        require(stats.minimumPosition.x == 0 && stats.minimumPosition.y == 0 && stats.maximumPosition.y == 1,
                "First tie position failed");
        auto normalized = normalizeMinMax(roi, 0, 65535, PixelType::UInt16, options);
        require(normalized.at<std::uint16_t>(0, 1) == 65535 && normalized.at<std::uint16_t>(2, 0) == 0,
                "Masked integer normalization failed");
        auto floats = normalizeMinMax(roi, -1, 1, PixelType::Float32, options);
        require(floats.at<float>(0, 0) == -1 && floats.at<float>(0, 1) == 1 && std::isnan(floats.at<float>(2, 0)),
                "Float normalization invalid sample failed");
        options.ignoreNonFinite = false;
        throws<placv::ComputationError>([&] { statistics(roi, options); });
        mask.at<std::uint8_t>(1, 0) = 0;
        mask.at<std::uint8_t>(1, 1) = 0;
        require(statistics(roi, options)[0].count == 3, "Unselected NaN/Inf should not throw");
        for (std::size_t y = 0; y < 2; ++y)
        {
            std::fill(mask.row<std::uint8_t>(y).begin(), mask.row<std::uint8_t>(y).end(), std::uint8_t{0});
        }
        const auto no_samples = statistics(roi, options)[0];
        require(no_samples.count == 0 && std::isnan(no_samples.mean) && std::isnan(no_samples.minimum),
                "Empty statistics contract failed");
        auto no_output = normalizeMinMax(roi, 0, 1, PixelType::Float64, options);
        require(std::all_of(no_output.samples<double>().begin(),
                            no_output.samples<double>().end(),
                            [](double value) { return std::isnan(value); }),
                "Empty normalization contract failed");

        Image constant({3, 1, 1, PixelType::Float64});
        std::fill(constant.samples<double>().begin(), constant.samples<double>().end(), 1e12);
        require(statistics(constant.view())[0].standardDeviation == 0, "Constant variance failed");
        require(normalizeMinMax(constant.view(), 7, 10, PixelType::UInt8).at<std::uint8_t>(0, 0) == 7,
                "Constant normalization must use lower bound");
        constant.at<double>(1, 0) += 1;
        constant.at<double>(2, 0) += 2;
        require(std::abs(statistics(constant.view())[0].standardDeviation - std::sqrt(2.0 / 3)) < 1e-12,
                "Statistics lost small variance on large offset");
        constant.at<double>(0, 0) = std::numeric_limits<double>::max();
        constant.at<double>(1, 0) = -std::numeric_limits<double>::max();
        throws<placv::ResourceError>([&] { statistics(constant.view()); });
        Image empty;
        throws<placv::ArgumentError>([&] { statistics(empty.view()); });
        throws<placv::ArgumentError>([&] { normalizeMinMax(roi, 1, 0, PixelType::Float32); });
        throws<placv::ArgumentError>([&] { normalizeMinMax(roi, 0, inf, PixelType::Float32); });
        options.mask = constant.view();
        throws<placv::ArgumentError>([&] { statistics(roi, options); });
        minMaxTests();
        normalizeDestinationTests();
    }
} // namespace test
