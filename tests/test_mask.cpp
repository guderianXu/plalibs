#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        void expectMask(const Image& mask, std::initializer_list<std::uint8_t> expected)
        {
            require(mask.pixelType() == PixelType::UInt8 && mask.bands() == 1 &&
                        mask.info().colorModel == ColorModel::Gray,
                    "Mask layout must be UInt8/Gray/single-band");
            require(mask.samples<std::uint8_t>().size() == expected.size() &&
                        std::equal(expected.begin(), expected.end(), mask.samples<std::uint8_t>().begin()),
                    "Unexpected mask values");
            require(mask.metadata().bands.empty() && mask.metadata().attributes.empty(), "Mask inherited metadata");
        }

        template <typename T> void typedThreshold()
        {
            Image source(3, 1, pixelTypeOf<T>());
            source.at<T>(0, 0) = static_cast<T>(0);
            source.at<T>(1, 0) = static_cast<T>(10);
            source.at<T>(2, 0) = static_cast<T>(20);
            expectMask(thresholdMask(source, 10), {0, 0, 255});
            expectMask(thresholdMask(source, 10, ThresholdMode::BinaryInverse), {255, 255, 0});
            expectMask(validMask(source, 10), {255, 0, 255});
            expectMask(thresholdMask(source.clone(), 10.5), {0, 0, 255});
            expectMask(validMask(source.clone(), 10), {255, 0, 255});
        }

        void metadataValidity()
        {
            Image source(4, 1, PixelType::Float64, 2);
            const double values[] = {10, 20, -9999, 30, 40, -8888, 50, 60};
            std::copy(std::begin(values), std::end(values), source.samples<double>().begin());
            ImageMetadata metadata;
            metadata.bands.resize(2);
            metadata.bands[0].noData = -9999;
            metadata.bands[1].noData = -8888;
            metadata.bands[0].scale = 2;
            metadata.bands[0].offset = 7;
            source.setMetadata(metadata);
            expectMask(validMask(source), {255, 0, 0, 255});
            expectMask(validMask(std::as_const(source)), {255, 0, 0, 255});
            expectMask(validMask(source.clone()), {255, 0, 0, 255});
            expectMask(validMask(source, -9999), {255, 0, 255, 255});
            expectMask(validMask(source.view()), {255, 255, 255, 255});
            expectMask(validMask(source.view(), -8888), {255, 255, 0, 255});
            Image mask = validMask(source);
            StatisticsOptions options;
            options.mask = mask.view();
            const std::vector<BandStatistics> result = statistics(source, options);
            require(result[0].count == 2 && result[1].count == 2 && result[0].mean == 30 && result[1].mean == 40,
                    "Whole-pixel validity was not honored by statistics");
            // Consumers accept any nonzero byte, not just canonical 255.
            mask.at<std::uint8_t>(0, 0) = 1;
            mask.at<std::uint8_t>(3, 0) = 128;
            require(statistics(source, options)[0].mean == 30, "Noncanonical nonzero mask was rejected");
            const double lower[] = {0, 0};
            const double upper[] = {100, 100};
            Image combined = bitwiseAnd(mask, inRange(source, lower, upper));
            options.mask = combined.view();
            require(statistics(source, options)[0].count == 2, "inRange mask composition failed");
        }

        void nonFinite()
        {
            Image source(5, 1, PixelType::Float64);
            const double values[] = {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity(),
                                     -9999,
                                     10};
            std::copy(std::begin(values), std::end(values), source.samples<double>().begin());
            expectMask(validMask(source, -9999), {0, 0, 0, 0, 255});
            expectMask(validMask(source, values[0]), {0, 0, 0, 255, 255});
            expectMask(thresholdMask(source, 0), {0, 0, 0, 0, 255});
            expectMask(thresholdMask(source, 0, ThresholdMode::BinaryInverse), {0, 0, 0, 255, 0});
            Image invalid(2, 1, PixelType::Float32);
            std::fill(invalid.samples<float>().begin(), invalid.samples<float>().end(), -9999.0F);
            Image mask = validMask(invalid, -9999);
            expectMask(mask, {0, 0});
            StatisticsOptions options;
            options.mask = mask.view();
            const BandStatistics result = statistics(invalid, options)[0];
            require(result.count == 0 && std::isnan(result.mean), "All-invalid mask statistics changed");
        }

        void outputsAndErrors()
        {
            Image source(5, 3, PixelType::UInt16);
            std::fill(
                source.samples<std::uint16_t>().begin(), source.samples<std::uint16_t>().end(), std::uint16_t{60000});
            source.at<std::uint16_t>(2, 1) = 0;
            ConstImageView roi = source.view({1, 1, 3, 2});
            Image output({3, 2, 1, PixelType::UInt8, ColorModel::Gray});
            const std::uint8_t* storage = output.samples<std::uint8_t>().data();
            ImageMetadata metadata;
            metadata.attributes["marker"] = "clear";
            output.setMetadata(metadata);
            validMask(roi, output, 0);
            require(output.samples<std::uint8_t>().data() == storage, "Mask output storage was not reused");
            expectMask(output, {255, 0, 255, 255, 255, 255});
            thresholdMask(roi, output, 50000);
            expectMask(output, {255, 0, 255, 255, 255, 255});
            Image target({5, 4, 1, PixelType::UInt8, ColorModel::Gray});
            std::fill(target.samples<std::uint8_t>().begin(), target.samples<std::uint8_t>().end(), std::uint8_t{7});
            validMask(roi, target.view({1, 1, 3, 2}), 0);
            require(target.at<std::uint8_t>(0, 1) == 7 && target.at<std::uint8_t>(4, 2) == 7 &&
                        target.at<std::uint8_t>(2, 1) == 0 && target.at<std::uint8_t>(1, 2) == 255,
                    "Strided mask destination wrote outside ROI");
            thresholdMask(roi, target.view({1, 1, 3, 2}), 50000, ThresholdMode::BinaryInverse);
            require(target.at<std::uint8_t>(2, 1) == 255 && target.at<std::uint8_t>(1, 2) == 0,
                    "Strided threshold mask failed");
            throws<placv::ArgumentError>([&] { thresholdMask(roi, output, 1, ThresholdMode::Truncate); });
            throws<placv::ArgumentError>([&] { thresholdMask(roi, output, std::numeric_limits<double>::infinity()); });
            expectMask(output, {255, 0, 255, 255, 255, 255});
            throws<placv::ArgumentError>([&] { validMask(output, output); });
            throws<placv::ArgumentError>([&] { thresholdMask(output, output.view(), 1); });
            throws<placv::ArgumentError>([&] { validMask(Image{}, output); });
            throws<placv::ArgumentError>([&] { thresholdMask(Image(2, 1, PixelType::UInt16, 2), 1); });
            Image wrong_mask(3, 2, PixelType::UInt16);
            StatisticsOptions options;
            options.mask = wrong_mask.view();
            throws<placv::ArgumentError>([&] { statistics(roi, options); });
            Image wrong_size(2, 2);
            options.mask = wrong_size.view();
            throws<placv::ArgumentError>([&] { statistics(roi, options); });
        }

        void rawOperatorContract()
        {
            Image source(3, 1, PixelType::Float64);
            source.samples<double>()[0] = 10;
            source.samples<double>()[1] = -9999;
            source.samples<double>()[2] = 10;
            ImageMetadata metadata;
            metadata.bands.resize(1);
            metadata.bands[0].noData = -9999;
            source.setMetadata(metadata);
            expectMask(validMask(source), {255, 0, 255});
            Image blurred = gaussianBlur(source, 3, 1);
            require(blurred.at<double>(0, 0) < 0, "Raw filter silently interpreted metadata NoData");
            Image scaled = resize(source, {5, 1});
            require(scaled.at<double>(1, 0) < 0, "Raw resampling silently interpreted metadata NoData");
            Image binary = threshold(source, 0);
            require(binary.pixelType() == PixelType::Float64, "threshold stopped preserving input type");
        }
    } // namespace

    void maskTests()
    {
        typedThreshold<std::uint8_t>();
        typedThreshold<std::int8_t>();
        typedThreshold<std::uint16_t>();
        typedThreshold<std::int16_t>();
        typedThreshold<std::uint32_t>();
        typedThreshold<std::int32_t>();
        typedThreshold<float>();
        typedThreshold<double>();
        metadataValidity();
        nonFinite();
        outputsAndErrors();
        rawOperatorContract();
    }
} // namespace test
