#include <cmath>
#include <limits>
#include <numeric>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T> void rangeHistogram()
        {
            Image parent(6, 4, pixelTypeOf<T>());
            const T values[] = {0, 1, 2, 3, 4, 8};
            for (std::size_t y = 0; y < parent.height(); ++y)
            {
                std::copy(std::begin(values), std::end(values), parent.row<T>(y).begin());
            }
            const ConstImageView roi = parent.view().subview({1, 1, 4, 2});
            Image mask_parent(7, 4);
            std::fill(mask_parent.samples<std::uint8_t>().begin(),
                      mask_parent.samples<std::uint8_t>().end(),
                      std::uint8_t{7});
            mask_parent.at<std::uint8_t>(2, 2) = 0;
            const ConstImageView mask = mask_parent.view().subview({1, 1, 4, 2});
            const Histogram result = histogram(roi, {.bins = 2, .lower = 1, .upper = 3, .mask = mask});
            require(result.counts == std::vector<std::uint64_t>{2, 1} && result.overflow == 4 &&
                        result.underflow == 0 && result.nonFinite == 0,
                    "Strided histogram/mask or half-open boundaries are incorrect");
        }

        void exactAndOtsu()
        {
            Image bytes(4, 1);
            const std::uint8_t values[] = {0, 0, 4, 4};
            std::copy(std::begin(values), std::end(values), bytes.samples<std::uint8_t>().begin());
            const Histogram counts = histogram(bytes);
            require(counts.counts.size() == 256 && counts.counts[0] == 2 && counts.counts[4] == 2 &&
                        otsuThreshold(counts) == 0 && otsuThreshold(bytes) == 0,
                    "Exact histogram/Otsu or earliest tie rule failed");
            Image output(4, 1);
            const std::byte* pointer = output.bytes().data();
            const double cutoff = thresholdOtsu(bytes, output);
            require(cutoff == 0 && output.bytes().data() == pointer && output.at<std::uint8_t>(0, 0) == 0 &&
                        output.at<std::uint8_t>(3, 0) == 255,
                    "Otsu must return cutoff and reuse destination in one call");
            require(thresholdOtsu(bytes, output.view(), 100, ThresholdMode::BinaryInverse) == cutoff &&
                        output.at<std::uint8_t>(0, 0) == 100 && output.at<std::uint8_t>(3, 0) == 0,
                    "Otsu view result or inverse mode failed");
            std::fill(bytes.samples<std::uint8_t>().begin(), bytes.samples<std::uint8_t>().end(), std::uint8_t{7});
            require(otsuThreshold(counts) == cutoff && otsuThreshold(bytes) == 0,
                    "Precomputed histogram must own its counts; constant Otsu returns lower");

            Image words(4, 1, PixelType::UInt16);
            words.at<std::uint16_t>(0, 0) = words.at<std::uint16_t>(1, 0) = 1000;
            words.at<std::uint16_t>(2, 0) = words.at<std::uint16_t>(3, 0) = 50000;
            ImageMetadata metadata;
            metadata.bands.resize(1);
            metadata.bands[0].noData = 1000;
            words.setMetadata(metadata);
            const Histogram word_counts = histogram(words);
            require(word_counts.counts.size() == 65536 && word_counts.counts[1000] == 2 &&
                        word_counts.counts[50000] == 2 && otsuThreshold(word_counts) == 1000,
                    "UInt16 must not be quantized or silently exclude NoData");
            require(thresholdOtsu(words, output, 65535) == 1000 && output.pixelType() == PixelType::UInt16 &&
                        output.at<std::uint16_t>(3, 0) == 65535,
                    "UInt16 Otsu precision or destination replacement failed");
            require(histogram(words.clone()).counts == word_counts.counts, "Temporary histogram input failed");
            Image valid = validMask(words);
            const Histogram masked = histogram(words, {.mask = valid.view()});
            require(masked.counts.size() == 65536 && masked.counts[1000] == 0 && masked.counts[50000] == 2 &&
                        masked.overflow == 0,
                    "Mask-only UInt16 options must preserve the full native range");
            Histogram quantized{{2, 0, 0, 2}, -4, 4};
            require(otsuThreshold(quantized) == -4, "Quantized Otsu must return the selected bucket's lower edge");
        }

        void nonfiniteAndFailures()
        {
            Image floats(7, 1, PixelType::Float64);
            const double values[] = {-1, 0, 1, 2, std::numeric_limits<double>::quiet_NaN(), INFINITY, -INFINITY};
            std::copy(std::begin(values), std::end(values), floats.samples<double>().begin());
            const Histogram result = histogram(floats, {.bins = 2, .lower = 0, .upper = 2});
            require(result.counts == std::vector<std::uint64_t>{1, 1} && result.underflow == 1 &&
                        result.overflow == 1 && result.nonFinite == 3,
                    "Histogram range and NaN/Inf accounting failed");
            Image large(2, 1, PixelType::UInt32);
            large.at<std::uint32_t>(1, 0) = UINT32_MAX;
            require(histogram(large, {.bins = 2, .lower = 0, .upper = 4294967296.0}).counts ==
                        std::vector<std::uint64_t>{1, 1},
                    "UInt32 endpoint was rounded or clipped");
            Image signed_values(2, 1, PixelType::Int32);
            signed_values.at<std::int32_t>(0, 0) = INT32_MIN;
            signed_values.at<std::int32_t>(1, 0) = INT32_MAX;
            require(histogram(signed_values, {.bins = 2, .lower = -2147483648.0, .upper = 2147483648.0}).counts ==
                        std::vector<std::uint64_t>{1, 1},
                    "Signed histogram endpoints failed");
            throws<ArgumentError>([&] { histogram(floats); });
            throws<ArgumentError>([&] { histogram(floats, {.bins = 0, .lower = 0, .upper = 2}); });
            throws<ArgumentError>([&] { histogram(floats, {.lower = 0}); });
            throws<ResourceError>([&] { histogram(floats, {.bins = SIZE_MAX, .lower = 0, .upper = 2}); });
            throws<ArgumentError>([&] { histogram(floats, {.lower = 2, .upper = 1}); });
            throws<ArgumentError>([&] { histogram(floats, {.upper = INFINITY}); });
            Image wrong_mask(7, 1, PixelType::UInt16);
            throws<ArgumentError>([&] { histogram(floats, {.mask = wrong_mask.view()}); });
            Image rgb(2, 1, PixelType::UInt8, 3);
            throws<ArgumentError>([&] { histogram(rgb); });
            Histogram empty;
            throws<ArgumentError>([&] { otsuThreshold(empty); });
            empty.counts = {0, 0};
            throws<ComputationError>([&] { otsuThreshold(empty); });
            empty.counts = {UINT64_MAX, 1};
            throws<ResourceError>([&] { otsuThreshold(empty); });
        }
    } // namespace

    void publicHistogramTests()
    {
        rangeHistogram<std::uint8_t>();
        rangeHistogram<std::int8_t>();
        rangeHistogram<std::uint16_t>();
        rangeHistogram<std::int16_t>();
        rangeHistogram<std::uint32_t>();
        rangeHistogram<std::int32_t>();
        rangeHistogram<float>();
        rangeHistogram<double>();
        exactAndOtsu();
        nonfiniteAndFailures();
    }
} // namespace test
