#include <numeric>

#include "output.h"

namespace placv
{
    void detail::validateHistogram(ConstImageView source)
    {
        detail::validate(source);
        if (source.bands() != 1 || (source.pixelType() != PixelType::UInt8 && source.pixelType() != PixelType::UInt16))
        {
            throw ArgumentError("Histogram processing requires a single-band UInt8 or UInt16 image");
        }
    }
    void detail::validateBinaryMode(ThresholdMode mode)
    {
        if (mode != ThresholdMode::Binary && mode != ThresholdMode::BinaryInverse)
        {
            throw ArgumentError("Automatic thresholding supports Binary or BinaryInverse only");
        }
    }
    double thresholdOtsu(ConstImageView source, ImageView destination, double maximum, ThresholdMode mode)
    {
        detail::validateHistogram(source);
        detail::validateBinaryMode(mode);
        detail::finite(maximum);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        const double cutoff = otsuThreshold(source);
        threshold(source, destination, cutoff, maximum, mode);
        return cutoff;
    }
    double thresholdOtsu(ConstImageView source, Image& destination, double maximum, ThresholdMode mode)
    {
        double cutoff = 0;
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void { cutoff = thresholdOtsu(source, output, maximum, mode); });
        return cutoff;
    }
    Image thresholdOtsu(ConstImageView source, double maximum, ThresholdMode mode)
    {
        Image output;
        thresholdOtsu(source, output, maximum, mode);
        return output;
    }

    void adaptiveThreshold(ConstImageView source,
                           ImageView destination,
                           std::size_t block_size,
                           double offset,
                           AdaptiveMethod method,
                           double maximum,
                           ThresholdMode mode)
    {
        detail::validateHistogram(source);
        detail::validateKernel(block_size);
        detail::validateBinaryMode(mode);
        detail::finite(offset);
        detail::finite(maximum);
        if (block_size < 3 || (method != AdaptiveMethod::Mean && method != AdaptiveMethod::Gaussian))
        {
            throw ArgumentError("Adaptive threshold requires a block size >= 3 and a valid method");
        }
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        Image floating = convertTo(source, PixelType::Float64);
        const double sigma = .3 * ((static_cast<double>(block_size) - 1) * .5 - 1) + .8;
        Image local = method == AdaptiveMethod::Mean ? meanBlur(floating, block_size, BorderMode::Replicate)
                                                     : gaussianBlur(floating, block_size, sigma, BorderMode::Replicate);
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void
                         {
                             const T high = detail::cast<T>(maximum);
                             for (std::size_t y = 0; y < source.height(); ++y)
                             {
                                 const std::span<const T> input = source.row<T>(y);
                                 const std::span<const double> mean = local.row<double>(y);
                                 std::span<T> output = destination.row<T>(y);
                                 for (std::size_t x = 0; x < source.width(); ++x)
                                 {
                                     const bool greater = static_cast<double>(input[x]) > mean[x] - offset;
                                     output[x] = (greater == (mode == ThresholdMode::Binary)) ? high : T{};
                                 }
                             }
                         });
    }
    void adaptiveThreshold(ConstImageView source,
                           Image& destination,
                           std::size_t block_size,
                           double offset,
                           AdaptiveMethod method,
                           double maximum,
                           ThresholdMode mode)
    {
        detail::writeImage(destination,
                           source.info(),
                           {source},
                           [&](ImageView output) -> void
                           { adaptiveThreshold(source, output, block_size, offset, method, maximum, mode); });
    }
    Image adaptiveThreshold(ConstImageView source,
                            std::size_t block_size,
                            double offset,
                            AdaptiveMethod method,
                            double maximum,
                            ThresholdMode mode)
    {
        Image output;
        adaptiveThreshold(source, output, block_size, offset, method, maximum, mode);
        return output;
    }

    void equalizeHist(ConstImageView source, ImageView destination)
    {
        detail::validateHistogram(source);
        detail::validateDestination(destination, source.info());
        detail::disjoint(source, destination);
        const std::vector<std::uint64_t> counts = histogram(source).counts;
        const std::uint64_t total = static_cast<std::uint64_t>(source.info().sampleCount());
        const std::size_t first = static_cast<std::size_t>(
            std::find_if(counts.begin(), counts.end(), [](std::uint64_t count) -> bool { return count != 0; }) -
            counts.begin());
        std::vector<double> table(counts.size());
        std::uint64_t prefix = 0;
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            prefix += counts[i];
            table[i] = counts[first] == total ? static_cast<double>(first)
                       : prefix <= counts[first]
                           ? 0
                           : static_cast<double>(prefix - counts[first]) * static_cast<double>(counts.size() - 1) /
                                 static_cast<double>(total - counts[first]);
        }
        detail::dispatch(source.pixelType(),
                         [&]<typename T>() -> void
                         {
                             for (std::size_t y = 0; y < source.height(); ++y)
                             {
                                 const std::span<const T> input = source.row<T>(y);
                                 std::span<T> output = destination.row<T>(y);
                                 for (std::size_t x = 0; x < source.width(); ++x)
                                 {
                                     output[x] = detail::cast<T>(table[static_cast<std::size_t>(input[x])]);
                                 }
                             }
                         });
    }
    void equalizeHist(ConstImageView source, Image& destination)
    {
        detail::writeImage(
            destination, source.info(), {source}, [&](ImageView output) -> void { equalizeHist(source, output); });
    }
    Image equalizeHist(ConstImageView source)
    {
        Image output;
        equalizeHist(source, output);
        return output;
    }
} // namespace placv
