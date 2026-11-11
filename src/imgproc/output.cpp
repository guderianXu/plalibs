#include <initializer_list>

#include "detail.h"

namespace placv
{
    namespace
    {
        template <typename Operation>
        void writeImage(Image& destination,
                        ImageInfo info,
                        std::initializer_list<ConstImageView> inputs,
                        Operation operation)
        {
            info.validate();
            for (const auto input : inputs)
            {
                detail::validate(input);
                detail::disjoint(input, destination.view());
            }
            if (!destination.empty() && destination.info() == info)
            {
                operation(destination.view());
                destination.setMetadata({});
            }
            else
            {
                // Keep the old storage and any borrowed inputs alive until validation
                // and computation succeed. No output allocation on the reuse path.
                Image replacement(info);
                operation(replacement.view());
                destination.swap(replacement);
            }
        }
    } // namespace

    void convertTo(ConstImageView source, Image& destination, PixelType type, double scale, double offset)
    {
        auto info = source.info();
        info.pixelType = type;
        writeImage(destination, info, {source}, [&](ImageView output) { convertTo(source, output, scale, offset); });
    }

    void cvtColor(ConstImageView source, Image& destination, ColorConversion conversion)
    {
        writeImage(destination,
                   detail::conversionInfo(source, conversion),
                   {source},
                   [&](ImageView output) { cvtColor(source, output, conversion); });
    }

    void absdiff(ConstImageView left, ConstImageView right, Image& destination)
    {
        writeImage(destination, left.info(), {left, right}, [&](ImageView output) { absdiff(left, right, output); });
    }

    void addWeighted(ConstImageView left, ConstImageView right, Image& destination, const AddWeightedOptions& options)
    {
        writeImage(destination,
                   left.info(),
                   {left, right},
                   [&](ImageView output) { addWeighted(left, right, output, options); });
    }

    void magnitude(ConstImageView x, ConstImageView y, Image& destination)
    {
        writeImage(destination, x.info(), {x, y}, [&](ImageView output) { magnitude(x, y, output); });
    }

    void threshold(ConstImageView source, Image& destination, double value, double maximum, ThresholdMode mode)
    {
        writeImage(destination,
                   source.info(),
                   {source},
                   [&](ImageView output) { threshold(source, output, value, maximum, mode); });
    }

    void
    inRange(ConstImageView source, Image& destination, std::span<const double> lower, std::span<const double> upper)
    {
        auto info = source.info();
        info.bands = 1;
        info.pixelType = PixelType::UInt8;
        info.colorModel = ColorModel::Gray;
        writeImage(destination, info, {source}, [&](ImageView output) { inRange(source, output, lower, upper); });
    }

    void normalizeMinMax(ConstImageView source,
                         Image& destination,
                         double lower,
                         double upper,
                         PixelType type,
                         const StatisticsOptions& options)
    {
        if (options.mask)
        {
            detail::disjoint(*options.mask, destination.view());
        }
        auto info = source.info();
        info.pixelType = type;
        writeImage(destination,
                   info,
                   {source},
                   [&](ImageView output) { normalizeMinMax(source, output, lower, upper, options); });
    }

    void resize(ConstImageView source, Image& destination, Size size, Interpolation interpolation)
    {
        ImageInfo info = source.info();
        info.width = size.width;
        info.height = size.height;
        writeImage(destination, info, {source}, [&](ImageView output) { resize(source, output, interpolation); });
    }

    void flip(ConstImageView source, Image& destination, FlipAxis axis)
    {
        writeImage(destination, source.info(), {source}, [&](ImageView output) { flip(source, output, axis); });
    }

    void
    gaussianBlur(ConstImageView source, Image& destination, std::size_t kernel_size, double sigma, BorderMode border)
    {
        writeImage(destination,
                   source.info(),
                   {source},
                   [&](ImageView output) { gaussianBlur(source, output, kernel_size, sigma, border); });
    }

    void sobel(ConstImageView source, Image& destination, unsigned dx, unsigned dy, const SobelOptions& options)
    {
        ImageInfo info = source.info();
        info.pixelType = options.outputType.value_or(PixelType::Float32);
        info.colorModel = ColorModel::Unspecified;
        writeImage(destination, info, {source}, [&](ImageView output) { sobel(source, output, dx, dy, options); });
    }
} // namespace placv
