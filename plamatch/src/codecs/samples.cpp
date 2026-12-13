#include <algorithm>
#include <cmath>

#include "samples.h"

namespace plamatch::detail
{
    Image samplesToRgb(const SampleImage& image)
    {
        Image output{image.width, image.height, std::vector<std::uint8_t>(image.width * image.height * 3)};
        for (std::size_t i = 0; i < image.width * image.height; ++i)
        {
            for (std::size_t c = 0; c < 3; ++c)
            {
                const auto value = image.values[i * image.channels + (image.channels == 1 ? 0 : c)];
                output.rgb[3 * i + c] =
                    static_cast<std::uint8_t>(std::clamp(std::lround(double(value) * 255), 0L, 255L));
            }
        }
        return output;
    }

    GrayImage samplesToGray(SampleImage image)
    {
        if (image.channels == 1)
        {
            return {image.width, image.height, std::move(image.values)};
        }
        GrayImage output{image.width, image.height, std::vector<float>(image.width * image.height)};
        for (std::size_t i = 0; i < output.gray.size(); ++i)
        {
            const auto r = image.values[3 * i], g = image.values[3 * i + 1], b = image.values[3 * i + 2];
            output.gray[i] = r == g && g == b ? r : std::clamp(0.299F * r + 0.587F * g + 0.114F * b, 0.0F, 1.0F);
        }
        return output;
    }
} // namespace plamatch::detail
