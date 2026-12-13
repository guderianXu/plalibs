// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#include <algorithm>
#include <cmath>
#include <numbers>

#include "jpeg.h"

namespace placv::detail::codec::jpeg
{
    namespace
    {
        std::uint8_t clampSample(double value)
        {
            return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
        }

        double sample(const Component& component, double x, double y)
        {
            const auto width = component.cols * 8, height = component.rows * 8;
            x = std::clamp(x, 0.0, static_cast<double>(width - 1));
            y = std::clamp(y, 0.0, static_cast<double>(height - 1));
            const auto a = static_cast<std::size_t>(x), b = static_cast<std::size_t>(y);
            const auto c = std::min(a + 1, width - 1), d = std::min(b + 1, height - 1);
            const double fx = x - a, fy = y - b;
            return (1 - fy) * ((1 - fx) * component.samples[b * width + a] + fx * component.samples[b * width + c]) +
                   fy * ((1 - fx) * component.samples[d * width + a] + fx * component.samples[d * width + c]);
        }
    } // namespace

    void Decoder::render(Image& output)
    {
        if (_adobeTransform > 1)
        {
            throw ComputationError("unsupported JPEG Adobe colour transform");
        }
        std::array<std::array<double, 8>, 8> basis{};
        for (unsigned x = 0; x < 8; ++x)
        {
            for (unsigned u = 0; u < 8; ++u)
            {
                basis[x][u] =
                    0.5 * (u == 0 ? std::sqrt(0.5) : 1.0) * std::cos((2.0 * x + 1) * u * std::numbers::pi / 16.0);
            }
        }
        for (auto& component : _components)
        {
            component.samples.resize(component.rows * component.cols * 64);
            for (std::size_t by = 0; by < component.rows; ++by)
            {
                for (std::size_t bx = 0; bx < component.cols; ++bx)
                {
                    const auto& coefficients = component.coefficients[by * component.cols + bx];
                    std::array<std::array<double, 8>, 8> temp{};
                    for (unsigned y = 0; y < 8; ++y)
                    {
                        for (unsigned u = 0; u < 8; ++u)
                        {
                            for (unsigned v = 0; v < 8; ++v)
                            {
                                temp[y][u] += basis[y][v] * coefficients[8 * v + u] * component.quantValues[8 * v + u];
                            }
                        }
                    }
                    for (unsigned y = 0; y < 8; ++y)
                    {
                        for (unsigned x = 0; x < 8; ++x)
                        {
                            double value = 128;
                            for (unsigned u = 0; u < 8; ++u)
                            {
                                value += basis[x][u] * temp[y][u];
                            }
                            component.samples[(by * 8 + y) * component.cols * 8 + bx * 8 + x] = clampSample(value);
                        }
                    }
                }
            }
        }
        const std::size_t output_bands = _components.size() == 1 ? 1 : 3;
        if (output.info() != ImageInfo{_width,
                                       _height,
                                       output_bands,
                                       PixelType::UInt8,
                                       output_bands == 1 ? ColorModel::Gray : ColorModel::RGB})
        {
            throw ComputationError("JPEG decoded layout disagrees with probed header");
        }
        auto pixels = output.samples<std::uint8_t>();
        const bool direct_rgb = _components.size() == 3 &&
                                (_adobeTransform == 0 ||
                                 (_components[0].id == 'R' && _components[1].id == 'G' && _components[2].id == 'B'));
        for (std::size_t y = 0; y < _height; ++y)
        {
            for (std::size_t x = 0; x < _width; ++x)
            {
                std::array<double, 3> values{};
                for (std::size_t c = 0; c < _components.size(); ++c)
                {
                    const auto& component = _components[c];
                    values[c] =
                        sample(component, (x + 0.5) * component.h / _maxH - 0.5, (y + 0.5) * component.v / _maxV - 0.5);
                }
                if (_components.size() == 1)
                {
                    values[1] = values[2] = values[0];
                }
                else if (!direct_rgb)
                {
                    const auto luma = values[0], cb = values[1] - 128, cr = values[2] - 128;
                    values = {luma + 1.402 * cr, luma - 0.344136 * cb - 0.714136 * cr, luma + 1.772 * cb};
                }
                for (std::size_t c = 0; c < output_bands; ++c)
                {
                    pixels[output_bands * (y * _width + x) + c] = clampSample(values[c]);
                }
            }
        }
    }
} // namespace placv::detail::codec::jpeg
