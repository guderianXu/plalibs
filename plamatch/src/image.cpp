#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include "codecs/decoder.h"
#include "codecs/samples.h"
#include "common.h"
#include "image_ops.h"
#include "plamatch/image.h"

namespace plamatch
{
    void Image::validate() const
    {
        if (width == 0 || height == 0 || rgb.size() != detail::checkedProduct(detail::checkedProduct(width, height), 3))
        {
            throw std::invalid_argument("invalid RGB image dimensions or storage");
        }
    }

    void detail::validateGrayLayout(const GrayImage& image)
    {
        if (image.width == 0 || image.height == 0 || image.width > 100000 || image.height > 100000 ||
            image.gray.size() != checkedProduct(image.width, image.height))
        {
            throw std::invalid_argument("invalid grayscale image dimensions or storage");
        }
    }

    void GrayImage::validate() const
    {
        detail::validateGrayLayout(*this);
        if (std::any_of(
                gray.begin(), gray.end(), [](float value) { return !std::isfinite(value) || value < 0 || value > 1; }))
        {
            throw std::invalid_argument("grayscale values must be finite and in [0,1]");
        }
    }

    Image decodeImage(std::span<const std::uint8_t> encoded, const DecodeOptions& options)
    {
        if (encoded.size() > options.maxInputBytes)
        {
            throw std::runtime_error("encoded image exceeds maxInputBytes");
        }
        if (encoded.size() >= 8 && encoded[0] == 137 && encoded[1] == 'P' && encoded[2] == 'N' && encoded[3] == 'G')
        {
            return detail::decodePng(encoded, options);
        }
        if (encoded.size() >= 2 && encoded[0] == 255 && encoded[1] == 216)
        {
            return detail::decodeJpeg(encoded, options);
        }
        if (encoded.size() >= 2 && encoded[0] == 'B' && encoded[1] == 'M')
        {
            return detail::decodeBmp(encoded, options);
        }
        if (detail::isTiff(encoded))
        {
            return detail::samplesToRgb(detail::decodeTiff(encoded, options));
        }
        if (detail::isPnm(encoded))
        {
            return detail::samplesToRgb(detail::decodePnm(encoded, options));
        }
        throw std::runtime_error("unsupported image format: expected PNG, JPEG, TIFF, BMP or PBM/PGM/PPM signature");
    }

    GrayImage decodeGrayImage(std::span<const std::uint8_t> encoded, const DecodeOptions& options)
    {
        if (encoded.size() > options.maxInputBytes)
        {
            throw std::runtime_error("encoded image exceeds maxInputBytes");
        }
        if (detail::isTiff(encoded))
        {
            return detail::samplesToGray(detail::decodeTiff(encoded, options));
        }
        if (detail::isPnm(encoded))
        {
            return detail::samplesToGray(detail::decodePnm(encoded, options));
        }
        return toGray(decodeImage(encoded, options));
    }

    namespace
    {
        template <class Decode>
        auto readImage(const std::filesystem::path& path, const DecodeOptions& options, Decode decode)
        {
            try
            {
                std::ifstream stream(path, std::ios::binary | std::ios::ate);
                if (!stream)
                {
                    throw std::runtime_error("cannot open image");
                }
                const auto size = stream.tellg();
                if (size < 0 || static_cast<std::uintmax_t>(size) > options.maxInputBytes)
                {
                    throw std::runtime_error("invalid file size or maxInputBytes exceeded");
                }
                std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
                stream.seekg(0);
                if (!stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
                {
                    throw std::runtime_error("cannot read complete image");
                }
                return decode(bytes, options);
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error("image decode failed [" + path.generic_string() + "]: " + error.what());
            }
        }
    } // namespace

    Image loadImage(const std::filesystem::path& path, const DecodeOptions& options)
    {
        return readImage(path, options, decodeImage);
    }

    GrayImage loadGrayImage(const std::filesystem::path& path, const DecodeOptions& options)
    {
        return readImage(path, options, decodeGrayImage);
    }

    GrayImage toGray(const Image& image)
    {
        image.validate();
        GrayImage result{image.width, image.height, std::vector<float>(image.width * image.height)};
        for (std::size_t i = 0; i < result.gray.size(); ++i)
        {
            const auto r = image.rgb[3 * i], g = image.rgb[3 * i + 1], b = image.rgb[3 * i + 2];
            result.gray[i] =
                r == g && g == b
                    ? r / 255.0F
                    : std::clamp(0.299F * (r / 255.0F) + 0.587F * (g / 255.0F) + 0.114F * (b / 255.0F), 0.0F, 1.0F);
        }
        return result;
    }
} // namespace plamatch
