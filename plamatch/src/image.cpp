#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "codecs/decoder.h"
#include "codecs/samples.h"
#include "common.h"
#include "cpu_features.h"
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

    namespace
    {
        bool inUnitRange(float v) { return v >= 0.f && v <= 1.f; }

        bool isJpeg(std::span<const std::uint8_t> bytes)
        {
            return bytes.size() >= 2 && bytes[0] == 255 && bytes[1] == 216;
        }

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512 bool validGray512(std::span<const float> values)
        {
            const auto zero = _mm512_setzero_ps();
            const auto one = _mm512_set1_ps(1.f);
            while (values.size() >= 16)
            {
                const auto v = _mm512_loadu_ps(values.data());
                const auto valid = _mm512_cmp_ps_mask(v, zero, _CMP_GE_OQ) & _mm512_cmp_ps_mask(v, one, _CMP_LE_OQ);
                if (valid != 0xffff) return false;
                values = values.subspan(16);
            }
            return std::all_of(values.begin(), values.end(), inUnitRange);
        }
#endif

        bool validGraySamples(std::span<const float> values)
        {
            // Ordered comparisons reject both infinities and NaNs, including the scalar tail.
#if defined(PLAMATCH_X86_SIMD)
            if (values.size() >= 16 && detail::cpuFeatures().avx512) return validGray512(values);
#endif
            return std::all_of(values.begin(), values.end(), inUnitRange);
        }
    } // namespace

    void GrayImage::validate() const
    {
        detail::validateGrayLayout(*this);
        if (!validGraySamples(gray))
            throw std::invalid_argument("grayscale values must be finite and in [0,1]");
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
        if (isJpeg(encoded))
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
        if (isJpeg(encoded))
        {
            return detail::decodeGrayJpeg(encoded, options);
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
                const auto length = static_cast<std::size_t>(size);
                auto bytes = std::make_unique_for_overwrite<std::uint8_t[]>(length);
                stream.seekg(0);
                if (!stream.read(reinterpret_cast<char*>(bytes.get()), static_cast<std::streamsize>(length)))
                {
                    throw std::runtime_error("cannot read complete image");
                }
                return decode(std::span<const std::uint8_t>(bytes.get(), length), options);
            }
            catch (const std::exception& error)
            {
                const auto name = path.generic_u8string();
                throw std::runtime_error("image decode failed [" + std::string(name.begin(), name.end()) + "]: " +
                                         error.what());
            }
        }
    } // namespace

    Image loadImage(const std::filesystem::path& path, const DecodeOptions& options)
    {
        return readImage(path, options, decodeImage);
    }

    GrayImage loadGrayImage(const std::filesystem::path& path, const DecodeOptions& options)
    {
        return detail::readGrayFile(path, options, {});
    }

    GrayImage detail::readGrayFile(const std::filesystem::path& path, const DecodeOptions& options, GrayImage previous)
    {
        return readImage(path, options, [&](std::span<const std::uint8_t> bytes, const DecodeOptions& limits)
        {
            if (isJpeg(bytes))
                return decodeGrayJpeg(bytes, limits, std::move(previous.gray));
            previous = {};
            return decodeGrayImage(bytes, limits);
        });
    }

    GrayImage toGray(const Image& image)
    {
        image.validate();
        GrayImage result{image.width, image.height, std::vector<float>(image.width * image.height)};
        for (std::size_t i = 0; i < result.gray.size(); ++i)
        {
            const auto r = image.rgb[3 * i], g = image.rgb[3 * i + 1], b = image.rgb[3 * i + 2];
            result.gray[i] = detail::grayFromRgb(r, g, b);
        }
        return result;
    }
} // namespace plamatch
