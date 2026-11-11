#include <charconv>
#include <cmath>
#include <limits>

#include "detail/raster.h"

namespace placv::detail
{
    Raster parsePnm(File& file, const ImageReadOptions& options)
    {
        Tokens tokens(file, 0, options.maxHeaderBytes);
        const auto magic = tokens.next();
        const bool pfm = magic == "PF" || magic == "Pf";
        if (!pfm && (magic.size() != 2 || magic[0] != 'P' || magic[1] < '1' || magic[1] > '6'))
        {
            file.fail(IoErrorCode::UnsupportedFormat, "Unsupported Netpbm format");
        }
        Raster result;
        result.info.width = tokens.number();
        result.info.height = tokens.number();
        result.info.bands = magic == "PF" || magic == "P3" || magic == "P6" ? 3 : 1;
        result.info.colorModel = result.info.bands == 3 ? ColorModel::RGB : ColorModel::Gray;
        result.metadata.format = pfm ? "PFM" : result.info.bands == 3 ? "PPM" : "PGM";
        result.bitmap = magic == "P1" || magic == "P4";
        if (pfm)
        {
            const auto token = tokens.next();
            double scale = 0;
            const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), scale);
            if (error != std::errc{} || end != token.data() + token.size() || !std::isfinite(scale) || scale == 0)
            {
                file.fail(IoErrorCode::InvalidData, "PFM scale must be finite and nonzero");
            }
            static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
            result.info.pixelType = PixelType::Float32;
            result.order = scale < 0 ? ByteOrder::LittleEndian : ByteOrder::BigEndian;
            result.bottomUp = true;
            result.metadata.bands.resize(result.info.bands);
            for (auto& band : result.metadata.bands)
            {
                band.scale = std::abs(scale);
            }
        }
        else
        {
            const auto max_value = result.bitmap ? 1 : tokens.number();
            if (max_value == 0 || max_value > 65535)
            {
                file.fail(IoErrorCode::InvalidData, "PNM maxval must be in [1,65535]");
            }
            result.maxSample = result.bitmap ? 0 : static_cast<std::uint32_t>(max_value);
            result.info.pixelType = max_value < 256 ? PixelType::UInt8 : PixelType::UInt16;
            result.order = ByteOrder::BigEndian;
            result.metadata.attributes["pnm.maxval"] = std::to_string(max_value);
            if (result.bitmap)
            {
                result.metadata.format = "PBM";
            }
            if (magic[1] <= '3')
            {
                result.kind = RasterKind::AsciiPnm;
            }
            else if (result.bitmap)
            {
                result.kind = RasterKind::PackedPbm;
            }
        }
        result.info.validate();
        if (result.kind != RasterKind::AsciiPnm)
        {
            tokens.rasterSeparator();
        }
        result.offset = tokens.position();
        result.rowStride = result.kind == RasterKind::PackedPbm ? result.info.width / 8 + (result.info.width % 8 != 0)
                                                                : result.info.rowBytes();
        if (result.kind != RasterKind::AsciiPnm)
        {
            file.require(result.offset, checkedProduct(result.rowStride, result.info.height));
        }
        return result;
    }

    void
    readPnmText(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result)
    {
        auto info = raster.info;
        info.width = region.width;
        info.height = region.height;
        if (info.byteCount() > options.maxWorkingBytes)
        {
            file.fail(IoErrorCode::ResourceLimit, "PNM output exceeds working budget");
        }
        if (result.info() != info)
        {
            throw ArgumentError("Reader destination layout mismatch");
        }
        Tokens tokens(file, raster.offset, options.maxInputBytes);
        for (std::size_t y = 0; y < region.y + region.height; ++y)
        {
            for (std::size_t x = 0; x < raster.info.width; ++x)
            {
                for (std::size_t c = 0; c < info.bands; ++c)
                {
                    auto value = tokens.number();
                    if (value > (raster.bitmap ? 1U : raster.maxSample))
                    {
                        file.fail(IoErrorCode::InvalidData, "PNM sample exceeds maxval");
                    }
                    if (raster.bitmap)
                    {
                        value = value ? 0 : 255;
                    }
                    if (x < region.x || x - region.x >= region.width || y < region.y)
                    {
                        continue;
                    }
                    if (info.pixelType == PixelType::UInt8)
                    {
                        result.at<std::uint8_t>(x - region.x, y - region.y, c) = static_cast<std::uint8_t>(value);
                    }
                    else
                    {
                        result.at<std::uint16_t>(x - region.x, y - region.y, c) = static_cast<std::uint16_t>(value);
                    }
                }
            }
        }
    }
} // namespace placv::detail
