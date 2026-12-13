#include <algorithm>
#include <bit>

#include "detail/raster.h"

namespace placv::detail
{
    Raster parseBmp(File& file, const ImageReadOptions& options)
    {
        const auto header = file.read(0, 54);
        const auto value = [&](std::size_t offset, std::size_t count)
        { return integer(std::span(header).subspan(offset, count), true); };
        const auto dib_size = value(14, 4);
        if (dib_size < 40)
        {
            file.fail(IoErrorCode::UnsupportedFormat, "Unsupported BMP DIB header");
        }
        if (addOffset(dib_size, 14) > options.maxHeaderBytes)
        {
            file.fail(IoErrorCode::ResourceLimit, "BMP DIB header exceeds maxHeaderBytes");
        }
        file.require(14, dib_size);
        const auto width = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value(18, 4)));
        const auto height = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(value(22, 4)));
        const auto depth = value(28, 2);
        if (width <= 0 || height == 0 || value(26, 2) != 1)
        {
            file.fail(IoErrorCode::InvalidData, "Invalid BMP dimensions or plane count");
        }
        if (value(30, 4) != 0 || (depth != 8 && depth != 24 && depth != 32))
        {
            file.fail(IoErrorCode::UnsupportedFormat,
                      "BMP supports only uncompressed 8-bit palette and 24/32-bit BGR pixels");
        }
        Raster result;
        result.info = {static_cast<std::size_t>(width),
                       static_cast<std::size_t>(height < 0 ? -std::int64_t(height) : height),
                       3,
                       PixelType::UInt8,
                       ColorModel::RGB};
        result.metadata.format = "BMP";
        result.bottomUp = height > 0;
        result.offset = value(10, 4);
        result.sourcePixelBytes = static_cast<std::size_t>(depth / 8);
        result.bgr = true;
        const auto source_row = checkedProduct(result.info.width, result.sourcePixelBytes);
        result.rowStride = static_cast<std::size_t>(addOffset(source_row, 3)) & ~std::size_t{3};
        auto header_end = addOffset(14, dib_size);
        if (depth == 8)
        {
            const auto used = value(46, 4) ? value(46, 4) : 256;
            if (used > 256)
            {
                file.fail(IoErrorCode::InvalidData, "Invalid BMP palette size");
            }
            if (addOffset(header_end, used * 4) > options.maxHeaderBytes)
            {
                file.fail(IoErrorCode::ResourceLimit, "BMP palette exceeds maxHeaderBytes");
            }
            const auto palette = file.read(header_end, static_cast<std::size_t>(used * 4));
            bool gray = true;
            for (std::size_t i = 0; i < used; ++i)
            {
                result.palette.push_back({palette[4 * i + 2], palette[4 * i + 1], palette[4 * i]});
                gray = gray && palette[4 * i] == palette[4 * i + 1] && palette[4 * i] == palette[4 * i + 2];
            }
            if (gray)
            {
                result.info.bands = 1;
                result.info.colorModel = ColorModel::Gray;
            }
            header_end = addOffset(header_end, used * 4);
        }
        if (result.offset < header_end)
        {
            file.fail(IoErrorCode::InvalidData, "BMP pixels overlap header/palette");
        }
        if (depth == 32)
        {
            result.metadata.attributes["bmp.reserved_byte"] = "ignored (BI_RGB has no defined alpha)";
        }
        result.info.validate();
        file.require(result.offset, addOffset(checkedProduct(result.info.height - 1, result.rowStride), source_row));
        return result;
    }
} // namespace placv::detail
