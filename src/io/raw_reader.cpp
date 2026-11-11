#include <algorithm>
#include <cstring>
#include <limits>

#include "detail/raster.h"

namespace placv::detail
{
    Raster parseRaw(File& file, const RawImageOptions& options)
    {
        options.info.validate();
        if (options.byteOrder != ByteOrder::Native && options.byteOrder != ByteOrder::LittleEndian &&
            options.byteOrder != ByteOrder::BigEndian)
        {
            throw ArgumentError("Invalid RAW byte order");
        }
        Raster result;
        result.info = options.info;
        result.metadata = options.metadata;
        result.metadata.sourcePath = file.path();
        result.metadata.format = "RAW";
        result.order = options.byteOrder;
        result.layout = options.layout;
        result.offset = options.dataOffset;
        const auto plane_row = checkedProduct(result.info.width, pixelTypeSize(result.info.pixelType));
        std::uint64_t extent = 0;
        if (result.layout == RawLayout::PixelInterleaved)
        {
            if (options.bandStrideBytes != 0)
            {
                throw ArgumentError("Pixel-interleaved RAW has no band stride");
            }
            const auto row = result.info.rowBytes();
            result.rowStride = options.rowStrideBytes ? options.rowStrideBytes : row;
            if (result.rowStride < row)
            {
                throw ArgumentError("RAW row stride is smaller than pixel row");
            }
            extent = addOffset(checkedProduct(result.info.height - 1, result.rowStride), row);
        }
        else if (result.layout == RawLayout::BandSequential)
        {
            result.rowStride = options.rowStrideBytes ? options.rowStrideBytes : plane_row;
            const auto minimum_band = addOffset(checkedProduct(result.info.height - 1, result.rowStride), plane_row);
            result.bandStride = options.bandStrideBytes ? options.bandStrideBytes
                                                        : checkedProduct(result.rowStride, result.info.height);
            if (result.rowStride < plane_row || result.bandStride < minimum_band)
            {
                throw ArgumentError("RAW row/band stride overlaps source samples");
            }
            extent = addOffset(checkedProduct(result.info.bands - 1, result.bandStride), minimum_band);
        }
        else if (result.layout == RawLayout::LineInterleaved)
        {
            result.bandStride = options.bandStrideBytes ? options.bandStrideBytes : plane_row;
            const auto minimum_row = addOffset(checkedProduct(result.info.bands - 1, result.bandStride), plane_row);
            if (minimum_row > std::numeric_limits<std::size_t>::max())
            {
                throw ResourceError("RAW row stride overflow");
            }
            result.rowStride = options.rowStrideBytes ? options.rowStrideBytes : static_cast<std::size_t>(minimum_row);
            if (result.bandStride < plane_row || result.rowStride < minimum_row)
            {
                throw ArgumentError("RAW row/band stride overlaps source samples");
            }
            extent = addOffset(checkedProduct(result.info.height - 1, result.rowStride), minimum_row);
        }
        else
        {
            throw ArgumentError("Invalid RAW sample layout");
        }
        file.require(result.offset, extent);
        return result;
    }

    ImageMetadata windowMetadata(const Raster& raster, ImageRegion region)
    {
        return raster.metadata.forWindow(region);
    }

    void
    readBinary(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result)
    {
        auto info = raster.info;
        info.width = region.width;
        info.height = region.height;
        const auto sample_size = pixelTypeSize(info.pixelType);
        const auto source_pixel = raster.sourcePixelBytes ? raster.sourcePixelBytes : sample_size * info.bands;
        const bool direct = raster.kind == RasterKind::Binary && raster.layout == RawLayout::PixelInterleaved &&
                            !raster.bgr && raster.palette.empty();
        const auto scratch_size =
            direct ? 0
            : raster.kind == RasterKind::PackedPbm
                ? static_cast<std::size_t>(addOffset(addOffset(region.x % 8, region.width), 7) / 8)
                : checkedProduct(region.width,
                                 raster.layout == RawLayout::PixelInterleaved ? source_pixel : sample_size);
        if (info.byteCount() > options.maxWorkingBytes || scratch_size > options.maxWorkingBytes - info.byteCount())
        {
            file.fail(IoErrorCode::ResourceLimit, "Output and row buffer exceed maxWorkingBytes");
        }
        if (result.info() != info)
        {
            throw ArgumentError("Reader destination layout mismatch");
        }
        std::vector<std::uint8_t> scratch(scratch_size);
        auto bytes = result.bytes();
        for (std::size_t y = 0; y < region.height; ++y)
        {
            const auto file_y = raster.bottomUp ? raster.info.height - 1 - region.y - y : region.y + y;
            auto row = bytes.subspan(y * info.rowBytes(), info.rowBytes());
            const auto row_offset = addOffset(raster.offset, checkedProduct(file_y, raster.rowStride));
            if (direct)
            {
                file.read(addOffset(row_offset, checkedProduct(region.x, source_pixel)), row);
                nativeEndian(row, sample_size, raster.order);
                continue;
            }
            const auto planes = raster.layout == RawLayout::PixelInterleaved ? 1 : info.bands;
            for (std::size_t band = 0; band < planes; ++band)
            {
                auto offset = addOffset(row_offset, checkedProduct(band, raster.bandStride));
                const auto x_offset =
                    raster.kind == RasterKind::PackedPbm
                        ? region.x / 8
                        : checkedProduct(region.x,
                                         raster.layout == RawLayout::PixelInterleaved ? source_pixel : sample_size);
                file.read(addOffset(offset, x_offset), std::as_writable_bytes(std::span(scratch)));
                nativeEndian(std::as_writable_bytes(std::span(scratch)), sample_size, raster.order);
                for (std::size_t x = 0; x < region.width; ++x)
                {
                    if (raster.kind == RasterKind::PackedPbm)
                    {
                        const auto bit = region.x % 8 + x;
                        row[x] = std::byte((scratch[bit / 8] & (128U >> (bit % 8))) ? 0 : 255);
                    }
                    else if (!raster.palette.empty())
                    {
                        const auto index = scratch[x];
                        if (index >= raster.palette.size())
                        {
                            file.fail(IoErrorCode::InvalidData, "BMP palette index out of range");
                        }
                        for (std::size_t c = 0; c < info.bands; ++c)
                        {
                            row[x * info.bands + c] = std::byte(raster.palette[index][c]);
                        }
                    }
                    else if (raster.layout != RawLayout::PixelInterleaved)
                    {
                        std::memcpy(row.data() + (x * info.bands + band) * sample_size,
                                    scratch.data() + x * sample_size,
                                    sample_size);
                    }
                    else
                    {
                        for (std::size_t c = 0; c < info.bands; ++c)
                        {
                            const auto source_c = raster.bgr && c < 3 ? 2 - c : c;
                            std::memcpy(row.data() + (x * info.bands + c) * sample_size,
                                        scratch.data() + x * source_pixel + source_c * sample_size,
                                        sample_size);
                        }
                    }
                }
            }
        }
        if (raster.maxSample != 0)
        {
            const auto check = [&](auto samples)
            {
                for (const auto value : samples)
                {
                    if (value > raster.maxSample)
                    {
                        file.fail(IoErrorCode::InvalidData, "PNM sample exceeds maxval");
                    }
                }
            };
            if (info.pixelType == PixelType::UInt8)
            {
                check(result.samples<std::uint8_t>());
            }
            else
            {
                check(result.samples<std::uint16_t>());
            }
        }
    }
} // namespace placv::detail
