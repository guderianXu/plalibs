#include <algorithm>
#include <charconv>
#include <cstring>
#include <limits>

#include "../imgproc/detail.h"
#include "codecs/tiff.h"
#include "detail/raster.h"
#include "detail/tiff_directory.h"
#include "detail/tiff_metadata.h"

namespace placv::detail
{
    struct TiffPlan
    {
        std::size_t blockWidth = 0, blockHeight = 0, across = 0, down = 0;
        unsigned sourceBands = 0, bits = 0, compression = 0, predictor = 0;
        bool planar = false, tiled = false, little = false, palette = false;
        std::vector<std::uint64_t> offsets, counts, colors;
    };

    namespace
    {
        std::size_t ceiling(std::size_t n, std::size_t d)
        {
            return n / d + (n % d != 0);
        }

        unsigned uniform(TiffDirectory& directory, unsigned tag, unsigned fallback, unsigned bands)
        {
            if (!directory.has(tag))
            {
                return fallback;
            }
            const auto values = directory.values(tag);
            if ((values.size() != 1 && values.size() != bands) || values.empty() || values.front() > 65535 ||
                !std::all_of(values.begin(), values.end(), [&](auto value) { return value == values.front(); }))
            {
                throw ComputationError("TIFF requires uniform bit depth and sample format");
            }
            return static_cast<unsigned>(values.front());
        }

        PixelType sampleType(unsigned bits, unsigned format)
        {
            if (format == 1)
            {
                if (bits == 1 || bits == 2 || bits == 4 || bits == 8)
                {
                    return PixelType::UInt8;
                }
                if (bits == 16)
                {
                    return PixelType::UInt16;
                }
                if (bits == 32)
                {
                    return PixelType::UInt32;
                }
            }
            if (format == 2)
            {
                if (bits == 8)
                {
                    return PixelType::Int8;
                }
                if (bits == 16)
                {
                    return PixelType::Int16;
                }
                if (bits == 32)
                {
                    return PixelType::Int32;
                }
            }
            if (format == 3)
            {
                if (bits == 32)
                {
                    return PixelType::Float32;
                }
                if (bits == 64)
                {
                    return PixelType::Float64;
                }
            }
            throw ComputationError("Unsupported TIFF sample type/bit depth");
        }
    } // namespace

    Raster parseTiff(File& file, const ImageReadOptions& options)
    {
        std::uint64_t offset = 0;
        if (options.tiffOverview)
        {
            const auto levels = overviewDirectories(file, options);
            if (options.tiffOverview > levels.size())
            {
                file.fail(IoErrorCode::InvalidData, "TIFF overview index out of range");
            }
            offset = levels[options.tiffOverview - 1].offset;
        }
        TiffDirectory directory(file, options, offset);
        Raster result;
        result.kind = RasterKind::Tiff;
        result.metadata.format = directory.big() ? "BigTIFF" : "TIFF";
        auto& plan = *(result.tiff = std::make_shared<TiffPlan>());
        const auto width = directory.scalar(256), height = directory.scalar(257), bands = directory.scalar(277, 1);
        if (width > std::numeric_limits<std::size_t>::max() || height > std::numeric_limits<std::size_t>::max() ||
            bands == 0 || bands > 65535)
        {
            file.fail(IoErrorCode::ResourceLimit, "TIFF dimensions/bands exceed addressable limits");
        }
        plan.sourceBands = static_cast<unsigned>(bands);
        plan.bits = uniform(directory, 258, 1, plan.sourceBands);
        const auto format = uniform(directory, 339, 1, plan.sourceBands);
        const auto type = sampleType(plan.bits, format);
        const auto photo = directory.scalar(262), compression = directory.scalar(259, 1),
                   predictor = directory.scalar(317, 1), planar = directory.scalar(284, 1);
        if (directory.scalar(274, 1) != 1 || directory.scalar(266, 1) != 1 || (planar != 1 && planar != 2) ||
            (photo != 0 && photo != 1 && photo != 2 && photo != 3))
        {
            file.fail(IoErrorCode::UnsupportedFormat,
                      "Unsupported TIFF orientation, fill order or photometric interpretation");
        }
        if (compression != 1 && compression != 5 && compression != 8 && compression != 32946 && compression != 32773)
        {
            file.fail(IoErrorCode::UnsupportedFormat,
                      "Unsupported TIFF compression (supports none/LZW/Deflate/PackBits)");
        }
        if ((predictor != 1 && predictor != 2) || (predictor == 2 && (plan.bits < 8 || format == 3)))
        {
            file.fail(IoErrorCode::UnsupportedFormat,
                      "Unsupported TIFF predictor (floating predictor 3 is not implemented)");
        }
        plan.palette = photo == 3;
        if ((photo == 2 && bands < 3) || (plan.palette && (bands != 1 || format != 1 || plan.bits > 16)) ||
            (plan.bits < 8 && bands != 1))
        {
            file.fail(IoErrorCode::UnsupportedFormat, "Unsupported TIFF color/sample layout");
        }
        result.info = {static_cast<std::size_t>(width),
                       static_cast<std::size_t>(height),
                       plan.palette ? 3 : static_cast<std::size_t>(bands),
                       plan.palette ? PixelType::UInt16 : type,
                       ColorModel::Unspecified};
        if (plan.palette || (photo == 2 && bands == 3))
        {
            result.info.colorModel = ColorModel::RGB;
        }
        else if (bands == 1)
        {
            result.info.colorModel = ColorModel::Gray;
        }
        if (directory.has(338))
        {
            const auto extras = directory.values(338);
            if (extras.size() == 1 && (extras[0] == 1 || extras[0] == 2))
            {
                if (photo == 2 && bands == 4)
                {
                    result.info.colorModel = ColorModel::RGBA;
                }
                else if ((photo == 0 || photo == 1) && bands == 2)
                {
                    result.info.colorModel = ColorModel::GrayAlpha;
                }
                result.metadata.attributes["tiff.alpha"] = extras[0] == 1 ? "associated" : "unassociated";
            }
        }
        result.info.validate();
        plan.compression = static_cast<unsigned>(compression);
        plan.predictor = static_cast<unsigned>(predictor);
        plan.planar = planar == 2;
        plan.little = directory.little();
        plan.tiled = directory.has(324);
        const auto block_width = plan.tiled ? directory.scalar(322) : width;
        const auto block_height = plan.tiled ? directory.scalar(323) : std::min(height, directory.scalar(278, height));
        if (block_width == 0 || block_height == 0 || block_width > std::numeric_limits<std::size_t>::max() ||
            block_height > std::numeric_limits<std::size_t>::max())
        {
            file.fail(IoErrorCode::InvalidData, "Invalid TIFF strip/tile dimensions");
        }
        plan.blockWidth = static_cast<std::size_t>(block_width);
        plan.blockHeight = static_cast<std::size_t>(block_height);
        plan.across = ceiling(result.info.width, plan.blockWidth);
        plan.down = ceiling(result.info.height, plan.blockHeight);
        plan.offsets = directory.values(plan.tiled ? 324 : 273);
        plan.counts = directory.values(plan.tiled ? 325 : 279);
        if (plan.offsets.size() !=
                checkedProduct(checkedProduct(plan.across, plan.down), plan.planar ? plan.sourceBands : 1) ||
            plan.counts.size() != plan.offsets.size())
        {
            file.fail(IoErrorCode::InvalidData, "TIFF block table does not match image layout");
        }
        for (std::size_t i = 0; i < plan.offsets.size(); ++i)
        {
            if ((plan.offsets[i] == 0) != (plan.counts[i] == 0))
            {
                file.fail(IoErrorCode::InvalidData, "Incomplete sparse TIFF block entry");
            }
            file.require(plan.offsets[i], plan.counts[i]);
        }
        if (plan.palette)
        {
            plan.colors = directory.values(320);
            if (plan.colors.size() != 3 * (std::size_t{1} << plan.bits) ||
                std::any_of(plan.colors.begin(), plan.colors.end(), [](auto value) { return value > 65535; }))
            {
                file.fail(IoErrorCode::InvalidData, "Invalid TIFF color map");
            }
        }
        result.metadata.attributes["tiff.blockWidth"] = std::to_string(plan.blockWidth);
        result.metadata.attributes["tiff.blockHeight"] = std::to_string(plan.blockHeight);
        result.metadata.attributes["tiff.compression"] = std::to_string(compression);
        result.metadata.attributes["tiff.bits"] = std::to_string(plan.bits);
        result.metadata.attributes["tiff.photometric"] = std::to_string(photo);
        result.metadata.attributes["tiff.orientation"] = "1";
        readTiffMetadata(directory, result.metadata);
        if (directory.has(42113))
        {
            if (directory.fieldType(42113) != 2)
            {
                file.fail(IoErrorCode::InvalidData, "TIFF GDAL_NODATA tag must have ASCII type");
            }
            auto bytes = directory.payload(42113);
            while (!bytes.empty() && bytes.back() == 0)
            {
                bytes.pop_back();
            }
            const std::string text(bytes.begin(), bytes.end());
            double value = 0;
            const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
            if (error != std::errc{} || end != text.data() + text.size())
            {
                file.fail(IoErrorCode::InvalidData, "Invalid TIFF GDAL_NODATA value");
            }
            result.metadata.bands.resize(result.info.bands);
            for (auto& band : result.metadata.bands)
            {
                band.noData = value;
            }
        }
        return result;
    }

    // Unwritten sparse blocks use the dataset NoData value, or zero. A reused destination
    // may still contain pixels from the previous window, so explicitly fill the intersection.
    static void fillSparseBlock(const Raster& raster, Image& image, ImageRegion region,
                                std::size_t x0, std::size_t y0, std::size_t plane)
    {
        const auto& plan = *raster.tiff;
        const auto right = std::min(region.x + region.width, x0 + std::min(plan.blockWidth, raster.info.width - x0));
        const auto bottom = std::min(region.y + region.height, y0 + std::min(plan.blockHeight, raster.info.height - y0));
        const auto value = raster.metadata.bands.empty() ? 0.0 : raster.metadata.bands.front().noData.value_or(0);
        dispatch(image.pixelType(), [&]<typename T>()
        {
            if constexpr (std::is_integral_v<T>)
            {
                if (!(value >= std::numeric_limits<T>::lowest() && value <= std::numeric_limits<T>::max()))
                {
                    throw ComputationError("Sparse TIFF NoData outside sample range");
                }
            }
            for (auto y = std::max(y0, region.y); y < bottom; ++y)
            {
                auto row = image.row<T>(y - region.y);
                for (auto x = std::max(x0, region.x); x < right; ++x)
                {
                    const auto base = (x - region.x) * image.bands();
                    if (plan.palette)
                    {
                        const auto entries = plan.colors.size() / 3;
                        if (!(value >= 0 && value < entries))
                        {
                            throw ComputationError("Sparse TIFF palette index out of range");
                        }
                        for (std::size_t c = 0; c < 3; ++c)
                        {
                            row[base + c] = static_cast<T>(plan.colors[c * entries + static_cast<std::size_t>(value)]);
                        }
                    }
                    else
                    {
                        std::fill_n(row.data() + base + plane, plan.planar ? 1 : image.bands(), static_cast<T>(value));
                    }
                }
            }
        });
    }

    void readTiff(File& file, const Raster& raster, ImageRegion region, const ImageReadOptions& options, Image& result)
    {
        auto info = raster.info;
        info.width = region.width;
        info.height = region.height;
        const auto& plan = *raster.tiff;
        const auto table_bytes =
            checkedProduct(plan.offsets.size() + plan.counts.size() + plan.colors.size(), sizeof(std::uint64_t));
        if (info.byteCount() > options.maxWorkingBytes || table_bytes > options.maxWorkingBytes - info.byteCount())
        {
            file.fail(IoErrorCode::ResourceLimit, "TIFF output/tables exceed working budget");
        }
        if (result.info() != info)
        {
            throw ArgumentError("Reader destination layout mismatch");
        }
        const auto budget = options.maxWorkingBytes - info.byteCount() - table_bytes;
        const auto planes = plan.planar ? plan.sourceBands : 1;
        for (std::size_t plane = 0; plane < planes; ++plane)
        {
            for (std::size_t by = region.y / plan.blockHeight; by <= (region.y + region.height - 1) / plan.blockHeight;
                 ++by)
            {
                for (std::size_t bx = region.x / plan.blockWidth; bx <= (region.x + region.width - 1) / plan.blockWidth;
                     ++bx)
                {
                    const auto x0 = bx * plan.blockWidth, y0 = by * plan.blockHeight;
                    const auto block_height =
                        plan.tiled ? plan.blockHeight : std::min(plan.blockHeight, raster.info.height - y0);
                    const auto source_bands = plan.planar ? 1U : plan.sourceBands;
                    const auto row_bits = checkedProduct(checkedProduct(plan.blockWidth, source_bands), plan.bits);
                    const auto row_bytes = static_cast<std::size_t>(addOffset(row_bits, 7) / 8);
                    const auto expected = checkedProduct(row_bytes, block_height);
                    const auto block = plane * plan.across * plan.down + by * plan.across + bx;
                    if (plan.offsets[block] == 0 && plan.counts[block] == 0)
                    {
                        fillSparseBlock(raster, result, region, x0, y0, plane);
                        continue;
                    }
                    if (expected > budget || plan.counts[block] > budget - expected ||
                        plan.counts[block] > options.maxInputBytes)
                    {
                        file.fail(IoErrorCode::ResourceLimit,
                                  "TIFF compressed/decoded block exceeds working/input budget");
                    }
                    // Keep the existing block/input budget checks and malformed-count validation.
                    // Uncompressed interleaved samples need neither encoded nor decoded copies.
                    if (plan.compression == 1 && !plan.planar && !plan.palette && plan.bits >= 8 &&
                        plan.predictor == 1)
                    {
                        if (plan.counts[block] != expected)
                        {
                            file.fail(IoErrorCode::InvalidData, "Uncompressed TIFF strip/tile size mismatch");
                        }
                        const std::size_t begin_x = std::max(x0, region.x);
                        const std::size_t end_x =
                            std::min(x0 + std::min(plan.blockWidth, raster.info.width - x0), region.x + region.width);
                        const std::size_t end_y =
                            std::min(y0 + std::min(block_height, raster.info.height - y0), region.y + region.height);
                        const std::size_t sample_bytes = plan.bits / 8;
                        const std::size_t pixel_bytes = checkedProduct(source_bands, sample_bytes);
                        const std::size_t copy_bytes = checkedProduct(end_x - begin_x, pixel_bytes);
                        const std::size_t begin_y = std::max(y0, region.y);
                        if (copy_bytes == row_bytes && copy_bytes == info.rowBytes())
                        {
                            // Full-width strips form contiguous ranges in both file and output.
                            const std::size_t source_offset = checkedProduct(begin_y - y0, row_bytes);
                            const std::size_t target_offset = checkedProduct(begin_y - region.y, info.rowBytes());
                            const std::size_t byte_count = checkedProduct(end_y - begin_y, row_bytes);
                            const std::span<std::byte> rows = result.bytes().subspan(target_offset, byte_count);
                            file.read(addOffset(plan.offsets[block], source_offset), rows);
                            nativeEndian(rows, sample_bytes,
                                         plan.little ? ByteOrder::LittleEndian : ByteOrder::BigEndian);
                            continue;
                        }
                        for (std::size_t y = std::max(y0, region.y); y < end_y; ++y)
                        {
                            const std::size_t source_offset = checkedProduct(y - y0, row_bytes) +
                                                              checkedProduct(begin_x - x0, pixel_bytes);
                            const std::size_t target_offset = checkedProduct(y - region.y, info.rowBytes()) +
                                                              checkedProduct(begin_x - region.x, pixel_bytes);
                            const std::span<std::byte> row = result.bytes().subspan(target_offset, copy_bytes);
                            file.read(addOffset(plan.offsets[block], source_offset), row);
                            nativeEndian(row, sample_bytes,
                                         plan.little ? ByteOrder::LittleEndian : ByteOrder::BigEndian);
                        }
                        continue;
                    }
                    const auto encoded = file.read(plan.offsets[block], static_cast<std::size_t>(plan.counts[block]));
                    auto decoded = codec::tiff::decompress(encoded, plan.compression, expected);
                    if (plan.predictor == 2)
                    {
                        codec::tiff::undoPredictor(
                            decoded, plan.blockWidth, block_height, source_bands, plan.bits, plan.little);
                    }
                    if (plan.bits >= 8)
                    {
                        nativeEndian(std::as_writable_bytes(std::span(decoded)),
                                     plan.bits / 8,
                                     plan.little ? ByteOrder::LittleEndian : ByteOrder::BigEndian);
                    }
                    const auto end_y =
                        std::min(y0 + std::min(block_height, raster.info.height - y0), region.y + region.height);
                    const auto end_x =
                        std::min(x0 + std::min(plan.blockWidth, raster.info.width - x0), region.x + region.width);
                    for (std::size_t y = std::max(y0, region.y); y < end_y; ++y)
                    {
                        if (!plan.planar && !plan.palette && plan.bits >= 8)
                        {
                            const std::size_t begin_x = std::max(x0, region.x);
                            const std::size_t pixel_bytes = checkedProduct(source_bands, plan.bits / 8);
                            const std::size_t source_offset = (y - y0) * row_bytes + (begin_x - x0) * pixel_bytes;
                            const std::size_t target_offset = (y - region.y) * info.rowBytes() +
                                                              (begin_x - region.x) * pixel_bytes;
                            std::memcpy(result.bytes().data() + target_offset, decoded.data() + source_offset,
                                        (end_x - begin_x) * pixel_bytes);
                            continue;
                        }
                        for (std::size_t x = std::max(x0, region.x); x < end_x; ++x)
                        {
                            for (std::size_t c = 0; c < source_bands; ++c)
                            {
                                const auto bit = ((x - x0) * source_bands + c) * plan.bits;
                                const auto offset = (y - y0) * row_bytes + bit / 8;
                                const auto channel = plan.planar ? plane : c;
                                const auto pixel = ((y - region.y) * info.width + x - region.x) * info.bands;
                                if (plan.palette || plan.bits < 8)
                                {
                                    const auto value =
                                        plan.bits < 8
                                            ? (decoded[offset] >> (8 - plan.bits - bit % 8)) & ((1U << plan.bits) - 1)
                                            : integer(std::span(decoded).subspan(offset, plan.bits / 8),
                                                      std::endian::native == std::endian::little);
                                    if (plan.palette)
                                    {
                                        for (std::size_t k = 0; k < 3; ++k)
                                        {
                                            result.samples<std::uint16_t>()[pixel + k] = static_cast<std::uint16_t>(
                                                plan.colors[k * (std::size_t{1} << plan.bits) + value]);
                                        }
                                    }
                                    else
                                    {
                                        result.samples<std::uint8_t>()[pixel + channel] =
                                            static_cast<std::uint8_t>(value);
                                    }
                                }
                                else
                                {
                                    std::memcpy(result.bytes().data() +
                                                    (pixel + channel) * pixelTypeSize(info.pixelType),
                                                decoded.data() + offset,
                                                plan.bits / 8);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
} // namespace placv::detail
