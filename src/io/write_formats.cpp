#include <algorithm>
#include <cstring>

#include "write_common.h"

namespace placv::detail
{
    namespace
    {
        void bmp(WriteSink& sink, ConstImageView image)
        {
            const bool gray = image.bands() == 1;
            const std::size_t row_size = (image.info().rowBytes() + 3) & ~std::size_t{3};
            const std::uint64_t pixel_offset = gray ? 1078 : 54;
            const std::uint64_t data_size = row_size * static_cast<std::uint64_t>(image.height());
            sink.text("BM");
            sink.integer(pixel_offset + data_size, 4, true);
            sink.integer(0, 4, true);
            sink.integer(pixel_offset, 4, true);
            sink.integer(40, 4, true);
            sink.integer(image.width(), 4, true);
            sink.integer(image.height(), 4, true);
            sink.integer(1, 2, true);
            sink.integer(gray ? 8 : 24, 2, true);
            sink.integer(0, 4, true);
            sink.integer(data_size, 4, true);
            sink.integer(0, 4, true);
            sink.integer(0, 4, true);
            sink.integer(gray ? 256 : 0, 4, true);
            sink.integer(0, 4, true);
            if (gray)
            {
                for (unsigned i = 0; i < 256; ++i)
                {
                    sink.integer(i, 1);
                    sink.integer(i, 1);
                    sink.integer(i, 1);
                    sink.integer(0, 1);
                }
            }
            std::vector<std::uint8_t> row(row_size);
            for (std::size_t y = image.height(); y != 0; --y)
            {
                const std::span<const std::uint8_t> input = image.row<std::uint8_t>(y - 1);
                if (gray)
                {
                    std::copy(input.begin(), input.end(), row.begin());
                }
                else
                {
                    for (std::size_t x = 0; x < image.width(); ++x)
                    {
                        row[3 * x] = input[3 * x + 2];
                        row[3 * x + 1] = input[3 * x + 1];
                        row[3 * x + 2] = input[3 * x];
                    }
                }
                sink.write(row);
            }
        }
        void pnm(WriteSink& sink, ConstImageView image)
        {
            const bool bitmap = outputExtension(sink.path()) == ".pbm";
            sink.text(bitmap ? "P4\n" : image.bands() == 1 ? "P5\n" : "P6\n");
            sink.text(std::to_string(image.width()) + " " + std::to_string(image.height()) + "\n");
            if (!bitmap)
            {
                sink.text(image.pixelType() == PixelType::UInt8 ? "255\n" : "65535\n");
            }
            if (bitmap)
            {
                std::vector<std::uint8_t> row(image.width() / 8 + (image.width() % 8 != 0 ? 1 : 0));
                for (std::size_t y = 0; y < image.height(); ++y)
                {
                    std::fill(row.begin(), row.end(), std::uint8_t{0});
                    const std::span<const std::uint8_t> input = image.row<std::uint8_t>(y);
                    for (std::size_t x = 0; x < image.width(); ++x)
                    {
                        if (input[x] == 0)
                        {
                            row[x / 8] |= static_cast<std::uint8_t>(1U << (7 - x % 8));
                        }
                    }
                    sink.write(row);
                }
                return;
            }
            for (std::size_t y = 0; y < image.height(); ++y)
            {
                writeSamples(sink, binaryRow(image, y), pixelTypeSize(image.pixelType()), false);
            }
        }
        void pfm(WriteSink& sink, ConstImageView image, bool little)
        {
            sink.text(image.bands() == 1 ? "Pf\n" : "PF\n");
            sink.text(std::to_string(image.width()) + " " + std::to_string(image.height()) + "\n");
            sink.text(little ? "-1.0\n" : "1.0\n");
            for (std::size_t y = image.height(); y != 0; --y)
            {
                writeSamples(sink, binaryRow(image, y - 1), sizeof(float), little);
            }
        }
        void raw(WriteSink& sink, ConstImageView image, bool little, RawLayout layout)
        {
            const std::size_t sample_size = pixelTypeSize(image.pixelType());
            if (layout == RawLayout::PixelInterleaved)
            {
                for (std::size_t y = 0; y < image.height(); ++y)
                {
                    writeSamples(sink, binaryRow(image, y), sample_size, little);
                }
                return;
            }
            std::vector<std::byte> band_row(image.width() * sample_size);
            const std::size_t pixel_size = sample_size * image.bands();
            const std::size_t outer_count = layout == RawLayout::BandSequential ? image.bands() : image.height();
            const std::size_t inner_count = layout == RawLayout::BandSequential ? image.height() : image.bands();
            for (std::size_t outer = 0; outer < outer_count; ++outer)
            {
                for (std::size_t inner = 0; inner < inner_count; ++inner)
                {
                    const std::size_t c = layout == RawLayout::BandSequential ? outer : inner;
                    const std::size_t y = layout == RawLayout::BandSequential ? inner : outer;
                    const std::span<const std::byte> row = binaryRow(image, y);
                    for (std::size_t x = 0; x < image.width(); ++x)
                    {
                        std::memcpy(band_row.data() + x * sample_size,
                                    row.data() + x * pixel_size + c * sample_size,
                                    sample_size);
                    }
                    writeSamples(sink, band_row, sample_size, little);
                }
            }
        }
    } // namespace
    void writePlain(WriteSink& sink, ConstImageView image, ImageFormat format, const ImageWriteOptions& options)
    {
        switch (format)
        {
        case ImageFormat::Bmp:
            bmp(sink, image);
            break;
        case ImageFormat::Pnm:
            pnm(sink, image);
            break;
        case ImageFormat::Pfm:
            pfm(sink, image, littleEndian(options.byteOrder));
            break;
        case ImageFormat::Raw:
            raw(sink, image, littleEndian(options.byteOrder), options.rawLayout);
            break;
        default:
            throw ArgumentError("Unsupported plain output format");
        }
    }
} // namespace placv::detail
