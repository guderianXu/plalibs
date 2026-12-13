#include <algorithm>
#include <limits>

#include "tiff.h"

namespace plamatch::detail
{
    namespace
    {
        std::size_t ceiling(std::size_t n, std::size_t d)
        {
            return n / d + (n % d != 0);
        }

        unsigned uniform(const tiff::Directory& directory, unsigned tag, unsigned fallback, unsigned channels)
        {
            if (!directory.has(tag))
            {
                return fallback;
            }
            const auto values = directory.integers(tag);
            if ((values.size() != 1 && values.size() != channels) || values.empty() ||
                values.front() > std::numeric_limits<unsigned>::max() ||
                !std::all_of(values.begin(), values.end(), [&](auto value) { return value == values.front(); }))
            {
                throw std::runtime_error("TIFF requires uniform sample types and bit depths");
            }
            return static_cast<unsigned>(values.front());
        }

        Image
        jpegBlock(const tiff::Directory& directory, std::span<const std::uint8_t> block, const DecodeOptions& options)
        {
            if (!directory.has(347))
            {
                return decodeJpeg(block, options);
            }
            const auto tables = directory.payload(347);
            const auto complete = [](auto bytes)
            {
                return bytes.size() >= 4 && bytes[0] == 255 && bytes[1] == 216 && bytes[bytes.size() - 2] == 255 &&
                       bytes.back() == 217;
            };
            if (!complete(tables) || !complete(block) || tables.size() > options.maxWorkingBytes ||
                block.size() > options.maxWorkingBytes - tables.size())
            {
                throw std::runtime_error("invalid TIFF JPEG tables or working limit exceeded");
            }
            std::vector<std::uint8_t> combined(tables.begin(), tables.end() - 2);
            combined.insert(combined.end(), block.begin() + 2, block.end());
            auto jpeg_options = options;
            jpeg_options.maxWorkingBytes -= combined.size();
            return decodeJpeg(combined, jpeg_options);
        }
    } // namespace

    SampleImage decodeTiff(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
    {
        const tiff::Directory directory(bytes, options);
        const auto width64 = directory.scalar(256), height64 = directory.scalar(257);
        if (width64 > 100000 || height64 > 100000)
        {
            throw std::runtime_error("TIFF dimensions exceed decoder limits");
        }
        const auto width = static_cast<std::size_t>(width64), height = static_cast<std::size_t>(height64);
        checkImageSize(width, height, options);
        const auto channels64 = directory.scalar(277, 1), photo64 = directory.scalar(262);
        const auto compression64 = directory.scalar(259, 1), planar64 = directory.scalar(284, 1);
        const auto predictor64 = directory.scalar(317, 1);
        if (channels64 < 1 || channels64 > 4 || photo64 > 6 || compression64 > 65535 ||
            (planar64 != 1 && planar64 != 2) || (predictor64 != 1 && predictor64 != 2))
        {
            throw std::runtime_error("unsupported TIFF sample layout, compression or predictor");
        }
        const auto channels = static_cast<unsigned>(channels64), photo = static_cast<unsigned>(photo64);
        const auto compression = static_cast<unsigned>(compression64);
        const auto bits = uniform(directory, 258, 1, channels);
        if (uniform(directory, 339, 1, channels) != 1 || directory.scalar(266, 1) != 1 ||
            directory.scalar(274, 1) < 1 || directory.scalar(274, 1) > 8)
        {
            throw std::runtime_error("TIFF requires unsigned samples and MSB-first fill order");
        }
        const bool gray = (photo == 0 || photo == 1) && (channels == 1 || channels == 2);
        const bool palette = photo == 3 && channels == 1;
        const bool rgb = photo == 2 && (channels == 3 || channels == 4);
        const bool jpeg = compression == 7;
        if ((!gray && !palette && !rgb && !(jpeg && photo == 6 && channels == 3)) ||
            (bits != 1 && bits != 2 && bits != 4 && bits != 8 && bits != 16) || ((rgb || jpeg) && bits < 8) ||
            (predictor64 == 2 && (bits < 8 || jpeg)) ||
            (jpeg && (bits != 8 || planar64 != 1 || (!rgb && photo != 6 && !(gray && channels == 1)))))
        {
            throw std::runtime_error("unsupported TIFF photometric interpretation or sample depth");
        }
        const auto output_channels = gray ? 1U : 3U;
        const auto storage = sampleStorage(width, height, output_channels, options);
        SampleImage result{width, height, output_channels, std::vector<float>(width * height * output_channels)};
        std::vector<std::uint64_t> colors;
        if (palette)
        {
            colors = directory.integers(320);
            if (colors.size() != 3 * (std::size_t{1} << bits) ||
                std::any_of(colors.begin(), colors.end(), [](auto value) { return value > 65535; }))
            {
                throw std::runtime_error("invalid TIFF color map");
            }
        }
        const bool tiled = directory.has(324);
        const auto bw64 = tiled ? directory.scalar(322) : width64;
        const auto bh64 = tiled ? directory.scalar(323) : directory.scalar(278, height64);
        if (bw64 == 0 || bh64 == 0 || bw64 > 100000 || (tiled && bh64 > 100000))
        {
            throw std::runtime_error("invalid TIFF strip or tile dimensions");
        }
        const auto bw = static_cast<std::size_t>(bw64);
        const auto bh = static_cast<std::size_t>(std::min<std::uint64_t>(bh64, tiled ? bh64 : height64));
        const auto across = ceiling(width, bw), down = ceiling(height, bh);
        const auto blocks = checkedProduct(across, down);
        const auto planes = planar64 == 2 ? channels : 1U;
        const auto offsets = directory.integers(tiled ? 324 : 273);
        const auto counts = directory.integers(tiled ? 325 : 279);
        if (offsets.size() != checkedProduct(blocks, planes) || counts.size() != offsets.size())
        {
            throw std::runtime_error("TIFF strip/tile table does not match image dimensions");
        }
        const auto tables_memory = checkedProduct(offsets.size() + counts.size() + colors.size(), 8);
        if (tables_memory > options.maxWorkingBytes - storage)
        {
            throw std::runtime_error("TIFF tables exceed working limit");
        }
        auto chunk_options = options;
        chunk_options.maxWorkingBytes -= storage + tables_memory;
        for (std::size_t plane = 0; plane < planes; ++plane)
        {
            for (std::size_t block = 0; block < blocks; ++block)
            {
                const auto x = (block % across) * bw, y = (block / across) * bh;
                const auto valid_w = std::min(bw, width - x), valid_h = std::min(bh, height - y);
                const auto block_h = tiled ? bh : valid_h;
                const auto index = plane * blocks + block;
                const auto encoded = directory.take(offsets[index], counts[index]);
                if (jpeg)
                {
                    const auto decoded = jpegBlock(directory, encoded, chunk_options);
                    if (decoded.width != bw || decoded.height < valid_h || decoded.height > bh)
                    {
                        throw std::runtime_error("TIFF JPEG block dimensions disagree with directory");
                    }
                    for (std::size_t row = 0; row < valid_h; ++row)
                    {
                        for (std::size_t col = 0; col < valid_w; ++col)
                        {
                            for (std::size_t c = 0; c < output_channels; ++c)
                            {
                                const auto value = decoded.rgb[(row * bw + col) * 3 + c] / 255.0F;
                                result.values[((y + row) * width + x + col) * output_channels + c] =
                                    photo == 0 ? 1.0F - value : value;
                            }
                        }
                    }
                    continue;
                }
                const auto row_channels = planar64 == 2 ? 1U : channels;
                const auto row_bytes = ceiling(checkedProduct(checkedProduct(bw, row_channels), bits), 8);
                const auto expected = checkedProduct(row_bytes, block_h);
                if (expected > chunk_options.maxWorkingBytes)
                {
                    throw std::runtime_error("TIFF decoded block exceeds working limit");
                }
                auto decoded = tiff::decompress(encoded, compression, expected);
                if (predictor64 == 2)
                {
                    tiff::undoPredictor(decoded, bw, block_h, row_channels, bits, directory.littleEndian());
                }
                const auto maximum = (std::uint32_t{1} << bits) - 1;
                for (std::size_t row = 0; row < valid_h; ++row)
                {
                    for (std::size_t col = 0; col < valid_w; ++col)
                    {
                        for (std::size_t c = 0; c < row_channels; ++c)
                        {
                            const auto channel = planar64 == 2 ? plane : c;
                            const auto bit = (col * row_channels + c) * bits;
                            const auto pos = row * row_bytes + bit / 8;
                            const unsigned sample =
                                bits == 16 ? (directory.littleEndian()
                                                  ? unsigned(decoded[pos]) + (unsigned(decoded[pos + 1]) << 8)
                                                  : (unsigned(decoded[pos]) << 8) + decoded[pos + 1])
                                           : (decoded[pos] >> (8 - bits - bit % 8)) & maximum;
                            const auto pixel = (y + row) * width + x + col;
                            if (palette)
                            {
                                for (std::size_t k = 0; k < 3; ++k)
                                {
                                    result.values[pixel * 3 + k] =
                                        static_cast<float>(colors[k * (std::size_t{1} << bits) + sample]) / 65535.0F;
                                }
                            }
                            else if (channel < output_channels)
                            {
                                const auto value = static_cast<float>(sample) / static_cast<float>(maximum);
                                result.values[pixel * output_channels + channel] = photo == 0 ? 1.0F - value : value;
                            }
                        }
                    }
                }
            }
        }
        return result;
    }
} // namespace plamatch::detail
