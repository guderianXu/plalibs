#include <bit>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        void pnmTests(const std::filesystem::path& root)
        {
            std::vector<std::uint8_t> pnm;
            text(pnm, "P5\n# high precision\n3 2\n65535\n");
            for (const auto value : {0U, 257U, 65535U, 32768U, 42U, 1000U})
            {
                append(pnm, value, 2, false);
            }
            const auto path = save(root, "precision.bin", pnm);
            auto image = placv::readImage(path);
            require(image.pixelType() == placv::PixelType::UInt16 && image.bands() == 1, "PNM lost 16-bit grayscale");
            require(image.at<std::uint16_t>(1, 0) == 257 && image.at<std::uint16_t>(0, 1) == 32768,
                    "PNM endian/orientation wrong");
            placv::ImageReadOptions options;
            options.maxDecodedBytes = 4;
            require(placv::readImageInfo(path, options).width == 3, "Header probe allocated pixels");
            readError(path, placv::IoErrorCode::ResourceLimit, options);
            auto window = placv::readImageWindow(path, {1, 1, 2, 1}, options);
            require(window.at<std::uint16_t>(0, 0) == 42 && window.at<std::uint16_t>(1, 0) == 1000,
                    "PNM window incorrect");
            require(window.metadata().attributes.at("placv.window.x") == "1", "Window origin missing");
            placv::ImageReader reader(path);
            static_cast<void>(reader.readWindow({0, 1, 1, 1}));
            require(reader.readWindow({0, 0, 1, 1}).at<std::uint16_t>(0, 0) == 0,
                    "Repeated reads retain stale stream state");
            auto moved = std::move(reader);
            throws<placv::StateError>([&] { static_cast<void>(reader.info()); });
            require(moved.info().height == 2, "Reader move lost header");
            pnm.clear();
            text(pnm, "P6\r\n1 1\r\n255\r\n");
            pnm.insert(pnm.end(), {10, 32, 35});
            image = placv::readImage(save(root, "separator.ppm", pnm));
            require(image.at<std::uint8_t>(0, 0, 0) == 10 && image.at<std::uint8_t>(0, 0, 2) == 35,
                    "Binary pixels were consumed as whitespace/comments");
            pnm.clear();
            text(pnm, "P2\n2 1\n1023\n257 # comment\n1023\n");
            image = placv::readImage(save(root, "ascii.pgm", pnm));
            require(image.at<std::uint16_t>(0, 0) == 257, "ASCII PNM lost raw values");
            pnm.clear();
            text(pnm, "P4\n9 1\n");
            pnm.insert(pnm.end(), {0xAA, 0x80});
            image = placv::readImageWindow(save(root, "bits.pbm", pnm), {7, 0, 2, 1});
            require(image.at<std::uint8_t>(0, 0) == 255 && image.at<std::uint8_t>(1, 0) == 0,
                    "Packed PBM ROI bit offset incorrect");
            pnm.clear();
            text(pnm, "P5\n1 1\n255\n");
            readError(save(root, "truncated.pgm", pnm), placv::IoErrorCode::TruncatedData);
            pnm.push_back(10);
            pnm[3] = '-';
            readError(save(root, "invalid.pgm", pnm), placv::IoErrorCode::InvalidData);
            pnm.clear();
            text(pnm, "P2\n1 1\n10\n11\n");
            readError(save(root, "maxval.pgm", pnm), placv::IoErrorCode::InvalidData);
        }

        void rawTests(const std::filesystem::path& root)
        {
            for (const auto layout : {placv::RawLayout::PixelInterleaved,
                                      placv::RawLayout::BandSequential,
                                      placv::RawLayout::LineInterleaved})
            {
                std::vector<std::uint8_t> data{0xFF, 0xFF};
                const auto add_sample = [&](std::size_t x, std::size_t y, std::size_t c)
                { append(data, x + y * 10 + c * 100 + 32768, 2, false); };
                if (layout == placv::RawLayout::BandSequential)
                {
                    for (std::size_t c = 0; c < 2; ++c)
                    {
                        for (std::size_t y = 0; y < 2; ++y)
                        {
                            for (std::size_t x = 0; x < 3; ++x)
                            {
                                add_sample(x, y, c);
                            }
                            data.push_back(0);
                            data.push_back(0);
                        }
                    }
                }
                else
                {
                    for (std::size_t y = 0; y < 2; ++y)
                    {
                        if (layout == placv::RawLayout::PixelInterleaved)
                        {
                            for (std::size_t x = 0; x < 3; ++x)
                            {
                                for (std::size_t c = 0; c < 2; ++c)
                                {
                                    add_sample(x, y, c);
                                }
                            }
                        }
                        else
                        {
                            for (std::size_t c = 0; c < 2; ++c)
                            {
                                for (std::size_t x = 0; x < 3; ++x)
                                {
                                    add_sample(x, y, c);
                                }
                            }
                        }
                        data.push_back(0);
                        data.push_back(0);
                    }
                }
                placv::ImageReadOptions options;
                options.raw = placv::RawImageOptions{{3, 2, 2, placv::PixelType::UInt16},
                                                     placv::ByteOrder::BigEndian,
                                                     layout,
                                                     2,
                                                     layout == placv::RawLayout::BandSequential ? 8U : 14U};
                const auto path = save(root, "layout-" + std::to_string(static_cast<int>(layout)) + ".raw", data);
                const auto image = placv::readImageWindow(path, {1, 1, 2, 1}, options);
                require(image.at<std::uint16_t>(0, 0, 0) == 32779 && image.at<std::uint16_t>(1, 0, 1) == 32880,
                        "RAW layout/padding/byte order incorrect");
            }
            std::vector<std::uint8_t> data;
            append(data, 0xFFFFFFFF, 4);
            append(data, 0x80000001, 4);
            const auto path = save(root, "uint32.raw", data);
            placv::ImageReadOptions options;
            options.raw = placv::RawImageOptions{{2, 1, 1, placv::PixelType::UInt32}};
            auto image = placv::readImage(path, options);
            require(image.at<std::uint32_t>(0, 0) == 0xFFFFFFFF && image.at<std::uint32_t>(1, 0) == 0x80000001,
                    "UInt32 precision lost");
            options.raw->info.pixelType = placv::PixelType::Int32;
            image = placv::readImage(path, options);
            require(image.at<std::int32_t>(0, 0) == -1, "Signed RAW interpretation incorrect");
            options.raw->rowStrideBytes = 1;
            readError(path, placv::IoErrorCode::InvalidData, options);
        }

        void pfmTests(const std::filesystem::path& root)
        {
            std::vector<std::uint8_t> data;
            text(data, "Pf\n2 2\n2.0\n");
            for (const auto value :
                 {3.5F, std::numeric_limits<float>::infinity(), -1.25F, std::numeric_limits<float>::quiet_NaN()})
            {
                append(data, std::bit_cast<std::uint32_t>(value), 4, false);
            }
            const auto image = placv::readImage(save(root, "float.pfm", data));
            require(image.pixelType() == placv::PixelType::Float32 && image.at<float>(0, 0) == -1.25F,
                    "PFM byte order or bottom-up layout incorrect");
            require(std::isnan(image.at<float>(1, 0)) && std::isinf(image.at<float>(1, 1)),
                    "PFM lost nonfinite pixels");
            require(image.metadata().bands[0].scale == 2.0 && image.at<float>(0, 1) == 3.5F,
                    "PFM calibration was silently applied");
        }

        void bmpTests(const std::filesystem::path& root)
        {
            std::vector<std::uint8_t> data;
            text(data, "BM");
            append(data, 70, 4);
            append(data, 0, 4);
            append(data, 54, 4);
            append(data, 40, 4);
            append(data, 2, 4);
            append(data, 2, 4);
            append(data, 1, 2);
            append(data, 24, 2);
            for (unsigned i = 0; i < 6; ++i)
            {
                append(data, 0, 4);
            }
            data.insert(data.end(), {255, 0, 0, 255, 255, 255, 0, 0, 0, 0, 255, 0, 255, 0, 0, 0});
            const auto image = placv::readImage(save(root, "padded.bmp", data));
            require(image.at<std::uint8_t>(0, 0, 0) == 255 && image.at<std::uint8_t>(0, 1, 2) == 255,
                    "BMP BGR/bottom-up conversion incorrect");
        }
    } // namespace

    void readerTests(const std::filesystem::path& root)
    {
        pnmTests(root);
        rawTests(root);
        pfmTests(root);
        bmpTests(root);
        readError(root / "missing.img", placv::IoErrorCode::OpenFailed);
        const std::array<std::uint8_t, 4> unknown{1, 2, 3, 4};
        readError(save(root, "unknown.bin", unknown), placv::IoErrorCode::UnsupportedFormat);
        const auto unicode_root = root / std::filesystem::path(u"行星影像");
        std::filesystem::create_directories(unicode_root);
        std::vector<std::uint8_t> data;
        text(data, "P5\n1 1\n255\n");
        data.push_back(73);
        require(placv::readImage(save(unicode_root, "pixel.pgm", data)).at<std::uint8_t>(0, 0) == 73,
                "Unicode filesystem path failed");
    }
} // namespace test
