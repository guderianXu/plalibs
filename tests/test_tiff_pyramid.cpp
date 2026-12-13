#include <array>
#include <fstream>
#include <vector>

#include "platest_support.h"

PT_TEST(TiffPyramid, tiled_levels_and_window_reuse)
{
    using namespace placv;
    const auto dir = test::platestData("tiff_levels");
    const auto source = dir / "input.tif", target = dir / "input.tif.ovr";
    Image image(1031, 521, PixelType::UInt16, 3);
    ImageMetadata metadata;
    metadata.bands.resize(3);
    for (auto& band : metadata.bands)
    {
        band.noData = 65535;
    }
    auto& geo = metadata.geoTiff.emplace();
    geo.modelTransformation = {2, .5, 0, 100, -.25, -3, 0, 200, 0, 0, 1, 0, 0, 0, 0, 1};
    geo.keyDirectory = {1, 1, 0, 1, 1025, 0, 1, 2};
    image.setMetadata(metadata);
    for (std::size_t y = 0; y < image.height(); ++y)
    {
        auto row = image.row<std::uint16_t>(y);
        for (std::size_t i = 0; i < row.size(); ++i)
        {
            row[i] = static_cast<std::uint16_t>(i * 3 + y * 11);
        }
    }
    ImageWriteOptions write;
    write.byteOrder = ByteOrder::BigEndian;
    writeImage(source, image, write);
    TiffPyramidOptions options;
    options.readOptions.maxDecodedBytes = 2 << 20;
    options.maxLastEdge = 130;
    double last = 0;
    options.progress = [&](double fraction)
    {
        PT_EXPECT_TRUE(fraction >= last && fraction <= 1);
        last = fraction;
        return true;
    };
    std::filesystem::remove(target);
    PT_ASSERT_TRUE(buildTiffPyramid(source, target, options));
    PT_ASSERT_EQ(1.0, last);
    PT_ASSERT_FALSE(std::filesystem::exists(dir / "input.tif.ovr.building"));
    const auto levels = readTiffOverviews(target);
    PT_ASSERT_TRUE((levels == std::vector<Size>{{258, 131}, {129, 66}}));
    ImageReader base(target);
    PT_ASSERT_EQ(516U, base.info().width);
    PT_ASSERT_TRUE(base.metadata().bands[1].noData == 65535);
    const auto& matrix = base.metadata().geoTiff->modelTransformation;
    PT_ASSERT_EQ(2 * (1031.0 / 516), matrix[0]);
    PT_ASSERT_TRUE(matrix[3] > 101 && matrix[3] < 102);
    auto sample = base.readWindow({254, 254, 262, 7});
    const auto* address = sample.bytes().data();
    base.readWindow(sample, {254, 254, 262, 7});
    PT_ASSERT_TRUE(sample.bytes().data() == address);
    for (std::size_t y = 0; y < 7; ++y)
    {
        for (std::size_t x = 0; x < 262; ++x)
        {
            const auto sx = ((254 + x) * 1031 + 515) / 516;
            const auto sy = ((254 + y) * 521 + 260) / 261;
            PT_ASSERT_EQ(image.row<std::uint16_t>(sy)[sx * 3 + 2], sample.row<std::uint16_t>(y)[x * 3 + 2]);
        }
    }
    auto read = options.readOptions;
    read.tiffOverview = 2;
    const auto tiny = readImage(target, read);
    PT_ASSERT_EQ(129U, tiny.width());
    PT_ASSERT_EQ(66U, tiny.height());
    read.tiffOverview = 3;
    PT_ASSERT_THROW(readImageInfo(target, read), ImageReadError);
    PT_ASSERT_THROW(readTiffOverviews(target, 10), ImageReadError);
    PT_ASSERT_THROW(buildTiffPyramid(source, target), ImageWriteError);
    PT_ASSERT_THROW(buildTiffPyramid(source, source), ImageWriteError);
    PT_ASSERT_EQ(1031U, readImageInfo(source).width);
}

PT_TEST(TiffPyramid, cancellation_and_partial_output)
{
    using namespace placv;
    const auto dir = test::platestData("tiff_cancel");
    const auto input = dir / "in.tif", output = dir / "out.tif";
    writeImage(input, Image(1024, 512, PixelType::Float32));
    TiffPyramidOptions options;
    options.progress = [](double fraction) { return fraction < 0.25; };
    PT_ASSERT_FALSE(buildTiffPyramid(input, output, options));
    PT_ASSERT_FALSE(std::filesystem::exists(output));
    PT_ASSERT_FALSE(std::filesystem::exists(dir / "out.tif.building"));
    options.progress = [](double fraction) { return fraction < 1; };
    PT_ASSERT_FALSE(buildTiffPyramid(input, output, options));
    PT_ASSERT_FALSE(std::filesystem::exists(output));
    PT_ASSERT_FALSE(std::filesystem::exists(dir / "out.tif.building"));
    options.readOptions.maxDecodedBytes = 8;
    PT_ASSERT_THROW(buildTiffPyramid(input, output, options), ImageReadError);
    PT_ASSERT_FALSE(std::filesystem::exists(output));
}

PT_TEST(TiffPyramid, classic_subifd_and_cycle)
{
    using namespace placv;
    const auto path = test::platestData("subifd") / "small.tif";
    // Little-endian classic TIFF with one child IFD, a mask and a second unrelated page.
    auto fixture = [&](bool cycle)
    {
        std::ofstream file(path, std::ios::binary);
        auto put = [&](unsigned value, int bytes)
        {
            for (int i = 0; i < bytes; ++i)
            {
                file.put(static_cast<char>(value >> (8 * i)));
            }
        };
        file.write("II", 2);
        put(42, 2);
        put(8, 4);
        auto directory = [&](unsigned width, unsigned tag, unsigned value, unsigned next)
        {
            put(8, 2);
            auto field = [&](unsigned key, unsigned number)
            {
                put(key, 2);
                put(4, 2);
                put(1, 4);
                put(number, 4);
            };
            field(256, width);
            field(257, 1);
            field(258, 8);
            field(262, 1);
            field(273, 416);
            field(277, 1);
            field(279, width);
            field(tag, value);
            put(next, 4);
        };
        directory(8, 330, cycle ? 8 : 110, 212);
        directory(4, 254, 1, 0);
        directory(2, 254, 5, 314);
        directory(1, 254, 0, 0);
        file.write("abcdefgh", 8);
    };
    fixture(false);
    PT_ASSERT_TRUE((readTiffOverviews(path) == std::vector<Size>{{4, 1}}));
    ImageReadOptions read;
    read.tiffOverview = 1;
    const auto tile = readImageWindow(path, {3, 0, 1, 1}, read);
    PT_ASSERT_EQ(100, tile.row<std::uint8_t>(0)[0]);
    fixture(true);
    PT_ASSERT_THROW(readTiffOverviews(path), ImageReadError);
    PT_ASSERT_EQ(8U, readImageInfo(path).width);
}
