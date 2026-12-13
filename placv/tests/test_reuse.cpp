#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <utility>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        void same(const Image& actual, const Image& expected)
        {
            require(actual.info() == expected.info() &&
                        std::equal(actual.bytes().begin(), actual.bytes().end(), expected.bytes().begin()),
                    "Reused result differs from independent result");
        }

        template <typename T> void splitReuse()
        {
            Image parent(6, 4, pixelTypeOf<T>(), 3);
            for (std::size_t i = 0; i < parent.samples<T>().size(); ++i)
            {
                parent.samples<T>()[i] = static_cast<T>(i % 100);
            }
            const ConstImageView source = parent.view({1, 1, 3, 2});
            std::vector<Image> bands(3);
            split(source, bands);
            std::array<const T*, 3> pointers;
            for (std::size_t c = 0; c < bands.size(); ++c)
            {
                pointers[c] = bands[c].samples<T>().data();
                ImageMetadata metadata;
                metadata.attributes["stale"] = "clear";
                bands[c].setMetadata(metadata);
            }
            split(source, bands);
            for (std::size_t c = 0; c < bands.size(); ++c)
            {
                require(bands[c].samples<T>().data() == pointers[c] && bands[c].metadata().attributes.empty(),
                        "split failed to reuse pixels/clear metadata");
                for (std::size_t y = 0; y < source.height(); ++y)
                {
                    for (std::size_t x = 0; x < source.width(); ++x)
                    {
                        require(bands[c].at<T>(x, y) == source.at<T>(x, y, c), "split lost ROI stride/band order");
                    }
                }
            }
            same(merge(bands), convertTo(source, pixelTypeOf<T>()));
            // Only one wrong layout is replaced; remaining buffers retain their addresses.
            bands[1] = Image(1, 1, pixelTypeOf<T>());
            split(source, bands);
            require(bands[0].samples<T>().data() == pointers[0] && bands[2].samples<T>().data() == pointers[2],
                    "split replaced matching bands while preparing another band");
            throws<placv::ArgumentError>([&] { split(source, std::span<Image>(bands).first(2)); });
            require(bands[0].samples<T>().data() == pointers[0], "Invalid output count changed split destinations");
        }

        void splitAliasingAndOwnership()
        {
            std::array<Image, 2> outputs;
            outputs[0] = Image(2, 2);
            outputs[0].at<std::uint8_t>(0, 0) = 77;
            outputs[1] = Image(3, 2, PixelType::UInt8, 2);
            const std::uint8_t* pointer = outputs[0].samples<std::uint8_t>().data();
            throws<placv::ArgumentError>([&] { split(outputs[1], outputs); });
            require(outputs[0].samples<std::uint8_t>().data() == pointer && outputs[0].at<std::uint8_t>(0, 0) == 77,
                    "split changed an earlier output before rejecting a later alias");
            ImageMetadata metadata;
            metadata.attributes["name"] = "original";
            outputs[0].setMetadata(metadata);
            Image copy = outputs[0].clone();
            copy.at<std::uint8_t>(0, 0) = 12;
            metadata.attributes["name"] = "copy";
            copy.setMetadata(metadata);
            require(outputs[0].at<std::uint8_t>(0, 0) == 77 &&
                        outputs[0].metadata().attributes.at("name") == "original",
                    "clone shares pixel or metadata ownership");
            const std::uint8_t* copied_pixels = copy.samples<std::uint8_t>().data();
            std::vector<Image> images;
            images.push_back(std::move(copy));
            images.emplace_back(ImageInfo{1, 1, 1, PixelType::UInt8});
            require(copy.empty() && images.front().samples<std::uint8_t>().data() == copied_pixels,
                    "Move-only Image lost storage in vector reallocation");
            require(Image{}.clone().empty(), "Cloning an empty Image is invalid");
        }

        void readReuse(const std::filesystem::path& path, ImageReadOptions options = {})
        {
            const Image expected = readImage(path, options);
            Image output;
            readImage(path, output, options);
            const std::byte* pointer = output.bytes().data();
            for (unsigned iteration = 0; iteration < 3; ++iteration)
            {
                std::fill(output.bytes().begin(), output.bytes().end(), std::byte{77});
                readImage(path, output, options);
                same(output, expected);
                require(output.bytes().data() == pointer && output.metadata().sourcePath == path,
                        "readImage did not reuse pixels/install current metadata");
            }
            ImageReader reader(path, options);
            reader.read(output);
            require(output.bytes().data() == pointer, "ImageReader::read did not reuse storage");
            const ImageRegion region{1, 1, 2, 2};
            const Image expected_window = reader.readWindow(region);
            Image window;
            readImageWindow(path, window, region, options);
            pointer = window.bytes().data();
            reader.readWindow(window, region);
            same(window, expected_window);
            require(window.bytes().data() == pointer && window.metadata().attributes.at("placv.window.x") == "1",
                    "Window reading failed to reuse pixels/update origin");
        }

        template <typename T> void rawReuse(const std::filesystem::path& root)
        {
            Image source(4, 3, pixelTypeOf<T>(), 2);
            for (std::size_t i = 0; i < source.samples<T>().size(); ++i)
            {
                source.samples<T>()[i] = static_cast<T>(i);
            }
            source.samples<T>()[0] = std::numeric_limits<T>::lowest();
            source.samples<T>()[1] = std::numeric_limits<T>::max();
            const std::filesystem::path path = root / (std::string(pixelTypeName(pixelTypeOf<T>())) + ".raw");
            ImageWriteOptions write_options;
            write_options.rawLayout = RawLayout::BandSequential;
            write_options.byteOrder = ByteOrder::BigEndian;
            writeImage(path, source, write_options);
            ImageReadOptions read_options;
            read_options.raw = RawImageOptions{source.info(), ByteOrder::BigEndian, RawLayout::BandSequential};
            Image output;
            readImage(path, output, read_options);
            same(output, source);
            readReuse(path, read_options);
        }

        void formats(const std::filesystem::path& root)
        {
            for (const std::size_t bands : {std::size_t{1}, std::size_t{3}})
            {
                Image source(4, 3, PixelType::UInt8, bands);
                for (std::size_t i = 0; i < source.samples<std::uint8_t>().size(); ++i)
                {
                    source.samples<std::uint8_t>()[i] = static_cast<std::uint8_t>(i * 3);
                }
                for (const char* extension : {".png", ".jpg", ".bmp", ".tif", ".pnm"})
                {
                    const std::filesystem::path path = root / (std::to_string(bands) + extension);
                    writeImage(path, source);
                    readReuse(path);
                }
            }
            Image wide(4, 3, PixelType::UInt16);
            std::fill(wide.samples<std::uint16_t>().begin(), wide.samples<std::uint16_t>().end(), std::uint16_t{60000});
            for (const char* extension : {".png", ".pgm", ".tif"})
            {
                const std::filesystem::path path = root / (std::string("wide") + extension);
                writeImage(path, wide);
                readReuse(path);
            }
            Image floating(4, 3, PixelType::Float32);
            std::fill(floating.samples<float>().begin(), floating.samples<float>().end(), -2.5F);
            writeImage(root / "float.pfm", floating);
            readReuse(root / "float.pfm");
            const std::string ascii = "P2\n4 3\n65535\n1 2 3 4 5 6 7 8 9 10 11 60000\n";
            readReuse(
                save(root, "ascii.pgm", std::span(reinterpret_cast<const std::uint8_t*>(ascii.data()), ascii.size())));
        }

        void errorsAndGeoMetadata(const std::filesystem::path& root)
        {
            Image output({3, 2, 1, PixelType::UInt8, ColorModel::Gray});
            std::fill(output.samples<std::uint8_t>().begin(), output.samples<std::uint8_t>().end(), std::uint8_t{77});
            ImageMetadata old_metadata;
            old_metadata.attributes["old"] = "keep";
            output.setMetadata(old_metadata);
            const Image saved = output.clone();
            throws<ImageReadError>([&] { readImage(root / "missing.tif", output); });
            same(output, saved);
            const std::string ascii = "P2\n3 2\n255\n1 2 3 4 5 999\n";
            const std::filesystem::path path =
                save(root, "late.pgm", std::span(reinterpret_cast<const std::uint8_t*>(ascii.data()), ascii.size()));
            ImageReadOptions limited;
            limited.maxDecodedBytes = 1;
            throws<ImageReadError>([&] { readImage(path, output, limited); });
            same(output, saved);
            require(output.metadata().attributes.at("old") == "keep", "Preflight error cleared old metadata");
            throws<ImageReadError>([&] { readImage(path, output); });
            require(output.at<std::uint8_t>(0, 0) == 1 && output.metadata().attributes.empty(),
                    "Late decode failure left stale metadata on a partially written reused buffer");
            output = Image(1, 1);
            output.at<std::uint8_t>(0, 0) = 77;
            output.setMetadata(old_metadata);
            throws<ImageReadError>([&] { readImage(path, output); });
            require(output.size() == Size{1, 1} && output.at<std::uint8_t>(0, 0) == 77 &&
                        output.metadata().attributes.at("old") == "keep",
                    "Failed replacement read modified old destination");

            Image source(4, 3, PixelType::UInt16);
            ImageMetadata metadata;
            metadata.bands.resize(1);
            metadata.bands[0].noData = 65535;
            metadata.geoTiff = GeoTiffMetadata{};
            metadata.geoTiff->modelPixelScale = {2, 3, 0};
            metadata.geoTiff->modelTiepoints = {0, 0, 0, 100, 200, 0};
            source.setMetadata(metadata);
            const std::filesystem::path geo_path = root / "geo.tif";
            writeImage(geo_path, source);
            readReuse(geo_path);
            ImageReader reader(geo_path);
            reader.readWindow(output, {1, 1, 2, 2});
            const std::byte* pointer = output.bytes().data();
            reader.readWindow(output, {2, 1, 2, 2});
            require(output.bytes().data() == pointer && output.metadata().geoTiff->modelTiepoints[0] == -2 &&
                        output.metadata().geoTiff->modelTiepoints[1] == -1 &&
                        output.metadata().bands[0].noData == 65535,
                    "Reused window lost/cumulatively shifted GeoTIFF or NoData metadata");
            throws<placv::RangeError>([&] { reader.readWindow(output, {4, 0, 1, 1}); });
            require(output.bytes().data() == pointer && output.metadata().geoTiff->modelTiepoints[0] == -2,
                    "Invalid window modified reused output");
        }
    } // namespace

    void reuseTests(const std::filesystem::path& root)
    {
        splitReuse<std::uint8_t>();
        splitReuse<std::int8_t>();
        splitReuse<std::uint16_t>();
        splitReuse<std::int16_t>();
        splitReuse<std::uint32_t>();
        splitReuse<std::int32_t>();
        splitReuse<float>();
        splitReuse<double>();
        splitAliasingAndOwnership();
        rawReuse<std::uint8_t>(root);
        rawReuse<std::int8_t>(root);
        rawReuse<std::uint16_t>(root);
        rawReuse<std::int16_t>(root);
        rawReuse<std::uint32_t>(root);
        rawReuse<std::int32_t>(root);
        rawReuse<float>(root);
        rawReuse<double>(root);
        formats(root);
        errorsAndGeoMetadata(root);
    }
} // namespace test
