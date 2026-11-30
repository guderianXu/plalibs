#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <optional>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;
        GeoTiffMetadata reference(bool matrix, bool point)
        {
            GeoTiffMetadata geo;
            if (matrix)
            {
                geo.modelTransformation = {2, .5, 0, 100, -.25, -3, 0, 200, 0, 0, 1, 0, 0, 0, 0, 1};
            }
            else
            {
                geo.modelPixelScale = {2, 3, 0};
                geo.modelTiepoints = {0, 0, 0, 100, 200, 0, 7, 9, 0, 114, 173, 0};
            }
            geo.asciiParams = "Mars custom CRS|";
            geo.asciiParams.push_back('\0');
            geo.doubleParams = {3396190, 3376200, -0.0};
            geo.rpcCoefficients.resize(92, 0);
            geo.rpcCoefficients[2] = 99;
            geo.rpcCoefficients[3] = 50;
            geo.keyDirectory = {
                1,    1,     0,  6, 1024, 0, 1, 2,     1025, 0,     1, static_cast<std::uint16_t>(point ? 2 : 1),
                1026, 34737, 16, 0, 2048, 0, 1, 32767, 2057, 34736, 1, 0,
                2058, 34736, 1,  1};
            return geo;
        }
        void sameGeo(const GeoTiffMetadata& actual, const GeoTiffMetadata& expected)
        {
            require(actual.modelPixelScale == expected.modelPixelScale &&
                        actual.modelTiepoints == expected.modelTiepoints &&
                        actual.modelTransformation == expected.modelTransformation &&
                        actual.keyDirectory == expected.keyDirectory && actual.asciiParams == expected.asciiParams &&
                        actual.doubleParams.size() == expected.doubleParams.size() &&
                        actual.rpcCoefficients == expected.rpcCoefficients,
                    "GeoTIFF coordinate/CRS tags changed");
            for (std::size_t i = 0; i < actual.doubleParams.size(); ++i)
            {
                require(std::bit_cast<std::uint64_t>(actual.doubleParams[i]) ==
                            std::bit_cast<std::uint64_t>(expected.doubleParams[i]),
                        "GeoTIFF DOUBLE parameter bits changed");
            }
        }
        struct Field
        {
            unsigned id, type;
            std::size_t count;
            std::vector<std::uint8_t> data;
        };
        // Independent minimal TIFF fixture; no PlaCV writer involved in input construction.
        std::vector<std::uint8_t> fixture(const GeoTiffMetadata& geo, bool little, bool big,
                                          std::size_t strip_count = 1, bool floating_predictor = false)
        {
            std::vector<Field> fields;
            const unsigned inline_bytes = big ? 8 : 4;
            const unsigned long_type = big ? 16 : 4;
            const std::function<void(unsigned, unsigned, std::uint64_t)> scalar =
                [&](unsigned id, unsigned type, std::uint64_t value) -> void
            {
                Field field{id, type, 1, {}};
                append(field.data, value, type == 3 ? 2 : inline_bytes, little);
                fields.push_back(std::move(field));
            };
            const std::array<std::uint8_t, 12> zero_float_block{120, 156, 99, 96, 24, 218, 0, 0, 0, 192, 0, 1};
            const std::size_t height = strip_count == 1 ? 6 : strip_count;
            const std::size_t rows_per_strip = height / strip_count;
            const std::size_t strip_bytes = floating_predictor ? zero_float_block.size() : 16 * rows_per_strip;
            scalar(256, long_type, 8);
            scalar(257, long_type, height);
            scalar(258, 3, floating_predictor ? 32 : 16);
            scalar(259, 3, floating_predictor ? 8 : 1);
            scalar(262, 3, 1);
            fields.push_back({273, long_type, strip_count, std::vector<std::uint8_t>(strip_count * inline_bytes)});
            scalar(277, 3, 1);
            scalar(278, long_type, rows_per_strip);
            Field counts{279, long_type, strip_count, {}};
            for (std::size_t strip = 0; strip < strip_count; ++strip)
            {
                append(counts.data, strip_bytes, inline_bytes, little);
            }
            fields.push_back(std::move(counts));
            if (floating_predictor)
            {
                scalar(317, 3, 3);
                scalar(339, 3, 3);
            }
            for (const unsigned tag : {33550U, 33922U, 34264U, 34736U, 50844U})
            {
                const std::vector<double>& values = tag == 33550   ? geo.modelPixelScale
                                                    : tag == 33922 ? geo.modelTiepoints
                                                    : tag == 34264 ? geo.modelTransformation
                                                    : tag == 34736 ? geo.doubleParams
                                                                   : geo.rpcCoefficients;
                if (values.empty())
                {
                    continue;
                }
                Field field{tag, 12, values.size(), {}};
                for (const double value : values)
                {
                    append(field.data, std::bit_cast<std::uint64_t>(value), 8, little);
                }
                fields.push_back(std::move(field));
            }
            if (!geo.keyDirectory.empty())
            {
                Field keys{34735, 3, geo.keyDirectory.size(), {}};
                for (const std::uint16_t value : geo.keyDirectory)
                {
                    append(keys.data, value, 2, little);
                }
                fields.push_back(std::move(keys));
            }
            if (!geo.asciiParams.empty())
            {
                fields.push_back({34737, 2, geo.asciiParams.size(), {geo.asciiParams.begin(), geo.asciiParams.end()}});
            }
            const std::string xml =
                "<GDALMetadata><Item name=\"DESCRIPTION\" sample=\"0\" role=\"description\">Mars</Item></GDALMetadata>";
            fields.push_back({42112, 2, xml.size() + 1, {xml.begin(), xml.end()}});
            fields.back().data.push_back(0);
            fields.push_back({42113, 2, 6, {'-', '9', '9', '9', '9', 0}});
            std::sort(fields.begin(), fields.end(), [](const Field& a, const Field& b) -> bool { return a.id < b.id; });
            const std::size_t start = big ? 16 : 8;
            const std::size_t after_directory = start + (big ? 8 : 2) + fields.size() * (big ? 20 : 12) + inline_bytes;
            std::vector<std::uint8_t> external;
            std::vector<std::uint8_t> directory;
            append(directory, fields.size(), big ? 8 : 2, little);
            std::size_t pixels = after_directory;
            for (const Field& field : fields)
            {
                if (field.data.size() > inline_bytes)
                {
                    pixels += field.data.size();
                }
            }
            for (Field& field : fields)
            {
                append(directory, field.id, 2, little);
                append(directory, field.type, 2, little);
                append(directory, field.count, big ? 8 : 4, little);
                if (field.id == 273)
                {
                    field.data.clear();
                    for (std::size_t strip = 0; strip < strip_count; ++strip)
                    {
                        append(field.data, pixels + strip * strip_bytes, inline_bytes, little);
                    }
                }
                if (field.data.size() <= inline_bytes)
                {
                    directory.insert(directory.end(), field.data.begin(), field.data.end());
                    directory.insert(directory.end(), inline_bytes - field.data.size(), std::uint8_t{0});
                }
                else
                {
                    append(directory, after_directory + external.size(), inline_bytes, little);
                    external.insert(external.end(), field.data.begin(), field.data.end());
                }
            }
            append(directory, 0, inline_bytes, little);
            std::vector<std::uint8_t> bytes;
            bytes.push_back(little ? 'I' : 'M');
            bytes.push_back(little ? 'I' : 'M');
            append(bytes, big ? 43 : 42, 2, little);
            if (big)
            {
                append(bytes, 8, 2, little);
                append(bytes, 0, 2, little);
            }
            append(bytes, start, inline_bytes, little);
            bytes.insert(bytes.end(), directory.begin(), directory.end());
            bytes.insert(bytes.end(), external.begin(), external.end());
            if (floating_predictor)
            {
                bytes.insert(bytes.end(), zero_float_block.begin(), zero_float_block.end());
            }
            else if (strip_count > 1)
            {
                bytes.resize(pixels + strip_bytes * strip_count);
            }
            else
            {
                for (std::size_t i = 0; i < 48; ++i)
                {
                    append(bytes, i * 1000, 2, little);
                }
            }
            return bytes;
        }
        void roundTrip(const std::filesystem::path& root)
        {
            for (const bool matrix : {false, true})
            {
                for (const bool point : {false, true})
                {
                    const GeoTiffMetadata geo = reference(matrix, point);
                    for (const bool input_little : {false, true})
                    {
                        for (const bool input_big : {false, true})
                        {
                            const std::filesystem::path input =
                                save(root, "input.tif", fixture(geo, input_little, input_big));
                            const std::optional<GeoTiffMetadata> tags = readGeoTiffMetadata(input);
                            require(tags.has_value(), "Standalone GeoTIFF read did not return the tags");
                            sameGeo(*tags, geo);
                            ImageReader reader(input);
                            require(reader.metadata().geoTiff.has_value(), "GeoTIFF metadata missing in header read");
                            sameGeo(*reader.metadata().geoTiff, geo);
                            const Image image = reader.read();
                            require(image.metadata().bands.at(0).noData == -9999, "GeoTIFF NoData lost");
                            for (const bool output_little : {false, true})
                            {
                                for (const bool output_big : {false, true})
                                {
                                    ImageWriteOptions options;
                                    options.byteOrder = output_little ? ByteOrder::LittleEndian : ByteOrder::BigEndian;
                                    options.forceBigTiff = output_big;
                                    writeImage(root / "output.tif", image, options);
                                    const Image restored = readImage(root / "output.tif");
                                    require(restored.metadata().geoTiff.has_value(),
                                            "Owning Image write lost georeferencing");
                                    sameGeo(*restored.metadata().geoTiff, geo);
                                    require(restored.metadata().attributes.at("tiff.gdal_metadata") ==
                                                    image.metadata().attributes.at("tiff.gdal_metadata") &&
                                                restored.metadata().bands.at(0).noData == -9999 &&
                                                std::equal(image.bytes().begin(),
                                                           image.bytes().end(),
                                                           restored.bytes().begin()),
                                            "GeoTIFF round trip changed GDAL metadata or pixels");
                                }
                            }
                            const Image cropped = reader.readWindow({2, 1, 3, 2});
                            const GeoTiffMetadata& shifted = *cropped.metadata().geoTiff;
                            require(shifted.rpcCoefficients[2] == 98 && shifted.rpcCoefficients[3] == 48,
                                    "Crop failed to shift RPC line/sample offsets");
                            if (matrix)
                            {
                                require(shifted.modelTransformation[3] == 104.5 &&
                                            shifted.modelTransformation[7] == 196.5,
                                        "Rotated/sheared GeoTIFF crop translation is wrong");
                            }
                            else
                            {
                                require(shifted.modelTiepoints[0] == -2 && shifted.modelTiepoints[1] == -1 &&
                                            shifted.modelTiepoints[6] == 5 && shifted.modelTiepoints[7] == 8,
                                        "GeoTIFF crop failed to shift all raster tiepoints");
                            }
                            require(shifted.keyDirectory == geo.keyDirectory, "Crop changed CRS or PixelIsPoint");
                            writeImage(root / "cropped.tif", cropped);
                            sameGeo(*readImage(root / "cropped.tif").metadata().geoTiff, shifted);
                            ImageWriteOptions view_options;
                            view_options.metadata = image.metadata().forWindow({2, 1, 3, 2});
                            writeImage(root / "view.tif", image.view({2, 1, 3, 2}), view_options);
                            sameGeo(*readImage(root / "view.tif").metadata().geoTiff, shifted);
                        }
                    }
                }
            }
        }
        void readTagsOnly(const std::filesystem::path& root)
        {
            const GeoTiffMetadata geo = reference(false, false);
            const std::filesystem::path floating = save(root, "float-predictor.tif", fixture(geo, true, true, 1, true));
            readError(floating, IoErrorCode::UnsupportedFormat);
            const std::optional<GeoTiffMetadata> floating_tags = readGeoTiffMetadata(floating);
            require(floating_tags.has_value(), "Floating predictor prevented a GeoTIFF tag read");
            sameGeo(*floating_tags, geo);

            const std::filesystem::path many_strips =
                save(root, "many-strips.tif", fixture(geo, true, true, 46080));
            readError(many_strips, IoErrorCode::ResourceLimit);
            const std::optional<GeoTiffMetadata> large_tags = readGeoTiffMetadata(many_strips);
            require(large_tags.has_value(), "Strip tables consumed the GeoTIFF tag budget");
            sameGeo(*large_tags, geo);

            const std::filesystem::path no_tags = save(root, "plain.tif", fixture({}, true, false));
            require(!readGeoTiffMetadata(no_tags), "Plain TIFF unexpectedly returned GeoTIFF data");

            PT_ASSERT_THROW_CHECK(static_cast<void>(readGeoTiffMetadata(many_strips, 16)), ImageReadError,
                ([&many_strips](const ImageReadError& error)
                {
                    PT_ASSERT_EQ(IoErrorCode::ResourceLimit, error.code());
                    PT_ASSERT_EQ(many_strips, error.path());
                }));
        }
        void errors(const std::filesystem::path& root)
        {
            Image multi(2, 2, PixelType::Float32, 2);
            ImageMetadata nan_metadata;
            nan_metadata.bands.resize(2);
            nan_metadata.bands[0].noData = std::numeric_limits<double>::quiet_NaN();
            nan_metadata.bands[1].noData = std::numeric_limits<double>::quiet_NaN();
            multi.setMetadata(nan_metadata);
            writeImage(root / "nan-nodata.tif", multi);
            const Image restored_nan = readImage(root / "nan-nodata.tif");
            require(std::isnan(*restored_nan.metadata().bands.at(1).noData), "TIFF NaN NoData lost");
            nan_metadata.bands[1].noData = -9999;
            multi.setMetadata(nan_metadata);
            const std::filesystem::path mismatched =
                save(root, "different-nodata.tif", std::array<std::uint8_t, 3>{1, 2, 3});
            throws<ImageWriteError>([&]() -> void { writeImage(mismatched, multi); });
            require(std::filesystem::file_size(mismatched) == 3, "Different band NoData truncated the target");
            Image image(8, 6, PixelType::UInt16);
            ImageMetadata metadata;
            metadata.geoTiff = reference(false, false);
            image.setMetadata(metadata);
            const std::filesystem::path protected_path =
                save(root, "protected.png", std::array<std::uint8_t, 3>{1, 2, 3});
            throws<ImageWriteError>([&]() -> void { writeImage(protected_path, image); });
            require(std::filesystem::file_size(protected_path) == 3, "Metadata rejection truncated the target");
            ImageWriteOptions discard;
            discard.preserveMetadata = false;
            writeImage(root / "pixels.png", image, discard);
            require(!readImage(root / "pixels.png").metadata().geoTiff,
                    "Explicit pixel-only output retained georeferencing");
            ImageWriteOptions invalid;
            invalid.metadata = metadata;
            invalid.metadata->geoTiff->keyDirectory[15] = 65535;
            const std::filesystem::path target = save(root, "protected.tif", std::array<std::uint8_t, 3>{1, 2, 3});
            throws<ImageWriteError>([&]() -> void { writeImage(target, image, invalid); });
            require(std::filesystem::file_size(target) == 3, "Invalid GeoKey truncated the target");
            GeoTiffMetadata bad = reference(false, false);
            bad.keyDirectory[15] = 65535;
            const std::filesystem::path broken = save(root, "bad-geokey.tif", fixture(bad, true, false));
            readError(broken, IoErrorCode::InvalidData);
            PT_ASSERT_THROW_CHECK(static_cast<void>(readGeoTiffMetadata(broken)), ImageReadError,
                ([&broken](const ImageReadError& error)
                {
                    PT_ASSERT_EQ(IoErrorCode::InvalidData, error.code());
                    PT_ASSERT_EQ(broken, error.path());
                }));
            GeoTiffMetadata nonfinite = reference(true, false);
            nonfinite.modelTransformation[3] = std::numeric_limits<double>::infinity();
            throws<placv::ArgumentError>([&]() -> void { nonfinite.validate(); });
            ImageReadOptions budget;
            budget.maxHeaderBytes = 16;
            const std::filesystem::path valid = save(root, "budget.tif", fixture(reference(false, false), true, false));
            readError(valid, IoErrorCode::ResourceLimit, budget);
        }
    } // namespace
    void geoTiffTests(const std::filesystem::path& root)
    {
        roundTrip(root);
        readTagsOnly(root);
        errors(root);
    }
} // namespace test
