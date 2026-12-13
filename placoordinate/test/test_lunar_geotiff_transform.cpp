#include "placoordinate/transform/LunarGeoTiffTransform.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    struct GeoTiffMetadata
    {
        std::vector<double> modelPixelScale{118.4505876, 118.4505876, 0};
        std::vector<double> modelTiepoints{0, 0, 0, -5458203.076608, 2729101.538304, 0};
        std::vector<double> modelTransformation;
        std::vector<std::uint16_t> keyDirectory{1, 1, 0, 0};
        std::vector<double> doubleParams;
        std::string asciiParams;

        void shortKey(std::uint16_t id, std::uint16_t value)
        {
            keyDirectory.insert(keyDirectory.end(), {id, 0, 1, value});
            ++keyDirectory[3];
        }

        void doubleKey(std::uint16_t id, double value)
        {
            keyDirectory.insert(keyDirectory.end(), {id, 34736, 1, static_cast<std::uint16_t>(doubleParams.size())});
            doubleParams.push_back(value);
            ++keyDirectory[3];
        }
    };

    GeoTiffMetadata lunarTags(std::uint16_t method, std::uint16_t rasterType = 1)
    {
        GeoTiffMetadata tags;
        tags.shortKey(1024, 1);
        tags.shortKey(1025, rasterType);
        tags.shortKey(2048, 32767);
        tags.doubleKey(2055, 0.0174532925199433);
        tags.shortKey(2056, 32767);
        tags.doubleKey(2057, 1737400.0);
        tags.doubleKey(2058, 1737400.0);
        tags.doubleKey(2061, 0.0);
        tags.shortKey(3072, 32767);
        tags.shortKey(3075, method);
        tags.shortKey(3076, 9001);
        return tags;
    }

    using placoordinate::LunarGeoTiffTransform;
}

TEST(LunarGeoTiffTransformTest, ReadsLolaPixelCenterAndRecoversThePixel)
{
    // OGC GeoTIFF 1.1 Annex F.3.4, Lunar LRO LOLA global DEM.
    auto tags = lunarTags(17);
    tags.doubleKey(3078, 0.0);
    tags.doubleKey(3088, 0.0);
    tags.doubleKey(3089, 0.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);

    const auto map = transform.pixelToMap({0.0, 0.0});
    EXPECT_NEAR(map.x, -5458143.8513142, 1e-8);
    EXPECT_NEAR(map.y, 2729042.3130102, 1e-8);
    const auto geographic = transform.mapToLonLat(map);
    EXPECT_NEAR(geographic.longitudeDegrees, -179.99804688361021, 1e-10);
    EXPECT_NEAR(geographic.latitudeDegrees, 89.99804687930508, 1e-10);

    const auto xyz = transform.lonLatToBodyFixed(geographic, 123.0);
    const auto restored = transform.bodyFixedToLonLat(xyz);
    const auto pixel = transform.mapToPixel(transform.lonLatToMap(restored.lonLat));
    EXPECT_NEAR(pixel.column, 0.0, 1e-8);
    EXPECT_NEAR(pixel.row, 0.0, 1e-8);
    EXPECT_NEAR(restored.heightMetres, 123.0, 1e-8);
}

TEST(LunarGeoTiffTransformTest, AppliesRotatedRasterMatrixAtPixelIsPointSamples)
{
    auto tags = lunarTags(17, 2);
    tags.modelPixelScale.clear();
    tags.modelTiepoints.clear();
    tags.modelTransformation = {3, 2, 0, 100, -1, -4, 0, 200, 0, 0, 0, 0, 0, 0, 0, 1};
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.pixelToMap({2.5, 1.25});
    EXPECT_DOUBLE_EQ(map.x, 110.0);
    EXPECT_DOUBLE_EQ(map.y, 192.5);
    const auto pixel = transform.mapToPixel(map);
    EXPECT_NEAR(pixel.column, 2.5, 1e-12);
    EXPECT_NEAR(pixel.row, 1.25, 1e-12);
}

TEST(LunarGeoTiffTransformTest, UsesEquirectangularTrueScaleAndOriginParameters)
{
    auto tags = lunarTags(17);
    tags.doubleKey(3078, 30.0);
    tags.doubleKey(3080, 10.0);
    tags.doubleKey(3081, 5.0);
    tags.doubleKey(3082, 1000.0);
    tags.doubleKey(3083, -2000.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.lonLatToMap({40.0, 15.0});
    EXPECT_NEAR(map.x, 788823.7538551325, 1e-7);
    EXPECT_NEAR(map.y, 301233.50424149475, 1e-7);
    const auto restored = transform.mapToLonLat(map);
    EXPECT_NEAR(restored.longitudeDegrees, 40.0, 1e-12);
    EXPECT_NEAR(restored.latitudeDegrees, 15.0, 1e-12);
}

TEST(LunarGeoTiffTransformTest, NorthPolarUsesScaleAtPoleAndFalseOffsets)
{
    auto tags = lunarTags(15);
    tags.doubleKey(3081, 90.0);
    tags.doubleKey(3095, 10.0);
    tags.doubleKey(3092, 0.994);
    tags.doubleKey(3082, 2000.0);
    tags.doubleKey(3083, 3000.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.lonLatToMap({30.0, 80.0});
    // Reference values calculated with PROJ using the same spherical definition.
    EXPECT_NEAR(map.x, 105352.18537700608, 1e-7);
    EXPECT_NEAR(map.y, -280957.7955746125, 1e-7);
    const auto restored = transform.mapToLonLat(map);
    EXPECT_NEAR(restored.longitudeDegrees, 30.0, 1e-12);
    EXPECT_NEAR(restored.latitudeDegrees, 80.0, 1e-12);
    EXPECT_DOUBLE_EQ(transform.mapToLonLat({2000.0, 3000.0}).latitudeDegrees, 90.0);
    EXPECT_THROW(transform.lonLatToMap({10.0, -90.0}), std::invalid_argument);
}

TEST(LunarGeoTiffTransformTest, SouthPolarReadsLegacyLatitudeOfTrueScale)
{
    auto tags = lunarTags(15);
    tags.doubleKey(3081, -71.0);
    tags.doubleKey(3095, -20.0);
    tags.doubleKey(3092, 1.0);
    tags.doubleKey(3082, -400.0);
    tags.doubleKey(3083, 800.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.lonLatToMap({10.0, -80.0});
    EXPECT_NEAR(map.x, 147462.13937226068, 1e-7);
    EXPECT_NEAR(map.y, 256904.73790858607, 1e-7);
    const auto restored = transform.mapToLonLat(map);
    EXPECT_NEAR(restored.longitudeDegrees, 10.0, 1e-12);
    EXPECT_NEAR(restored.latitudeDegrees, -80.0, 1e-12);
}

TEST(LunarGeoTiffTransformTest, UsesEastPositiveBodyAxesAndCanRecoverUnwrappedLongitude)
{
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(lunarTags(17));
    const auto xyz = transform.lonLatToBodyFixed({270.0, 0.0}, 100.0);
    EXPECT_NEAR(xyz.xMetres, 0.0, 1e-8);
    EXPECT_NEAR(xyz.yMetres, -1737500.0, 1e-8);
    EXPECT_DOUBLE_EQ(xyz.zMetres, 0.0);
    const auto restored = transform.bodyFixedToLonLat(xyz, 270.0);
    EXPECT_NEAR(restored.lonLat.longitudeDegrees, 270.0, 1e-12);
    EXPECT_NEAR(restored.heightMetres, 100.0, 1e-8);
    const auto map = transform.lonLatToMap(restored.lonLat);
    EXPECT_NEAR(transform.mapToLonLat(map).longitudeDegrees, 270.0, 1e-12);
    EXPECT_THROW(transform.bodyFixedToLonLat({0, 0, 0}), std::invalid_argument);
    EXPECT_THROW(transform.lonLatToBodyFixed({0, 91}, 0.0), std::invalid_argument);
}

TEST(LunarGeoTiffTransformTest, RejectsUnsupportedAndAmbiguousGeoreferencing)
{
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(lunarTags(7)), std::invalid_argument);

    auto tags = lunarTags(17);
    tags.modelPixelScale.clear();
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
    tags.modelTiepoints.clear();
    tags.modelTransformation = {3, 2, 0, 100, 6, 4, 0, 200, 0, 0, 0, 0, 0, 0, 0, 1};
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);

    tags = lunarTags(17);
    tags.modelTiepoints.insert(tags.modelTiepoints.end(), {100, 100, 0, 0, 0, 0});
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
    tags = lunarTags(17);
    tags.doubleParams[1] = 1737000.0;
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
    tags = lunarTags(17);
    tags.shortKey(1025, 2);
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
}

TEST(LunarGeoTiffTransformTest, ReadsAlternateOriginAndOffsetGeoKeys)
{
    auto tags = lunarTags(17);
    tags.doubleKey(3078, 30.0);
    tags.doubleKey(3084, 10.0);
    tags.doubleKey(3085, 5.0);
    tags.doubleKey(3086, 1000.0);
    tags.doubleKey(3091, -2000.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto point = transform.lonLatToMap({40, 15});
    EXPECT_NEAR(point.x, 788823.7538551325, 1e-7);
    EXPECT_NEAR(point.y, 301233.50424149475, 1e-7);
    tags.doubleKey(3082, 400.0);
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
}

TEST(LunarGeoTiffTransformTest, AllowsTheProjectionPoleAsTheStandardParallel)
{
    auto tags = lunarTags(15);
    tags.doubleKey(3078, 90.0);
    tags.doubleKey(3081, 90.0);
    tags.doubleKey(3095, 12.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.lonLatToMap({12, 90});
    EXPECT_DOUBLE_EQ(map.x, 0.0);
    EXPECT_DOUBLE_EQ(map.y, 0.0);
    EXPECT_DOUBLE_EQ(transform.mapToLonLat(map).latitudeDegrees, 90.0);
}

TEST(LunarGeoTiffTransformTest, RejectsOverflowingTiePointConsistencyCheck)
{
    auto tags = lunarTags(17);
    tags.modelTiepoints.insert(tags.modelTiepoints.end(), {std::numeric_limits<double>::max(), 0, 0, 0, 2729101.538304, 0});
    EXPECT_THROW(LunarGeoTiffTransform::fromGeoTiff(tags), std::invalid_argument);
}

TEST(LunarGeoTiffTransformTest, KeepsNativeMapUnitsAndReturnsBodyFixedMetres)
{
    auto tags = lunarTags(17);
    // Replace the metre code with a user-defined linear unit of 1000 metres.
    tags.keyDirectory.back() = 32767;
    tags.doubleKey(3077, 1000.0);
    const auto transform = LunarGeoTiffTransform::fromGeoTiff(tags);
    const auto map = transform.lonLatToMap({1.0, 0.0});
    EXPECT_NEAR(map.x, 30.32335042414948, 1e-10);
    EXPECT_NEAR(transform.mapToLonLat(map).longitudeDegrees, 1.0, 1e-12);
    EXPECT_DOUBLE_EQ(transform.lonLatToBodyFixed({0.0, 0.0}, 0.0).xMetres, 1737400.0);
}
