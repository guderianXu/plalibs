#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <placv/placv.h>
#include "platest_support.h"

PT_TEST(Image, zero_initialized)
{
    const placv::Image image(4, 3, placv::PixelType::UInt16, 2);
    PT_EXPECT_EQ(std::size_t{48}, image.byteCount());
    const std::span<const std::uint16_t> samples = image.samples<std::uint16_t>();
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        PT_SCOPED_TRACE("sample index=" << i << "; layout=" << image.info());
        PT_EXPECT_EQ(0, samples[i]);
    }
}

PT_TEST(Image, clone_independent)
{
    placv::Image source(2, 2, placv::PixelType::UInt16);
    source.at<std::uint16_t>(1, 1) = 60000;
    placv::Image copy = source.clone();
    PT_ASSERT_EQ(60000, copy.at<std::uint16_t>(1, 1));
    copy.at<std::uint16_t>(1, 1) = 7;
    PT_EXPECT_EQ(60000, source.at<std::uint16_t>(1, 1));
    PT_EXPECT_NE(source.bytes().data(), copy.bytes().data());
}

PT_TEST(Image, move_preserves_storage)
{
    placv::Image source(2, 2, placv::PixelType::Float64);
    source.at<double>(1, 1) = 42;
    const std::byte* storage = source.bytes().data();
    placv::Image destination(std::move(source));
    PT_EXPECT_TRUE(source.empty());
    PT_EXPECT_EQ(std::size_t{0}, source.byteCount());
    PT_EXPECT_TRUE(source.samples<double>().empty());
    PT_EXPECT_EQ(storage, destination.bytes().data());
    PT_EXPECT_EQ(42.0, destination.at<double>(1, 1));
}

PT_TEST(Image, roi_preserves_stride)
{
    placv::Image source(5, 4, placv::PixelType::UInt16, 2);
    const placv::ImageView roi = source.view({1, 1, 2, 2});
    PT_EXPECT_FALSE(roi.isContinuous());
    roi.at<std::uint16_t>(1, 0, 1) = 60000;
    PT_EXPECT_EQ(60000, source.at<std::uint16_t>(2, 1, 1));
    const placv::ConstImageView nested = roi.subview({1, 0, 1, 1}).asConst();
    PT_EXPECT_EQ(60000, nested.at<std::uint16_t>(0, 0, 1));
    PT_EXPECT_EQ(0, source.at<std::uint16_t>(0, 1, 1));
}

PT_TEST(Image, invalid_dimensions)
{
    PT_ASSERT_THROW_CHECK(placv::Image(0, 1), placv::ArgumentError,
        [](const placv::ArgumentError& error)
        {
            PT_EXPECT_EQ(placv::ErrorCategory::Argument, error.category());
        });
}

PT_TEST(Image, invalid_roi)
{
    placv::Image image(2, 2, placv::PixelType::UInt16);
    PT_ASSERT_THROW_CHECK(static_cast<void>(image.view({1, 0, 2, 1})), placv::RangeError,
        [](const placv::RangeError& error)
        {
            PT_EXPECT_EQ(placv::ErrorCategory::Range, error.category());
        });
}

class StatisticsFixture : public platest::Test
{
protected:
    placv::Image _parent{5, 4, placv::PixelType::Float64};
    placv::Image _maskParent{6, 5, placv::PixelType::UInt8};
    placv::ImageView _roi = _parent.view({1, 1, 3, 2});
    placv::ImageView _mask = _maskParent.view({2, 2, 3, 2});
    placv::StatisticsOptions _options;

    void SetUp() override
    {
        const double row0[] = {10, std::numeric_limits<double>::quiet_NaN(), -999};
        const double row1[] = {20, std::numeric_limits<double>::infinity(), 10};
        std::copy(row0, row0 + 3, _roi.row<double>(0).begin());
        std::copy(row1, row1 + 3, _roi.row<double>(1).begin());
        for (std::size_t y = 0; y < 2; ++y)
        {
            std::fill(_mask.row<std::uint8_t>(y).begin(), _mask.row<std::uint8_t>(y).end(),
                      y == 0 ? std::uint8_t{255} : std::uint8_t{1});
        }
        _options.mask = _mask;
        _options.noData = -999;
    }
};

PT_TEST_F(StatisticsFixture, selected_population)
{
    const std::vector<placv::BandStatistics> result = placv::statistics(_roi, _options);
    PT_ASSERT_EQ(std::size_t{1}, result.size());
    PT_EXPECT_EQ(std::size_t{3}, result[0].count);
    PT_EXPECT_EQ(10.0, result[0].minimum);
    PT_EXPECT_EQ(20.0, result[0].maximum);
    PT_EXPECT_NEAR(40.0 / 3.0, result[0].mean, 1e-12);
    PT_EXPECT_NEAR(std::sqrt(200.0 / 9.0), result[0].standardDeviation, 1e-12);
    PT_EXPECT_EQ(std::size_t{0}, result[0].minimumPosition.x);
    PT_EXPECT_EQ(std::size_t{0}, result[0].minimumPosition.y);
    PT_EXPECT_EQ(std::size_t{1}, result[0].maximumPosition.y);
}

PT_TEST_F(StatisticsFixture, rejects_selected_nonfinite)
{
    _options.ignoreNonFinite = false;
    PT_ASSERT_THROW_CHECK(static_cast<void>(placv::statistics(_roi, _options)), placv::ComputationError,
        [](const placv::ComputationError& error)
        {
            PT_EXPECT_EQ(placv::ErrorCategory::Computation, error.category());
        });
    _mask.at<std::uint8_t>(1, 0) = 0;
    _mask.at<std::uint8_t>(1, 1) = 0;
    PT_EXPECT_EQ(std::size_t{3}, placv::statistics(_roi, _options)[0].count);
}

PT_TEST_F(StatisticsFixture, normalize_invalid_samples)
{
    const placv::Image result = placv::normalizeMinMax(_roi, 0, 65535, placv::PixelType::UInt16, _options);
    PT_EXPECT_EQ(0, result.at<std::uint16_t>(0, 0));
    PT_EXPECT_EQ(65535, result.at<std::uint16_t>(0, 1));
    PT_EXPECT_EQ(0, result.at<std::uint16_t>(1, 0));
    PT_EXPECT_EQ(0, result.at<std::uint16_t>(2, 0));
    PT_EXPECT_EQ(0, result.at<std::uint16_t>(1, 1));
}

PT_TEST(Processing, reuses_destination)
{
    placv::Image source(3, 2, placv::PixelType::Float64);
    std::fill(source.samples<double>().begin(), source.samples<double>().end(), 1000.0);
    placv::Image destination(3, 2, placv::PixelType::UInt16);
    const std::byte* storage = destination.bytes().data();
    PT_SCOPED_TRACE("source layout=" << source.info() << "; destination layout=" << destination.info());
    PT_ASSERT_NO_THROW(placv::convertTo(source, destination, placv::PixelType::UInt16, 2, 3));
    PT_EXPECT_EQ(storage, destination.bytes().data());
    PT_EXPECT_EQ(2003, destination.at<std::uint16_t>(1, 1));
}

PT_TEST(Processing, saturates_conversion)
{
    placv::Image source(3, 1, placv::PixelType::Float64);
    source.at<double>(0, 0) = -10;
    source.at<double>(1, 0) = 42;
    source.at<double>(2, 0) = 1000;
    const placv::Image destination = placv::convertTo(source, placv::PixelType::UInt8);
    PT_EXPECT_EQ(0, destination.at<std::uint8_t>(0, 0));
    PT_EXPECT_EQ(42, destination.at<std::uint8_t>(1, 0));
    PT_EXPECT_EQ(255, destination.at<std::uint8_t>(2, 0));
}

class PnmFixture : public platest::Test
{
protected:
    placv::Image _source;
    std::filesystem::path _path;

    void SetUp() override
    {
        const std::filesystem::path directory = test::platestData("native_pnm");
        _path = directory / "fixture.pgm";
        _source = placv::Image(3, 2, placv::PixelType::UInt16);
        for (std::size_t y = 0; y < 2; ++y)
        {
            for (std::size_t x = 0; x < 3; ++x)
            {
                _source.at<std::uint16_t>(x, y) = static_cast<std::uint16_t>(1000 + y * 300 + x);
            }
        }
        placv::writeImage(_path, _source);
    }

    void TearDown() override
    {
        if (!_path.empty())
        {
            std::filesystem::remove(_path);
        }
    }
};

PT_TEST_F(PnmFixture, round_trip_uint16)
{
    const placv::Image restored = placv::readImage(_path);
    PT_ASSERT_EQ(_source.info().pixelType, restored.pixelType());
    PT_ASSERT_EQ(_source.width(), restored.width());
    PT_ASSERT_EQ(_source.height(), restored.height());
    for (std::size_t y = 0; y < 2; ++y)
    {
        for (std::size_t x = 0; x < 3; ++x)
        {
            PT_SCOPED_TRACE("file=" << _path << "; pixel x=" << x << ", y=" << y
                            << "; expected layout=" << _source.info() << "; actual layout=" << restored.info());
            PT_EXPECT_EQ(_source.at<std::uint16_t>(x, y), restored.at<std::uint16_t>(x, y));
        }
    }
}

PT_TEST_F(PnmFixture, window_coordinates)
{
    const placv::Image window = placv::readImageWindow(_path, {1, 1, 2, 1});
    PT_ASSERT_EQ(std::size_t{2}, window.width());
    PT_ASSERT_EQ(std::size_t{1}, window.height());
    PT_EXPECT_EQ(1301, window.at<std::uint16_t>(0, 0));
    PT_EXPECT_EQ(1302, window.at<std::uint16_t>(1, 0));
    PT_EXPECT_EQ(std::string("1"), window.metadata().attributes.at("placv.window.x"));
    PT_EXPECT_EQ(std::string("1"), window.metadata().attributes.at("placv.window.y"));
}

PT_TEST_F(PnmFixture, read_reuses_storage)
{
    const placv::ImageInfo decoded_info = placv::readImageInfo(_path);
    PT_ASSERT_EQ(placv::ColorModel::Gray, decoded_info.colorModel);
    placv::Image destination(decoded_info);
    const std::byte* storage = destination.bytes().data();
    PT_SCOPED_TRACE("decoded layout=" << decoded_info << "; prepared layout=" << destination.info());
    PT_ASSERT_NO_THROW(placv::readImage(_path, destination));
    PT_SCOPED_TRACE("actual output layout=" << destination.info());
    PT_EXPECT_EQ(storage, destination.bytes().data());
    PT_EXPECT_EQ(1302, destination.at<std::uint16_t>(2, 1));
}

PT_TEST_F(PnmFixture, missing_file_error)
{
    const std::filesystem::path missing = _path.parent_path() / "missing.pgm";
    PT_ASSERT_THROW_CHECK(static_cast<void>(placv::readImage(missing)), placv::ImageReadError,
        [&missing](const placv::ImageReadError& error)
        {
            PT_EXPECT_EQ(placv::IoErrorCode::OpenFailed, error.code());
            PT_EXPECT_EQ(placv::ErrorCategory::Io, error.category());
            PT_EXPECT_EQ(missing, error.path());
        });
}
