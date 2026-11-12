#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <utility>

#include "platest_support.h"

namespace
{
    void allSelected(const placv::Image& mask)
    {
        for (const std::uint8_t value : mask.samples<std::uint8_t>())
        {
            PT_ASSERT_EQ(255, value);
        }
    }

    template <typename T>
    void integerMaskCase()
    {
        PT_SCOPED_TRACE("pixel type=" << placv::pixelTypeName(placv::pixelTypeOf<T>()));
        placv::Image source(9, 6, placv::pixelTypeOf<T>(), 3);
        const placv::ImageView roi = source.view({1, 1, 5, 3});
        for (std::size_t y = 0; y < roi.height(); ++y)
        {
            const std::span<T> row = roi.row<T>(y);
            for (std::size_t i = 0; i < row.size(); ++i)
            {
                row[i] = i % 4 == 0 ? T{} : i % 4 == 1 ? T{5}
                    : i % 4 == 2 ? std::numeric_limits<T>::max() : std::numeric_limits<T>::lowest();
            }
        }
        placv::Image destination({5, 3, 1, placv::PixelType::UInt8, placv::ColorModel::Gray});
        const std::uint8_t* storage = destination.samples<std::uint8_t>().data();
        placv::ImageMetadata stale;
        stale.attributes["marker"] = "stale";
        destination.setMetadata(stale);
        placv::validMask(roi, destination);
        PT_EXPECT_EQ(storage, destination.samples<std::uint8_t>().data());
        PT_EXPECT_TRUE(destination.metadata().attributes.empty());
        allSelected(destination);

        placv::ImageMetadata metadata;
        metadata.bands.resize(3);
        metadata.bands[0].name = "first";
        source.setMetadata(metadata);
        allSelected(placv::validMask(source));
        metadata.bands[1].noData = 0;
        source.setMetadata(metadata);
        placv::validMask(source, destination);
        for (std::size_t y = 0; y < source.height(); ++y)
        {
            for (std::size_t x = 0; x < source.width(); ++x)
            {
                PT_ASSERT_EQ(source.at<T>(x, y, 1) == T{} ? 0 : 255, destination.at<std::uint8_t>(x, y));
            }
        }
        placv::validMask(source, destination, 5.0);
        for (std::size_t y = 0; y < source.height(); ++y)
        {
            for (std::size_t x = 0; x < source.width(); ++x)
            {
                bool selected = true;
                for (std::size_t c = 0; c < source.bands(); ++c)
                {
                    selected = selected && source.at<T>(x, y, c) != T{5};
                }
                PT_ASSERT_EQ(selected ? 255 : 0, destination.at<std::uint8_t>(x, y));
            }
        }
        allSelected(placv::validMask(source.view()));
        allSelected(placv::validMask(source, std::numeric_limits<double>::quiet_NaN()));

        placv::Image target({7, 5, 1, placv::PixelType::UInt8, placv::ColorModel::Gray});
        std::fill(target.samples<std::uint8_t>().begin(), target.samples<std::uint8_t>().end(), std::uint8_t{7});
        target.setMetadata(stale);
        placv::validMask(roi, target.view({1, 1, 5, 3}));
        PT_EXPECT_EQ(std::string("stale"), target.metadata().attributes.at("marker"));
        for (std::size_t y = 0; y < target.height(); ++y)
        {
            for (std::size_t x = 0; x < target.width(); ++x)
            {
                PT_ASSERT_EQ(x >= 1 && x < 6 && y >= 1 && y < 4 ? 255 : 7, target.at<std::uint8_t>(x, y));
            }
        }
    }
}

PT_TEST(MaskFast, integer_metadata_and_roi)
{
    integerMaskCase<std::uint8_t>();
    integerMaskCase<std::int8_t>();
    integerMaskCase<std::uint16_t>();
    integerMaskCase<std::int16_t>();
    integerMaskCase<std::uint32_t>();
    integerMaskCase<std::int32_t>();
}

PT_TEST(MaskFast, floating_and_alias_rules)
{
    placv::Image floating(3, 1, placv::PixelType::Float32);
    floating.at<float>(0, 0) = 1.0F;
    floating.at<float>(1, 0) = std::numeric_limits<float>::infinity();
    floating.at<float>(2, 0) = std::numeric_limits<float>::quiet_NaN();
    const placv::Image mask = placv::validMask(floating);
    PT_EXPECT_EQ(255, mask.at<std::uint8_t>(0, 0));
    PT_EXPECT_EQ(0, mask.at<std::uint8_t>(1, 0));
    PT_EXPECT_EQ(0, mask.at<std::uint8_t>(2, 0));

    placv::Image shared(12, 3, placv::PixelType::UInt8);
    std::fill(shared.samples<std::uint8_t>().begin(), shared.samples<std::uint8_t>().end(), std::uint8_t{7});
    const placv::ImageView source = shared.view({0, 0, 5, 3});
    const placv::ImageView overlap = shared.view({4, 0, 5, 3});
    PT_ASSERT_THROW(placv::validMask(source, overlap), placv::ArgumentError);
    PT_EXPECT_EQ(7, shared.at<std::uint8_t>(4, 0));
    PT_ASSERT_THROW(placv::validMask(shared, shared), placv::ArgumentError);
    const placv::ImageView disjoint = shared.view({7, 0, 5, 3});
    placv::validMask(source, disjoint);
    PT_EXPECT_EQ(255, shared.at<std::uint8_t>(7, 0));
    PT_EXPECT_EQ(7, shared.at<std::uint8_t>(0, 0));

    placv::Image wrong(1, 1, placv::PixelType::UInt8);
    wrong.at<std::uint8_t>(0, 0) = 3;
    PT_ASSERT_THROW(placv::validMask(source, wrong.view()), placv::ArgumentError);
    PT_EXPECT_EQ(3, wrong.at<std::uint8_t>(0, 0));
}
