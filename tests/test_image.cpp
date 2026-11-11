#include <limits>
#include <type_traits>
#include <utility>

#include "test_support.h"

namespace test
{
    static_assert(!std::is_copy_constructible_v<placv::Image> && !std::is_copy_assignable_v<placv::Image>);
    static_assert(std::is_nothrow_move_constructible_v<placv::Image> &&
                  std::is_nothrow_move_assignable_v<placv::Image>);
    template <typename T> void scalarTest()
    {
        placv::Image image({4, 3, 2, placv::pixelTypeOf<T>()});
        require(image.byteCount() == 24 * sizeof(T), "Incorrect storage size");
        for (const auto value : image.samples<T>())
        {
            require(value == T{}, "Image was not zero-initialized");
        }
        image.at<T>(2, 1, 1) = T{42};
        placv::Image copy = image.clone();
        copy.at<T>(2, 1, 1) = T{7};
        require(image.at<T>(2, 1, 1) == T{42}, "Image copy aliases pixels");
        auto roi = image.view().subview({1, 1, 2, 2});
        require(!roi.isContinuous(), "ROI lost parent stride");
        roi.template at<T>(1, 0, 1) = T{9};
        require(image.at<T>(2, 1, 1) == T{9}, "ROI does not alias its owner");
        const auto nested = roi.subview({1, 0, 1, 1}).asConst();
        static_assert(std::is_same_v<decltype(nested.template at<T>(0, 0)), const T&>);
        require(nested.template at<T>(0, 0, 1) == T{9}, "Nested ROI offset is wrong");
        auto moved = std::move(image);
        require(image.empty() && image.byteCount() == 0 && image.samples<T>().empty(),
                "Moved-from image is inconsistent");
        require(moved.at<T>(2, 1, 1) == T{9}, "Move lost pixels");
        placv::Image assigned;
        assigned = moved.clone();
        assigned = std::move(moved);
        require(moved.empty() && assigned.width() == 4, "Assignment broke invariants");
    }

    void imageTests()
    {
        scalarTest<std::uint8_t>();
        scalarTest<std::int8_t>();
        scalarTest<std::uint16_t>();
        scalarTest<std::int16_t>();
        scalarTest<std::uint32_t>();
        scalarTest<std::int32_t>();
        scalarTest<float>();
        scalarTest<double>();
        placv::Image empty;
        require(empty.empty() && empty.view().empty(), "Default image should be empty");
        throws<placv::ArgumentError>([] { placv::Image image({0, 1, 1}); });
        throws<placv::ArgumentError>(
            [] { placv::Image image({1, 1, 2, placv::PixelType::UInt8, placv::ColorModel::RGB}); });
        throws<placv::ResourceError>([] { placv::Image image({std::numeric_limits<std::size_t>::max(), 2, 1}); });
        placv::Image image({2, 2, 1, placv::PixelType::UInt16});
        throws<placv::ArgumentError>([&] { static_cast<void>(image.samples<float>()); });
        throws<placv::RangeError>([&] { static_cast<void>(image.at<std::uint16_t>(2, 0)); });
        throws<placv::RangeError>([&] { static_cast<void>(image.view().subview({1, 0, 2, 1})); });
        throws<placv::RangeError>([&] { static_cast<void>(image.view().subview({0, 0, 0, 1})); });
        auto metadata = image.metadata();
        metadata.bands.resize(2);
        throws<placv::ArgumentError>([&] { image.setMetadata(metadata); });
        require(image.metadata().bands.empty(), "Invalid metadata changed the image");
    }
} // namespace test
