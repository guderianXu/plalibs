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
        for (const T value : image.samples<T>())
        {
            require(value == T{}, "Image was not zero-initialized");
        }
        image.at<T>(2, 1, 1) = T{42};
        placv::Image copy = image.clone();
        copy.at<T>(2, 1, 1) = T{7};
        require(image.at<T>(2, 1, 1) == T{42}, "Image copy aliases pixels");
        placv::ImageView roi = image.view().subview({1, 1, 2, 2});
        require(!roi.isContinuous(), "ROI lost parent stride");
        roi.template at<T>(1, 0, 1) = T{9};
        require(image.at<T>(2, 1, 1) == T{9}, "ROI does not alias its owner");
        const placv::ConstImageView nested = roi.subview({1, 0, 1, 1}).asConst();
        static_assert(std::is_same_v<decltype(nested.template at<T>(0, 0)), const T&>);
        require(nested.template at<T>(0, 0, 1) == T{9}, "Nested ROI offset is wrong");
        placv::Image moved = std::move(image);
        require(image.empty() && image.byteCount() == 0 && image.samples<T>().empty(),
                "Moved-from image is inconsistent");
        require(moved.at<T>(2, 1, 1) == T{9}, "Move lost pixels");
        placv::Image assigned;
        assigned = moved.clone();
        assigned = std::move(moved);
        require(moved.empty() && assigned.width() == 4, "Assignment broke invariants");
    }

    void imageScalarTests(placv::PixelType type)
    {
        switch (type)
        {
        case placv::PixelType::UInt8: scalarTest<std::uint8_t>(); break;
        case placv::PixelType::Int8: scalarTest<std::int8_t>(); break;
        case placv::PixelType::UInt16: scalarTest<std::uint16_t>(); break;
        case placv::PixelType::Int16: scalarTest<std::int16_t>(); break;
        case placv::PixelType::UInt32: scalarTest<std::uint32_t>(); break;
        case placv::PixelType::Int32: scalarTest<std::int32_t>(); break;
        case placv::PixelType::Float32: scalarTest<float>(); break;
        case placv::PixelType::Float64: scalarTest<double>(); break;
        default: require(false, "Unsupported test pixel type");
        }
    }

    void imageTests()
    {
        for (const placv::PixelType type : {placv::PixelType::UInt8, placv::PixelType::Int8,
                                          placv::PixelType::UInt16, placv::PixelType::Int16,
                                          placv::PixelType::UInt32, placv::PixelType::Int32,
                                          placv::PixelType::Float32, placv::PixelType::Float64})
        {
            imageScalarTests(type);
        }
        imageValidationTests();
    }

    void imageValidationTests()
    {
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
        placv::ImageMetadata metadata = image.metadata();
        metadata.bands.resize(2);
        throws<placv::ArgumentError>([&] { image.setMetadata(metadata); });
        require(image.metadata().bands.empty(), "Invalid metadata changed the image");
    }
} // namespace test
