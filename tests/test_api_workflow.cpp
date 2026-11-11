#include <algorithm>
#include <type_traits>
#include <utility>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T>
        concept CanBorrowRow = requires(T&& image) { std::forward<T>(image).template row<float>(0); };
        template <typename T>
        concept CanBorrowRegion = requires(T&& image) { std::forward<T>(image).view(ImageRegion{0, 0, 1, 1}); };
        static_assert(CanBorrowRow<Image&> && CanBorrowRow<const Image&>);
        static_assert(!CanBorrowRow<Image> && !CanBorrowRow<const Image>);
        static_assert(CanBorrowRegion<Image&> && CanBorrowRegion<const Image&>);
        static_assert(!CanBorrowRegion<Image> && !CanBorrowRegion<const Image>);

        template <typename T> void accessTests()
        {
            Image image(5, 4, pixelTypeOf<T>(), 3);
            require(image.info() == ImageInfo{5, 4, 3, pixelTypeOf<T>()},
                    "Simple constructor changed dimensions/type/color semantics");
            require(
                std::all_of(image.samples<T>().begin(), image.samples<T>().end(), [](T value) { return value == T{}; }),
                "Simple constructor must zero-initialize pixels");
            auto row = image.row<T>(2);
            require(row.size() == 15 && row.data() == image.samples<T>().data() + 30,
                    "Direct row access must borrow the correct pixel row");
            row[7] = T{42};
            require(image.at<T>(2, 2, 1) == T{42}, "Row access lost interleaved band order");

            auto roi = image.view({1, 1, 3, 2});
            require(roi.width() == 3 && roi.height() == 2 && roi.bands() == 3 && roi.pixelType() == pixelTypeOf<T>() &&
                        roi.rowStrideBytes() == image.rowStrideBytes() && !roi.isContinuous(),
                    "Direct region view lost dimensions/type/stride");
            require(roi.row<T>(0).data() == image.row<T>(1).data() + 3 && roi.row<T>(0).size() == 9,
                    "Region view copied pixels or included row padding");
            roi.at<T>(0, 0, 2) = T{9};
            require(image.at<T>(1, 1, 2) == T{9}, "Region edits must affect the owner");
            const Image& input = image;
            const auto readonly = input.view({1, 1, 3, 2});
            static_assert(std::is_same_v<decltype(input.row<T>(0)), std::span<const T>>);
            static_assert(std::is_same_v<decltype(readonly), const ConstImageView>);
            require(readonly.row<T>(0).data() == roi.row<T>(0).data(), "Const region view copied pixels");
            require(readonly.subview({1, 1, 1, 1}).at<T>(0, 0, 1) == T{42}, "Nested region offset is incorrect");
            auto bands = split(image);
            auto joined = merge(bands);
            require(joined.info() == image.info() &&
                        std::equal(joined.bytes().begin(), joined.bytes().end(), image.bytes().begin()),
                    "Split/merge should round-trip directly through a vector of images");
            auto temporary_bands = merge(split(image));
            require(std::equal(temporary_bands.bytes().begin(), temporary_bands.bytes().end(), image.bytes().begin()),
                    "Merge failed to borrow a temporary band collection during the call");
            auto selected = merge({bands[2], bands[0]});
            require(selected.bands() == 2 && selected.at<T>(1, 1, 0) == image.at<T>(1, 1, 2) &&
                        selected.at<T>(1, 1, 1) == image.at<T>(1, 1, 0),
                    "Merge initializer list changed band order or copied an incorrect region");
            const std::array<ConstImageView, 2> regions{roi, readonly};
            throws<placv::ArgumentError>([&] { static_cast<void>(merge(regions)); });
            throws<placv::RangeError>([&] { static_cast<void>(image.row<T>(4)); });
            throws<placv::RangeError>([&] { static_cast<void>(image.view({4, 3, 2, 2})); });
        }

        void readingWorkflow(const std::filesystem::path& root)
        {
            std::vector<std::uint8_t> bytes;
            text(bytes, "P5\n6 4\n65535\n");
            std::vector<std::uint8_t> raw;
            for (std::size_t y = 0; y < 4; ++y)
            {
                for (std::size_t x = 0; x < 6; ++x)
                {
                    const auto value = 1000 + 100 * y + 10 * x;
                    append(bytes, value, 2, false);
                    append(raw, value, 2, false);
                }
            }
            const auto path = save(root, "terrain16.pgm", bytes);
            const auto info = readImageInfo(path);
            require(info.width == 6 && info.height == 4 && info.pixelType == PixelType::UInt16,
                    "One-call metadata reading lost original precision");
            auto image = readImage(path);
            require(image.row<std::uint16_t>(1)[2] == 1120 && image.metadata().sourcePath == path,
                    "One-call image reading changed raw samples or source path");
            const auto region = ImageRegion{1, 1, 3, 2};
            auto tile = readImageWindow(path, region);
            const auto view = image.view(region);
            require(tile.width() == view.width() && tile.height() == view.height(),
                    "Disk window and memory view use different region conventions");
            for (std::size_t y = 0; y < tile.height(); ++y)
            {
                require(std::equal(tile.row<std::uint16_t>(y).begin(),
                                   tile.row<std::uint16_t>(y).end(),
                                   view.row<std::uint16_t>(y).begin()),
                        "Disk window and memory view disagree on pixels");
            }
            tile.at<std::uint16_t>(0, 0) = 7;
            require(image.at<std::uint16_t>(1, 1) == 1110, "Disk window should own independent pixels");
            ImageReader reader(path);
            require(reader.readWindow(region).at<std::uint16_t>(0, 0) == 1110 &&
                        reader.read().at<std::uint16_t>(5, 3) == 1350,
                    "Repeated reader calls changed coordinate or ownership behavior");
            ImageReadOptions options;
            options.maxDecodedBytes = 2;
            require(readImageInfo(path, options) == info, "Header-only reading unexpectedly requires pixel budget");
            readError(path, IoErrorCode::ResourceLimit, options);
            readError(root / "missing-image.tif", IoErrorCode::OpenFailed);

            RawImageOptions raw_options;
            raw_options.info = info;
            raw_options.byteOrder = ByteOrder::BigEndian;
            options = {};
            options.raw = raw_options;
            const auto raw_image = readImage(save(root, "terrain.raw", raw), options);
            require(std::equal(raw_image.bytes().begin(), raw_image.bytes().end(), image.bytes().begin()),
                    "Explicit RAW options changed the shared reading contract");

            const auto range = minMax(image).front();
            require(range.count == 24 && range.minimum == 1000 && range.maximum == 1350 &&
                        statistics(image).front().mean == 1175,
                    "Direct statistics calls disagree with known fixture values");
            Image pixels;
            convertTo(image, pixels, PixelType::Float32);
            auto smooth = gaussianBlur(pixels, 3, .8);
            Image reusable;
            gaussianBlur(pixels, reusable, 3, .8);
            const auto* address = reusable.bytes().data();
            gaussianBlur(pixels, reusable, 3, .8);
            require(address == reusable.bytes().data() &&
                        std::equal(smooth.bytes().begin(), smooth.bytes().end(), reusable.bytes().begin()),
                    "Simple end-to-end processing did not reuse the same output pixels");
            auto gx = sobel(smooth, 1, 0);
            auto gy = sobel(smooth, 0, 1);
            auto strength = magnitude(gx, gy);
            auto display = normalizeMinMax(strength, 0, 255, PixelType::UInt8);
            auto mask = threshold(display, 64);
            require(display.pixelType() == PixelType::UInt8 && countNonZero(mask) > 0,
                    "Read/convert/filter/gradient/statistics workflow failed");
        }
    } // namespace

    void apiWorkflowTests(const std::filesystem::path& root)
    {
        accessTests<std::uint8_t>();
        accessTests<std::int8_t>();
        accessTests<std::uint16_t>();
        accessTests<std::int16_t>();
        accessTests<std::uint32_t>();
        accessTests<std::int32_t>();
        accessTests<float>();
        accessTests<double>();
        Image default_type(2, 3);
        require(default_type.pixelType() == PixelType::UInt8 && default_type.bands() == 1,
                "Basic image creation defaults are inconsistent");
        throws<placv::ArgumentError>([] { Image invalid(0, 1); });
        throws<placv::ArgumentError>([] { Image invalid(1, 1, PixelType::UInt16, 0); });
        throws<placv::ResourceError>([] { Image invalid(SIZE_MAX, 2, PixelType::UInt16); });
        throws<placv::ArgumentError>([&] { static_cast<void>(default_type.row<float>(0)); });
        readingWorkflow(root);
    }
} // namespace test
