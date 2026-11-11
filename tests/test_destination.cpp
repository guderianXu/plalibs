#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename T> bool sameValue(T left, T right)
        {
            if constexpr (std::is_floating_point_v<T>)
            {
                return (std::isnan(left) && std::isnan(right)) ||
                       (left == right && std::signbit(left) == std::signbit(right));
            }
            else
            {
                return left == right;
            }
        }

        template <typename T, typename Function> void checkDestination(const Image& expected, Function operation)
        {
            auto info = expected.info();
            info.width += 4;
            info.height += 3;
            Image parent(info);
            std::fill(parent.samples<T>().begin(), parent.samples<T>().end(), T{77});
            const auto roi = parent.view().subview({2, 1, expected.width(), expected.height()});
            operation(roi);
            for (std::size_t y = 0; y < info.height; ++y)
            {
                for (std::size_t x = 0; x < info.width; ++x)
                {
                    for (std::size_t c = 0; c < info.bands; ++c)
                    {
                        const bool inside = x >= 2 && x < expected.width() + 2 && y >= 1 && y <= expected.height();
                        const T value = inside ? expected.at<T>(x - 2, y - 1, c) : T{77};
                        require(sameValue(parent.at<T>(x, y, c), value),
                                "Destination operation changed ROI result or wrote outside ROI");
                    }
                }
            }
        }

        template <typename T> void createTests()
        {
            ImageMetadata metadata;
            metadata.sourcePath = "source.raw";
            metadata.format = "RAW";
            metadata.bands.resize(3);
            metadata.attributes["key"] = "value";
            Image image({4, 3, 3, pixelTypeOf<T>(), ColorModel::RGB}, metadata);
            std::fill(image.samples<T>().begin(), image.samples<T>().end(), T{17});
            auto old_view = image.view();
            auto* pointer = image.samples<T>().data();
            image.create(image.info());
            require(image.samples<T>().data() == pointer && old_view.template at<T>(0, 0) == T{17},
                    "Image::create must retain pixels and views when layout matches");
            require(image.metadata().sourcePath.empty() && image.metadata().format.empty() &&
                        image.metadata().bands.empty() && image.metadata().attributes.empty(),
                    "Image::create retained stale metadata");
            image.setMetadata(metadata);
            auto invalid = image.info();
            invalid.width = 0;
            throws<placv::ArgumentError>([&] { image.create(invalid); });
            invalid = image.info();
            invalid.width = SIZE_MAX;
            throws<placv::ResourceError>([&] { image.create(invalid); });
            require(image.samples<T>().data() == pointer && image.info() == old_view.info() &&
                        image.at<T>(0, 0) == T{17} && image.metadata().format == "RAW" &&
                        image.metadata().attributes.at("key") == "value",
                    "Image::create validation failure changed pixels/layout/metadata");
            auto changed = image.info();
            changed.width = 2;
            changed.height = 6;
            image.create(changed);
            require(image.info() == changed && image.metadata().format.empty() &&
                        std::all_of(image.samples<T>().begin(), image.samples<T>().end(), [](T v) { return v == T{}; }),
                    "Image::create must zero new layout even when element count matches");
            image.at<T>(0, 0) = T{9};
            changed.colorModel = ColorModel::Unspecified;
            image.create(changed);
            require(image.at<T>(0, 0) == T{}, "Image::create must consider color model part of exact layout");
            changed.pixelType = pixelTypeOf<T>() == PixelType::UInt8 ? PixelType::Float64 : PixelType::UInt8;
            image.create(changed);
            require(image.info() == changed && std::all_of(image.bytes().begin(),
                                                           image.bytes().end(),
                                                           [](std::byte v) { return v == std::byte{}; }),
                    "Image::create must support replacing the scalar type with zeroed storage");
            Image empty;
            empty.create(changed);
            require(!empty.empty() && empty.info() == changed, "Image::create failed for default-constructed owner");
        }

        void overlapTests()
        {
            Image parent({6, 5, 2, PixelType::UInt16});
            Image other(parent.info());
            Image empty;
            auto full = parent.view();
            const auto left = full.subview({0, 0, 2, 5});
            const auto right = full.subview({2, 0, 2, 5});
            require(full.overlaps(full) && full.asConst().overlaps(left), "Full/const view overlap failed");
            require(!left.overlaps(right) && !right.overlaps(left), "Row padding must not count as overlap");
            require(!full.overlaps(other.view()) && !full.overlaps(empty.view()) && !empty.view().overlaps(full),
                    "Unrelated/empty views overlap");
            const auto nested = full.subview({1, 1, 4, 3}).subview({1, 0, 2, 2});
            require(nested.overlaps(full.subview({2, 1, 2, 2})) && !nested.overlaps(left), "Nested ROI overlap failed");
            // Independent rectangle intersection oracle exercises row-gap advancement.
            for (std::size_t y = 0; y < 5; ++y)
            {
                for (std::size_t x = 0; x < 6; ++x)
                {
                    const auto a = full.subview({x, y, 6 - x, 5 - y});
                    for (std::size_t sy = 0; sy < 5; ++sy)
                    {
                        for (std::size_t sx = 0; sx < 6; ++sx)
                        {
                            const auto b = full.subview({0, 0, sx + 1, sy + 1});
                            const bool expected = sx >= x && sy >= y;
                            require(a.overlaps(b) == expected && b.overlaps(a) == expected,
                                    "ROI overlap differs from rectangle intersection");
                        }
                    }
                }
            }
            std::fill(
                parent.samples<std::uint16_t>().begin(), parent.samples<std::uint16_t>().end(), std::uint16_t{11});
            convertTo(left, right, 2, 3);
            require(right.at<std::uint16_t>(0, 4) == 25 && left.at<std::uint16_t>(0, 4) == 11,
                    "Disjoint source/destination within one owner must be supported");
        }

        template <typename D> void convertDestination(ConstImageView source)
        {
            for (const double scale : {1.0, -2.5})
            {
                const auto expected = convertTo(source, pixelTypeOf<D>(), scale, scale == 1 ? 0 : 13.5);
                checkDestination<D>(expected,
                                    [&](ImageView output) { convertTo(source, output, scale, scale == 1 ? 0 : 13.5); });
            }
        }

        template <typename T> void pointDestinations()
        {
            Image parent({7, 5, 3, pixelTypeOf<T>(), ColorModel::RGB});
            auto source = parent.view().subview({1, 1, 4, 3});
            for (std::size_t y = 0; y < 3; ++y)
            {
                auto row = source.template row<T>(y);
                for (std::size_t i = 0; i < row.size(); ++i)
                {
                    row[i] = static_cast<T>((i * 13 + y * 7) % 97);
                }
            }
            if constexpr (std::is_floating_point_v<T>)
            {
                source.template at<T>(0, 0) = -T{};
                source.template at<T>(1, 0) = std::numeric_limits<T>::quiet_NaN();
                source.template at<T>(2, 0) = std::numeric_limits<T>::infinity();
                source.template at<T>(3, 0) = -std::numeric_limits<T>::infinity();
            }
            Image second(source.info());
            std::fill(second.samples<T>().begin(), second.samples<T>().end(), T{8});
            convertDestination<std::uint8_t>(source);
            convertDestination<std::int8_t>(source);
            convertDestination<std::uint16_t>(source);
            convertDestination<std::int16_t>(source);
            convertDestination<std::uint32_t>(source);
            convertDestination<std::int32_t>(source);
            convertDestination<float>(source);
            convertDestination<double>(source);
            for (auto mode : {ThresholdMode::Binary,
                              ThresholdMode::BinaryInverse,
                              ThresholdMode::Truncate,
                              ThresholdMode::ToZero,
                              ThresholdMode::ToZeroInverse})
            {
                checkDestination<T>(threshold(source, 31.5, 200, mode),
                                    [&](ImageView out) { threshold(source, out, 31.5, 200, mode); });
            }
            checkDestination<T>(absdiff(source, second.view()),
                                [&](ImageView out) { absdiff(source, second.view(), out); });
            checkDestination<T>(addWeighted(source, second.view(), {.alpha = .75, .beta = -.5, .gamma = 2}),
                                [&](ImageView out)
                                { addWeighted(source, second.view(), out, {.alpha = .75, .beta = -.5, .gamma = 2}); });
            if constexpr (std::is_floating_point_v<T>)
            {
                checkDestination<T>(magnitude(source, second.view()),
                                    [&](ImageView out) { magnitude(source, second.view(), out); });
            }
            const double lower[] = {3, 4, 5}, upper[] = {70, 80, 90};
            checkDestination<std::uint8_t>(inRange(source, lower, upper),
                                           [&](ImageView out) { inRange(source, out, lower, upper); });
            auto gray = cvtColor(source, ColorConversion::RGBToGray);
            checkDestination<T>(gray, [&](ImageView out) { cvtColor(source, out, ColorConversion::RGBToGray); });
            checkDestination<T>(cvtColor(gray.view(), ColorConversion::GrayToRGB),
                                [&](ImageView out) { cvtColor(gray.view(), out, ColorConversion::GrayToRGB); });
            Image rgba({4, 3, 4, pixelTypeOf<T>(), ColorModel::RGBA});
            std::fill(rgba.samples<T>().begin(), rgba.samples<T>().end(), T{19});
            for (auto mode : {ColorConversion::RGBAToGray, ColorConversion::RGBAToRGB})
            {
                checkDestination<T>(cvtColor(rgba.view(), mode),
                                    [&](ImageView out) { cvtColor(rgba.view(), out, mode); });
            }
        }

        template <typename Function> void rejectedUnchanged(Image& image, Function function)
        {
            const auto before = image.clone();
            throws<placv::ArgumentError>(function);
            require(image.info() == before.info() &&
                        std::equal(image.bytes().begin(), image.bytes().end(), before.bytes().begin()),
                    "Rejected operation wrote destination pixels");
        }

        void destinationErrors()
        {
            Image source({4, 3, 1, PixelType::Float64, ColorModel::Gray});
            std::fill(source.samples<double>().begin(), source.samples<double>().end(), 17);
            Image output(source.info());
            std::fill(output.samples<double>().begin(), output.samples<double>().end(), 77);
            Image other(source.info());
            const double lower[] = {1}, upper[] = {90};
            for (auto bad_info : {ImageInfo{3, 3, 1, PixelType::Float64, ColorModel::Gray},
                                  ImageInfo{4, 3, 1, PixelType::UInt16, ColorModel::Gray}})
            {
                Image bad(bad_info);
                if (bad_info.pixelType == PixelType::Float64)
                {
                    rejectedUnchanged(bad, [&] { convertTo(source.view(), bad.view()); });
                }
                rejectedUnchanged(bad, [&] { threshold(source.view(), bad.view(), 5); });
                rejectedUnchanged(bad, [&] { absdiff(source.view(), other.view(), bad.view()); });
                rejectedUnchanged(
                    bad, [&] { addWeighted(source.view(), other.view(), bad.view(), {.alpha = 1, .beta = 1}); });
                rejectedUnchanged(bad, [&] { magnitude(source.view(), other.view(), bad.view()); });
                rejectedUnchanged(bad, [&] { inRange(source.view(), bad.view(), lower, upper); });
                rejectedUnchanged(bad, [&] { cvtColor(source.view(), bad.view(), ColorConversion::GrayToRGB); });
            }
            rejectedUnchanged(source, [&] { convertTo(source.view(), source.view()); });
            rejectedUnchanged(source, [&] { threshold(source.view(), source.view(), 5); });
            rejectedUnchanged(source, [&] { absdiff(other.view(), source.view(), source.view()); });
            rejectedUnchanged(
                source, [&] { addWeighted(source.view(), other.view(), source.view(), {.alpha = 1, .beta = 1}); });
            rejectedUnchanged(source, [&] { magnitude(other.view(), source.view(), source.view()); });
            const auto a = source.view().subview({0, 0, 3, 3});
            const auto b = source.view().subview({1, 0, 3, 3});
            rejectedUnchanged(source, [&] { convertTo(a, b); });
            rejectedUnchanged(source, [&] { threshold(a, b, 5); });
            rejectedUnchanged(output,
                              [&] { threshold(source.view(), output.view(), 5, 255, static_cast<ThresholdMode>(99)); });
            rejectedUnchanged(
                output, [&] { convertTo(source.view(), output.view(), std::numeric_limits<double>::infinity()); });
            rejectedUnchanged(output,
                              [&]
                              {
                                  addWeighted(
                                      source.view(),
                                      other.view(),
                                      output.view(),
                                      {.alpha = 1, .beta = 1, .gamma = std::numeric_limits<double>::quiet_NaN()});
                              });
            Image mask({4, 3, 1, PixelType::UInt8, ColorModel::Gray});
            std::fill(mask.samples<std::uint8_t>().begin(), mask.samples<std::uint8_t>().end(), std::uint8_t{71});
            rejectedUnchanged(mask, [&] { inRange(mask.view(), mask.view(), lower, upper); });
            rejectedUnchanged(mask, [&] { inRange(source.view(), mask.view(), upper, lower); });
            rejectedUnchanged(mask, [&] { inRange(source.view(), mask.view(), {}, upper); });
            Image unspecified_mask({4, 3, 1, PixelType::UInt8});
            inRange(source.view(), unspecified_mask.view(), lower, upper);
            require(countNonZero(unspecified_mask) == source.width() * source.height(),
                    "Pixel mask output must accept an Unspecified label");
            for (auto bad_info : {ImageInfo{3, 3, 3, PixelType::Float64, ColorModel::RGB},
                                  ImageInfo{4, 3, 3, PixelType::Float64, ColorModel::Unspecified},
                                  ImageInfo{4, 3, 3, PixelType::UInt16, ColorModel::RGB}})
            {
                Image bad(bad_info);
                rejectedUnchanged(bad, [&] { cvtColor(source.view(), bad.view(), ColorConversion::GrayToRGB); });
            }
            Image rgb({4, 3, 3, PixelType::Float64, ColorModel::RGB});
            std::fill(rgb.samples<double>().begin(), rgb.samples<double>().end(), 77);
            rejectedUnchanged(rgb, [&] { cvtColor(source.view(), rgb.view(), static_cast<ColorConversion>(99)); });
        }
    } // namespace

    void destinationTests()
    {
        createTests<std::uint8_t>();
        createTests<std::int8_t>();
        createTests<std::uint16_t>();
        createTests<std::int16_t>();
        createTests<std::uint32_t>();
        createTests<std::int32_t>();
        createTests<float>();
        createTests<double>();
        overlapTests();
        pointDestinations<std::uint8_t>();
        pointDestinations<std::int8_t>();
        pointDestinations<std::uint16_t>();
        pointDestinations<std::int16_t>();
        pointDestinations<std::uint32_t>();
        pointDestinations<std::int32_t>();
        pointDestinations<float>();
        pointDestinations<double>();
        destinationErrors();
    }
} // namespace test
