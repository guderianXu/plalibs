#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        int reflected(int position, int size)
        {
            if (size == 1)
            {
                return 0;
            }
            while (position < 0 || position >= size)
            {
                position = position < 0 ? -position : 2 * size - position - 2;
            }
            return position;
        }

        template <typename T> void filterReference()
        {
            Image parent({6, 5, 2, pixelTypeOf<T>()});
            std::fill(parent.samples<T>().begin(), parent.samples<T>().end(), T{99});
            auto view = parent.view().subview({1, 1, 3, 2});
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    view.template at<T>(x, y, 0) = static_cast<T>(x * x + 7 * y);
                    view.template at<T>(x, y, 1) = static_cast<T>(30 - 2 * x - 3 * y);
                }
            }
            // Independent direct 2D convolution, including kernel larger than ROI.
            for (auto border : {BorderMode::Reflect101, BorderMode::Replicate})
            {
                auto actual = gaussianBlur(view, 7, 1.3, border);
                Image gradient =
                    sobel(view, 1, 0, {.outputType = PixelType::Float64, .scale = .25, .delta = -2, .border = border});
                Image blur_parent({7, 4, 2, pixelTypeOf<T>()});
                Image gradient_parent({7, 4, 2, PixelType::Float64});
                std::fill(blur_parent.samples<T>().begin(), blur_parent.samples<T>().end(), T{77});
                std::fill(gradient_parent.samples<double>().begin(), gradient_parent.samples<double>().end(), 77);
                auto blur_roi = blur_parent.view().subview({2, 1, 3, 2});
                auto gradient_roi = gradient_parent.view().subview({2, 1, 3, 2});
                gaussianBlur(view, blur_roi, 7, 1.3, border);
                sobel(view, gradient_roi, 1, 0, {.scale = .25, .delta = -2, .border = border});
                for (int y = 0; y < 2; ++y)
                {
                    for (int x = 0; x < 3; ++x)
                    {
                        for (std::size_t c = 0; c < 2; ++c)
                        {
                            double sum = 0, weights = 0;
                            for (int dy = -3; dy <= 3; ++dy)
                            {
                                for (int dx = -3; dx <= 3; ++dx)
                                {
                                    const auto sx = border == BorderMode::Replicate ? std::clamp(x + dx, 0, 2)
                                                                                    : reflected(x + dx, 3);
                                    const auto sy = border == BorderMode::Replicate ? std::clamp(y + dy, 0, 1)
                                                                                    : reflected(y + dy, 2);
                                    const auto weight = std::exp(-(dx * dx + dy * dy) / (2 * 1.3 * 1.3));
                                    sum += weight * view.template at<T>(sx, sy, c);
                                    weights += weight;
                                }
                            }
                            const auto expected = std::is_integral_v<T> ? std::round(sum / weights) : sum / weights;
                            require(std::abs(static_cast<double>(actual.template at<T>(x, y, c)) - expected) < 2e-6,
                                    "Separable Gaussian differs from direct 2D convolution");
                            double derivative = 0;
                            for (int dy = -1; dy <= 1; ++dy)
                            {
                                const int sy =
                                    border == BorderMode::Replicate ? std::clamp(y + dy, 0, 1) : reflected(y + dy, 2);
                                const int lx =
                                    border == BorderMode::Replicate ? std::clamp(x - 1, 0, 2) : reflected(x - 1, 3);
                                const int rx =
                                    border == BorderMode::Replicate ? std::clamp(x + 1, 0, 2) : reflected(x + 1, 3);
                                derivative +=
                                    (dy == 0 ? 2.0 : 1.0) * (static_cast<double>(view.template at<T>(rx, sy, c)) -
                                                             view.template at<T>(lx, sy, c));
                            }
                            require(gradient.at<double>(x, y, c) == derivative * .25 - 2,
                                    "Sobel x kernel/scale/delta failed");
                            require(blur_roi.template at<T>(x, y, c) == actual.template at<T>(x, y, c) &&
                                        gradient_roi.at<double>(x, y, c) == gradient.at<double>(x, y, c),
                                    "Filter destination ROI differs from allocated output");
                        }
                    }
                }
                for (std::size_t y = 0; y < 4; ++y)
                {
                    for (std::size_t x = 0; x < 7; ++x)
                    {
                        if (x < 2 || x >= 5 || y == 0 || y == 3)
                        {
                            require(blur_parent.template at<T>(x, y) == T{77} && gradient_parent.at<double>(x, y) == 77,
                                    "Filter wrote outside destination ROI");
                        }
                    }
                }
            }
            Image singleton({1, 1, 1, pixelTypeOf<T>()});
            singleton.at<T>(0, 0) = T{17};
            auto blur = gaussianBlur(singleton.view(), 9, 2);
            require(std::abs(static_cast<double>(blur.template at<T>(0, 0)) - 17.0) < 1e-5,
                    "Singleton Gaussian border failed");
            require(sobel(singleton.view(), 0, 1).at<float>(0, 0) == 0, "Singleton Sobel failed");
        }

        bool equalFloating(double left, double right)
        {
            return (std::isnan(left) && std::isnan(right)) ||
                   (left == right && std::signbit(left) == std::signbit(right));
        }

        void streamedFilters()
        {
            // Non-contiguous multi-band input, enough rows to overwrite ring slots.
            for (const auto shape : {ImageRegion{1, 1, 11, 19}, ImageRegion{1, 1, 1, 19}, ImageRegion{1, 1, 19, 1}})
            {
                Image parent({shape.width + 2, shape.height + 2, 3, PixelType::Float64});
                auto source = parent.view().subview(shape);
                for (std::size_t y = 0; y < shape.height; ++y)
                {
                    auto row = source.row<double>(y);
                    for (std::size_t i = 0; i < row.size(); ++i)
                    {
                        row[i] = std::sin(static_cast<double>(i + 31 * y)) * (i % 2 ? 1e100 : 1e-100);
                    }
                }
                source.at<double>(0, 0, 0) = std::numeric_limits<double>::quiet_NaN();
                source.at<double>(0, 0, 1) = std::numeric_limits<double>::infinity();
                source.at<double>(shape.width - 1, shape.height - 1, 2) = -std::numeric_limits<double>::infinity();
                for (const auto border : {BorderMode::Reflect101, BorderMode::Replicate})
                {
                    const auto index = [&](int p, int size)
                    { return border == BorderMode::Replicate ? std::clamp(p, 0, size - 1) : reflected(p, size); };
                    for (const int kernel_size : {1, 3, 5, 7, 23})
                    {
                        const int radius = kernel_size / 2;
                        std::vector<double> kernel(kernel_size);
                        double sum = 0;
                        for (int k = 0; k < kernel_size; ++k)
                        {
                            const double distance = (k - radius) / 1.3;
                            kernel[k] = std::exp(-.5 * distance * distance);
                            sum += kernel[k];
                        }
                        for (auto& weight : kernel)
                        {
                            weight /= sum;
                        }
                        Image horizontal(source.info());
                        for (int y = 0; y < static_cast<int>(shape.height); ++y)
                        {
                            for (int x = 0; x < static_cast<int>(shape.width); ++x)
                            {
                                for (int k = 0; k < kernel_size; ++k)
                                {
                                    const int sx = index(x + k - radius, static_cast<int>(shape.width));
                                    for (std::size_t c = 0; c < 3; ++c)
                                    {
                                        horizontal.at<double>(x, y, c) += kernel[k] * source.at<double>(sx, y, c);
                                    }
                                }
                            }
                        }
                        const auto actual = gaussianBlur(source, kernel_size, 1.3, border);
                        for (int y = 0; y < static_cast<int>(shape.height); ++y)
                        {
                            for (std::size_t i = 0; i < shape.width * 3; ++i)
                            {
                                double expected = 0;
                                for (int k = 0; k < kernel_size; ++k)
                                {
                                    const int sy = index(y + k - radius, static_cast<int>(shape.height));
                                    expected += kernel[k] * horizontal.view().row<double>(sy)[i];
                                }
                                require(equalFloating(actual.view().row<double>(y)[i], expected),
                                        "Streamed Gaussian changed accumulation order or ring border samples");
                            }
                        }
                    }
                    for (const bool horizontal : {false, true})
                    {
                        const auto actual =
                            sobel(source,
                                  horizontal ? 1 : 0,
                                  horizontal ? 0 : 1,
                                  {.outputType = PixelType::Float64, .scale = .25, .delta = -2, .border = border});
                        for (int y = 0; y < static_cast<int>(shape.height); ++y)
                        {
                            for (int x = 0; x < static_cast<int>(shape.width); ++x)
                            {
                                for (std::size_t c = 0; c < 3; ++c)
                                {
                                    double expected = 0;
                                    for (int dy = -1; dy <= 1; ++dy)
                                    {
                                        for (int dx = -1; dx <= 1; ++dx)
                                        {
                                            const int weight =
                                                horizontal ? dx * (dy == 0 ? 2 : 1) : dy * (dx == 0 ? 2 : 1);
                                            if (weight != 0)
                                            {
                                                expected += weight * source.at<double>(
                                                                         index(x + dx, static_cast<int>(shape.width)),
                                                                         index(y + dy, static_cast<int>(shape.height)),
                                                                         c);
                                            }
                                        }
                                    }
                                    require(equalFloating(actual.at<double>(x, y, c), expected * .25 - 2),
                                            "Optimized Sobel changed accumulation order or NaN/Inf behavior");
                                }
                            }
                        }
                    }
                }
            }
        }

        void filterDestinationErrors()
        {
            Image image({5, 4, 1, PixelType::Float64});
            std::fill(image.samples<double>().begin(), image.samples<double>().end(), 43);
            Image output(image.info());
            std::fill(output.samples<double>().begin(), output.samples<double>().end(), 77);
            const auto source = image.view();
            const auto destination = output.view();
            throws<placv::ArgumentError>([&] { gaussianBlur(source, source, 3, 1); });
            throws<placv::ArgumentError>([&] { sobel(source, source, 1, 0); });
            const auto offset = source.subview({1, 0, 4, 4});
            const auto overlapping = source.subview({0, 0, 4, 4});
            throws<placv::ArgumentError>([&] { gaussianBlur(offset, overlapping, 3, 1); });
            throws<placv::ArgumentError>([&] { sobel(offset, overlapping, 1, 0); });
            throws<placv::ArgumentError>([&] { gaussianBlur(source, destination, 4, 1); });
            throws<placv::ArgumentError>([&] { gaussianBlur(source, destination, 3, -1); });
            throws<placv::ArgumentError>([&] { gaussianBlur(source, destination, 3, 1, static_cast<BorderMode>(99)); });
            throws<placv::ArgumentError>([&] { sobel(source, destination, 1, 1); });
            throws<placv::ArgumentError>(
                [&] { sobel(source, destination, 1, 0, {.scale = std::numeric_limits<double>::infinity()}); });
            throws<placv::ArgumentError>([&] { gaussianBlur(source, destination.subview({0, 0, 4, 4}), 3, 1); });
            throws<placv::ArgumentError>([&] { sobel(source, destination.subview({0, 0, 4, 4}), 1, 0); });
            require(std::all_of(image.samples<double>().begin(),
                                image.samples<double>().end(),
                                [](double v) { return v == 43; }) &&
                        std::all_of(output.samples<double>().begin(),
                                    output.samples<double>().end(),
                                    [](double v) { return v == 77; }),
                    "Invalid filter call changed source or destination");
        }

        void interpolationTests()
        {
            Image image({2, 2, 1, PixelType::UInt16});
            const std::uint16_t values[] = {0, 20, 40, 60};
            std::copy(std::begin(values), std::end(values), image.samples<std::uint16_t>().begin());
            Image linear = resize(image.view(), {3, 3});
            const std::uint16_t expected[] = {0, 10, 20, 20, 30, 40, 40, 50, 60};
            require(std::equal(std::begin(expected), std::end(expected), linear.samples<std::uint16_t>().begin()),
                    "Bilinear half-pixel coordinates failed");
            require(resize(image.view(), {1, 1}).at<std::uint16_t>(0, 0) == 30, "Bilinear reduction center failed");
            auto horizontal = flip(image.view(), FlipAxis::Horizontal);
            auto vertical = flip(image.view(), FlipAxis::Vertical);
            require(horizontal.at<std::uint16_t>(0, 0) == 20 && vertical.at<std::uint16_t>(0, 0) == 40,
                    "Flip axis failed");
            Image floating({3, 1, 1, PixelType::Float64});
            floating.at<double>(0, 0) = 7;
            floating.at<double>(1, 0) = std::numeric_limits<double>::quiet_NaN();
            floating.at<double>(2, 0) = std::numeric_limits<double>::infinity();
            Image same = resize(floating.view(), {3, 1});
            require(same.at<double>(0, 0) == 7 && std::isnan(same.at<double>(1, 0)) &&
                        std::isinf(same.at<double>(2, 0)),
                    "Zero-weight interpolation contaminated exact sample");
            Image mixed = resize(floating.view(), {5, 1});
            require(std::isnan(mixed.at<double>(1, 0)), "Bilinear interpolation must propagate contributing NaN");
            auto identity = gaussianBlur(floating.view(), 3, std::numeric_limits<double>::min());
            require(identity.at<double>(0, 0) == 7, "Zero Gaussian weights must not propagate NaN");
            Image zero_weight({3, 3, 1, PixelType::Float64});
            for (std::size_t y = 0; y < 3; ++y)
            {
                zero_weight.at<double>(0, y) = 2;
                zero_weight.at<double>(1, y) = std::numeric_limits<double>::quiet_NaN();
                zero_weight.at<double>(2, y) = 5;
            }
            require(sobel(zero_weight.view(), 1, 0, {.outputType = PixelType::Float64}).at<double>(1, 1) == 12,
                    "Sobel x must ignore center-column NaN with zero weight");
            for (std::size_t x = 0; x < 3; ++x)
            {
                zero_weight.at<double>(x, 0) = 2;
                zero_weight.at<double>(x, 1) = std::numeric_limits<double>::infinity();
                zero_weight.at<double>(x, 2) = 5;
            }
            require(sobel(zero_weight.view(), 0, 1, {.outputType = PixelType::Float64}).at<double>(1, 1) == 12,
                    "Sobel y must ignore middle-row infinity with zero weight");
            Image ramp({3, 3, 1, PixelType::Int32});
            for (std::size_t y = 0; y < 3; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    ramp.at<std::int32_t>(x, y) = 100 - static_cast<int>(y) * 5;
                }
            }
            require(sobel(ramp.view(), 0, 1).at<float>(1, 1) == -40, "Negative vertical derivative lost");
        }

        void spatialErrors()
        {
            Image image({1, 1, 1});
            Image empty;
            throws<placv::ArgumentError>([&] { resize(empty.view(), {1, 1}); });
            throws<placv::ArgumentError>([&] { resize(image.view(), {0, 1}); });
            throws<placv::ResourceError>([&] { resize(image.view(), {SIZE_MAX, 2}); });
            throws<placv::ArgumentError>([&] { resize(image.view(), {1, 1}, static_cast<Interpolation>(99)); });
            throws<placv::ArgumentError>([&] { flip(image.view(), static_cast<FlipAxis>(99)); });
            throws<placv::ArgumentError>([&] { gaussianBlur(image.view(), 0, 1); });
            throws<placv::ArgumentError>([&] { gaussianBlur(image.view(), 2, 1); });
            throws<placv::ArgumentError>([&] { gaussianBlur(image.view(), 3, 0); });
            throws<placv::ArgumentError>([&] { gaussianBlur(image.view(), 3, 1, static_cast<BorderMode>(99)); });
            throws<placv::ArgumentError>([&] { sobel(image.view(), 1, 1); });
            throws<placv::ArgumentError>([&] { sobel(image.view(), 1, 0, {.outputType = PixelType::UInt16}); });
        }
    } // namespace

    void spatialTests()
    {
        filterReference<std::uint8_t>();
        filterReference<std::int8_t>();
        filterReference<std::uint16_t>();
        filterReference<std::int16_t>();
        filterReference<std::uint32_t>();
        filterReference<std::int32_t>();
        filterReference<float>();
        filterReference<double>();
        streamedFilters();
        filterDestinationErrors();
        interpolationTests();
        spatialErrors();
    }
} // namespace test
