#include <algorithm>
#include <cmath>
#include <limits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        int reflect(int x, int size)
        {
            if (size == 1)
            {
                return 0;
            }
            while (x < 0 || x >= size)
            {
                x = x < 0 ? -x : 2 * size - x - 2;
            }
            return x;
        }

        template <typename T> void geometryReference()
        {
            Image parent(5, 4, pixelTypeOf<T>(), 2);
            const ImageView source = parent.view({1, 1, 3, 2});
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    source.at<T>(x, y, 0) = static_cast<T>(2 * x + 10 * y);
                    source.at<T>(x, y, 1) = static_cast<T>(40 + 2 * x + 10 * y);
                }
            }
            Image mx(3, 2, PixelType::Float32), my(3, 2, PixelType::Float64);
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 3; ++x)
                {
                    mx.at<float>(x, y) = static_cast<float>(x);
                    my.at<double>(x, y) = static_cast<double>(y);
                }
            }
            const Image identity = remap(source, mx, my);
            const AffineTransform affine{1, 0, 0, 0, 1, 0};
            const Image warped = warpAffine(source, affine, {3, 2});
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t i = 0; i < 6; ++i)
                {
                    require(identity.row<T>(y)[i] == source.row<T>(y)[i] && warped.row<T>(y)[i] == source.row<T>(y)[i],
                            "Identity remap/affine changed source pixels");
                }
            }
            mx.at<float>(0, 0) = .5f;
            my.at<double>(0, 0) = .25;
            const Image linear = remap(source, mx, my);
            const double expected = std::is_integral_v<T> ? 4 : 3.5;
            require(linear.at<T>(0, 0, 0) == expected, "Remap bilinear coordinates/rounding are incorrect");
            const Image nearest = remap(source, mx, my, {.interpolation = Interpolation::Nearest});
            require(nearest.at<T>(0, 0, 0) == T{2}, "Remap nearest uses incorrect pixel centers");
            mx.at<float>(0, 0) = -.5f;
            my.at<double>(0, 0) = 0;
            const Image padded =
                remap(source,
                      mx,
                      my,
                      {.interpolation = Interpolation::Linear, .border = BorderMode::Constant, .borderValue = 42});
            require(padded.at<T>(0, 0, 0) == T{21}, "Remap constant border must interpolate each neighbour");
            mx.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
            const Image invalid =
                remap(source,
                      mx,
                      my,
                      {.interpolation = Interpolation::Linear, .border = BorderMode::Replicate, .borderValue = 42});
            require(invalid.at<T>(0, 0, 0) == T{42}, "Nonfinite map entries must use the background value");

            const std::array<int, 5> kernel{1, 4, 6, 4, 1};
            for (const BorderMode border : {BorderMode::Reflect101, BorderMode::Replicate})
            {
                const Image down = pyrDown(source, border);
                require(down.width() == 2 && down.height() == 1, "Pyramid must ceil-half odd dimensions");
                for (int x = 0; x < 2; ++x)
                {
                    for (std::size_t c = 0; c < 2; ++c)
                    {
                        double value = 0;
                        for (int dy = -2; dy <= 2; ++dy)
                        {
                            for (int dx = -2; dx <= 2; ++dx)
                            {
                                const int sx = border == BorderMode::Replicate ? std::clamp(2 * x + dx, 0, 2)
                                                                               : reflect(2 * x + dx, 3);
                                const int sy = border == BorderMode::Replicate ? std::clamp(dy, 0, 1) : reflect(dy, 2);
                                value += kernel[dx + 2] * kernel[dy + 2] * static_cast<double>(source.at<T>(sx, sy, c));
                            }
                        }
                        value /= 256;
                        if constexpr (std::is_integral_v<T>)
                        {
                            value = std::round(value);
                        }
                        require(std::abs(static_cast<double>(down.at<T>(x, 0, c)) - value) < 2e-6,
                                "PyrDown differs from independent binomial convolution");
                    }
                }
            }
            const std::vector<Image> pyramid = buildGaussianPyramid(source, 100);
            require(pyramid.size() == 3 && pyramid[0].width() == 3 && pyramid[1].width() == 2 &&
                        pyramid[2].width() == 1 && pyramid[2].height() == 1 &&
                        pyramid[0].row<T>(0).data() != source.row<T>(0).data(),
                    "Pyramid levels must include independent original and stop at 1x1");
            Image output_parent(5, 4, pixelTypeOf<T>(), 2);
            std::fill(output_parent.samples<T>().begin(), output_parent.samples<T>().end(), T{77});
            const ImageView destination = output_parent.view({1, 1, 2, 1});
            pyrDown(source, destination);
            require(output_parent.at<T>(0, 1, 0) == T{77} && output_parent.at<T>(3, 1, 0) == T{77} &&
                        output_parent.at<T>(1, 2, 0) == T{77},
                    "PyrDown wrote outside destination ROI");
        }

        void reconstructionReference()
        {
            Image source(2, 2, PixelType::Float64);
            source.at<double>(0, 0) = 2;
            source.at<double>(1, 0) = 10;
            source.at<double>(0, 1) = 14;
            source.at<double>(1, 1) = 22;
            const std::array<int, 5> kernel{1, 4, 6, 4, 1};
            for (const std::size_t size : {std::size_t{3}, std::size_t{4}, std::size_t{5}})
            {
                const Image up = pyrUp(source, {size, size});
                for (int y = 0; y < static_cast<int>(size); ++y)
                {
                    for (int x = 0; x < static_cast<int>(size); ++x)
                    {
                        double expected = 0;
                        for (int dy = -2; dy <= 2; ++dy)
                        {
                            for (int dx = -2; dx <= 2; ++dx)
                            {
                                const int sx = reflect(x + dx, 4), sy = reflect(y + dy, 4);
                                if (sx % 2 == 0 && sy % 2 == 0)
                                {
                                    expected +=
                                        source.at<double>(sx / 2, sy / 2) * kernel[dx + 2] * kernel[dy + 2] / 64.0;
                                }
                            }
                        }
                        require(up.at<double>(x, y) == expected,
                                "PyrUp differs from zero insertion/convolution reference");
                    }
                }
            }
            Image one(1, 1, PixelType::UInt16);
            one.at<std::uint16_t>(0, 0) = 60000;
            const Image down = pyrDown(one);
            const Image up = pyrUp(one);
            require(down.at<std::uint16_t>(0, 0) == 60000 && up.at<std::uint16_t>(1, 1) == 60000,
                    "Pyramid singleton lost 16-bit constant values");
        }

        void transformAndFailureTests()
        {
            Image input(5, 4, PixelType::Float64);
            for (std::size_t y = 0; y < input.height(); ++y)
            {
                for (std::size_t x = 0; x < input.width(); ++x)
                {
                    input.at<double>(x, y) = static_cast<double>(x + 10 * y);
                }
            }
            const AffineTransform shift{1, 0, 1, 0, 1, 1};
            const Image translated = warpAffine(
                input,
                shift,
                {5, 4},
                {.interpolation = Interpolation::Nearest, .border = BorderMode::Constant, .borderValue = -7});
            require(translated.at<double>(0, 0) == -7 && translated.at<double>(2, 2) == 11,
                    "Affine transform direction should be source to destination");
            const PerspectiveTransform projective{1, 0, 0, 0, 1, 0, .1, 0, 1};
            const Image warped = warpPerspective(input, projective, {2, 2});
            require(std::abs(warped.at<double>(1, 1) - 11 / .9) < 1e-12, "Perspective division/inversion is incorrect");
            Image output(2, 2, PixelType::Float64);
            std::fill(output.samples<double>().begin(), output.samples<double>().end(), 77);
            const PerspectiveTransform singular{.coefficients = {}};
            throws<placv::ArgumentError>([&] { warpPerspective(input, output, singular, {2, 2}); });
            require(output.at<double>(1, 1) == 77, "Invalid transform modified reused destination");
            throws<placv::ArgumentError>([&] { pyrDown(input, input); });
            throws<placv::ArgumentError>([&] { static_cast<void>(pyrUp(input, {3, 3})); });
            throws<placv::ArgumentError>([&] { static_cast<void>(buildGaussianPyramid(input, 0)); });
            Image mx(2, 2, PixelType::Float32), my(2, 2, PixelType::Float32);
            throws<placv::ArgumentError>([&] { remap(input, mx, my, mx); });
            mx.at<float>(0, 0) = -.25f;
            my.at<float>(0, 0) = 0;
            const Image reflected =
                remap(input, mx, my, {.interpolation = Interpolation::Linear, .border = BorderMode::Reflect101});
            const Image replicated =
                remap(input, mx, my, {.interpolation = Interpolation::Linear, .border = BorderMode::Replicate});
            require(reflected.at<double>(0, 0) == .25 && replicated.at<double>(0, 0) == 0,
                    "Remap Reflect101/Replicate borders are incorrect");
        }
    } // namespace

    void geometryTests()
    {
        geometryReference<std::uint8_t>();
        geometryReference<std::int8_t>();
        geometryReference<std::uint16_t>();
        geometryReference<std::int16_t>();
        geometryReference<std::uint32_t>();
        geometryReference<std::int32_t>();
        geometryReference<float>();
        geometryReference<double>();
        reconstructionReference();
        transformAndFailureTests();
    }
} // namespace test
