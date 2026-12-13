#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <std::size_t N> void close(const std::array<double, N>& actual, const std::array<double, N>& expected)
        {
            for (std::size_t i = 0; i < N; ++i)
            {
                require(std::isfinite(actual[i]) && std::abs(actual[i] - expected[i]) < 1e-13,
                        "Unexpected transform coefficient");
            }
        }

        void transforms()
        {
            const AffineTransform identity;
            close(identity.coefficients, AffineTransform::identity().coefficients);
            const AffineTransform scale{.coefficients = {2, 0, 0, 0, 3, 0}};
            const AffineTransform shift{.coefficients = {1, 0, 5, 0, 1, -7}};
            // Noncommuting maps distinguish both matrix layout and composition direction.
            close(scale.compose(shift).coefficients, std::array<double, 6>{2, 0, 10, 0, 3, -21});
            close(shift.compose(scale).coefficients, std::array<double, 6>{2, 0, 5, 0, 3, -7});
            const AffineTransform affine{.coefficients = {2, .5, 5, -.25, 3, -7}};
            close(affine.inverse().compose(affine).coefficients, identity.coefficients);
            close(affine.compose(affine.inverse()).coefficients, identity.coefficients);
            const AffineTransform distant{.coefficients = {1, 0, 1e150, 0, 1, -1e150}};
            require(distant.inverse().coefficients[2] == -1e150 && distant.inverse().coefficients[5] == 1e150,
                    "Large translation incorrectly made the affine linear part singular");

            const PerspectiveTransform perspective{.coefficients = {2, .1, 4, -.2, 3, 5, .01, .02, 1}};
            const PerspectiveTransform perspective_identity;
            close(perspective_identity.coefficients, PerspectiveTransform::identity().coefficients);
            close(perspective.inverse().compose(perspective).coefficients, perspective_identity.coefficients);
            close(perspective.compose(perspective.inverse()).coefficients, perspective_identity.coefficients);
            const PerspectiveTransform projective_scale{.coefficients = {2, 0, 0, 0, 3, 0, 0, 0, 1}};
            const PerspectiveTransform projective_shift{.coefficients = {1, 0, 5, 0, 1, -7, 0, 0, 1}};
            close(projective_scale.compose(projective_shift).coefficients,
                  std::array<double, 9>{2, 0, 10, 0, 3, -21, 0, 0, 1});
            // inverse() returns the actual matrix inverse, not only a homogeneous rescaling.
            const PerspectiveTransform large{.coefficients = {2e150, 0, 0, 0, 2e150, 0, 0, 0, 2e150}};
            require(std::abs(large.inverse().coefficients[0] / 5e-151 - 1) < 1e-15,
                    "Perspective inverse lost its matrix scale");
            const AffineTransform singular{.coefficients = {1, 2, 3, 2, 4, 6}};
            const PerspectiveTransform zero{.coefficients = {}};
            throws<placv::ArgumentError>([&] { singular.inverse(); });
            throws<placv::ArgumentError>([&] { zero.inverse(); });
            AffineTransform invalid = identity;
            invalid.coefficients[0] = std::numeric_limits<double>::quiet_NaN();
            throws<placv::ArgumentError>([&] { invalid.inverse(); });
            throws<placv::ArgumentError>([&] { identity.compose(invalid); });
            PerspectiveTransform invalid_projective = perspective_identity;
            invalid_projective.coefficients[0] = std::numeric_limits<double>::infinity();
            throws<placv::ArgumentError>([&] { invalid_projective.inverse(); });
            throws<placv::ArgumentError>([&] { perspective.compose(invalid_projective); });
            const AffineTransform excessive{.coefficients = {std::numeric_limits<double>::max(), 0, 0, 0, 1, 0}};
            throws<placv::ResourceError>([&] { excessive.compose(scale); });
            const AffineTransform tiny{
                .coefficients = {
                    std::numeric_limits<double>::denorm_min(), 0, 0, 0, std::numeric_limits<double>::denorm_min(), 0}};
            throws<placv::ResourceError>([&] { tiny.inverse(); });
        }

        Image ramp()
        {
            Image image(4, 3, PixelType::Float64);
            for (std::size_t y = 0; y < image.height(); ++y)
            {
                for (std::size_t x = 0; x < image.width(); ++x)
                {
                    image.at<double>(x, y) = static_cast<double>(10 * x + 20 * y);
                }
            }
            return image;
        }

        void optionsAndOutputs()
        {
            const Image source = ramp();
            require(source.size() == Size{4, 3} && source.view({1, 0, 2, 3}).size() == Size{2, 3},
                    "Size accessors swapped width and height");
            const Image scaled = resize(source, {.width = 6, .height = 2});
            require(scaled.size() == Size{6, 2}, "resize did not use Size");
            Image output(source.info());
            const double* storage = output.samples<double>().data();
            addWeighted(source, source, output, {.alpha = .25, .beta = .75, .gamma = -2});
            require(output.samples<double>().data() == storage && output.at<double>(1, 1) == 28,
                    "Weighted options changed output reuse or arithmetic");
            throws<placv::ArgumentError>(
                [&] { addWeighted(source, source, output, {.alpha = std::numeric_limits<double>::quiet_NaN()}); });
            require(output.at<double>(1, 1) == 28, "Invalid weighted options modified destination");
            const Image default_gradient = sobel(source, 1, 0);
            require(default_gradient.pixelType() == PixelType::Float32 && default_gradient.at<float>(1, 1) == 80,
                    "Default Sobel output contract changed");
            const SobelOptions options{.outputType = PixelType::Float64, .scale = .25, .delta = 2};
            sobel(source, output, 1, 0, options);
            require(output.at<double>(1, 1) == 22, "SobelOptions were not applied");
            sobel(source, output.view(), 1, 0, {.scale = .25, .delta = 2});
            require(output.at<double>(1, 1) == 22, "Sobel view did not infer destination precision");
            throws<placv::ArgumentError>([&]
                                         { sobel(source, output.view(), 1, 0, {.outputType = PixelType::Float32}); });
            require(output.at<double>(1, 1) == 22, "Conflicting Sobel output type modified destination");

            const AffineTransform shift{.coefficients = {1, 0, 1, 0, 1, 1}};
            const WarpOptions nearest{.interpolation = Interpolation::Nearest, .borderValue = -7};
            warpAffine(source, output, shift, {5, 4}, nearest);
            storage = output.samples<double>().data();
            require(output.size() == Size{5, 4} && output.at<double>(0, 0) == -7 && output.at<double>(2, 2) == 30,
                    "Forward affine map, Size or WarpOptions are incorrect");
            warpAffine(source, output.view(), shift, nearest);
            require(output.samples<double>().data() == storage && output.at<double>(2, 2) == 30,
                    "Affine view output did not reuse storage");
            warpPerspective(source, output, PerspectiveTransform::identity(), source.size());
            warpPerspective(source, output.view(), PerspectiveTransform::identity());
            require(output.at<double>(3, 2) == 70, "Perspective options output failed");
            const Image enlarged = pyrUp(source, {7, 5});
            require(enlarged.size() == Size{7, 5}, "pyrUp did not use explicit Size");
        }

        void remapOrderAndRois()
        {
            const Image source = ramp();
            Image x_parent(5, 4, PixelType::Float32), y_parent(5, 4, PixelType::Float64);
            const ImageView map_x = x_parent.view({1, 1, 2, 2});
            const ImageView map_y = y_parent.view({1, 1, 2, 2});
            for (std::size_t y = 0; y < 2; ++y)
            {
                for (std::size_t x = 0; x < 2; ++x)
                {
                    map_x.at<float>(x, y) = static_cast<float>(x + 1);
                    map_y.at<double>(x, y) = static_cast<double>(y + 1);
                }
            }
            Image output(5, 4, PixelType::Float64);
            std::fill(output.samples<double>().begin(), output.samples<double>().end(), -7);
            const ImageView destination = output.view({1, 1, 2, 2});
            remap(source, map_x, map_y, destination);
            require(output.at<double>(1, 1) == 30 && output.at<double>(2, 2) == 60 && output.at<double>(0, 1) == -7,
                    "Remap inputs/output order or strided ROI contract failed");
            Image owned;
            remap(source, map_x, map_y, owned);
            require(owned.size() == Size{2, 2} && owned.at<double>(1, 1) == 60, "Remap owner output failed");
            throws<placv::ArgumentError>(
                [&] { remap(source, map_x, map_y, destination, {.interpolation = static_cast<Interpolation>(99)}); });
            require(output.at<double>(1, 1) == 30, "Invalid WarpOptions modified remap output");
        }
    } // namespace

    void optionsTransformTests()
    {
        transforms();
        optionsAndOutputs();
        remapOrderAndRois();
    }
} // namespace test
