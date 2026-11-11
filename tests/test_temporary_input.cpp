#include <algorithm>
#include <concepts>
#include <source_location>
#include <type_traits>
#include <utility>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;
        template <typename T>
        concept CanStoreView = requires(T&& image) { ConstImageView(std::forward<T>(image)); };
        template <typename T>
        concept CanBorrowView = requires(T&& image) { std::forward<T>(image).view(); };
        template <typename T>
        concept CanBorrowRow = requires(T&& image) { std::forward<T>(image).template row<float>(0); };
        template <typename T>
        concept CanSmooth = requires(T&& image) {
            { gaussianBlur(std::forward<T>(image), 5, 1.2) } -> std::same_as<Image>;
        };
        template <typename T>
        concept CanSmoothTo =
            requires(T&& image, Image& output) { gaussianBlur(std::forward<T>(image), output, 5, 1.2); };
        static_assert(CanStoreView<Image&> && CanStoreView<const Image&>);
        static_assert(!CanStoreView<Image> && !CanStoreView<const Image>);
        static_assert(!std::is_convertible_v<Image&&, ConstImageView> &&
                      !std::is_convertible_v<const Image&&, ConstImageView>);
        static_assert(!CanBorrowView<Image> && !CanBorrowView<const Image> && !CanBorrowRow<Image>);
        static_assert(CanSmooth<Image&> && CanSmooth<const Image&> && CanSmooth<Image> && CanSmooth<const Image>);
        static_assert(CanSmoothTo<Image&> && !CanSmoothTo<Image>);

        void same(const Image& expected,
                  const Image& actual,
                  const std::source_location location = std::source_location::current())
        {
            require(expected.info() == actual.info() &&
                        std::equal(expected.bytes().begin(), expected.bytes().end(), actual.bytes().begin()),
                    (std::string("Temporary input changed pixels/layout at line ") + std::to_string(location.line()))
                        .c_str());
        }
        template <typename T> void singleInput()
        {
            Image source(7, 5, pixelTypeOf<T>());
            for (std::size_t i = 0; i < source.samples<T>().size(); ++i)
            {
                source.samples<T>()[i] = static_cast<T>(i * 3);
            }
            same(convertTo(source, PixelType::Float32), convertTo(source.clone(), PixelType::Float32));
            same(meanBlur(source), meanBlur(source.clone()));
            same(medianBlur(source), medianBlur(source.clone()));
            same(gaussianBlur(source, 5, 1.2), gaussianBlur(source.clone(), 5, 1.2));
            same(sobel(source, 1, 0), sobel(source.clone(), 1, 0));
            same(threshold(source, 30), threshold(source.clone(), 30));
            same(normalizeMinMax(source, 0, 255, PixelType::UInt8),
                 normalizeMinMax(source.clone(), 0, 255, PixelType::UInt8));
            same(resize(source, {3, 4}), resize(source.clone(), {3, 4}));
            same(flip(source, FlipAxis::Both), flip(source.clone(), FlipAxis::Both));
            same(erode(source), erode(source.clone()));
            same(dilate(source), dilate(source.clone()));
            same(morphology(source, MorphOperation::Gradient), morphology(source.clone(), MorphOperation::Gradient));
            same(pyrDown(source), pyrDown(source.clone()));
            same(pyrUp(source), pyrUp(source.clone()));
            const AffineTransform affine{1, 0, 1, 0, 1, -1};
            const PerspectiveTransform perspective{1, 0, 1, 0, 1, -1, .01, 0, 1};
            same(warpAffine(source, affine, {6, 4}), warpAffine(source.clone(), affine, {6, 4}));
            same(warpPerspective(source, perspective, {6, 4}), warpPerspective(source.clone(), perspective, {6, 4}));
            const std::array<double, 1> lower{5}, upper{80};
            same(inRange(source, lower, upper), inRange(source.clone(), lower, upper));
            const std::vector<Image> split_bands = split(source.clone());
            same(split(source).at(0), split_bands.at(0));
            const std::vector<Image> levels = buildGaussianPyramid(source, 3);
            const std::vector<Image> temporary_levels = buildGaussianPyramid(source.clone(), 3);
            require(levels.size() == temporary_levels.size(), "Temporary pyramid changed level count");
            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                same(levels[i], temporary_levels[i]);
            }
            require(statistics(source.clone()).at(0).mean == statistics(source).at(0).mean &&
                        minMax(source.clone()).at(0).maximum == minMax(source).at(0).maximum &&
                        countNonZero(source.clone()) == countNonZero(source),
                    "Temporary statistics changed results");
            const std::byte* address = source.bytes().data();
            const Image reference = source.clone();
            const Image& const_source = source;
            same(meanBlur(source), meanBlur(std::move(const_source)));
            same(meanBlur(source), meanBlur(std::move(source)));
            require(source.bytes().data() == address, "Rvalue input unexpectedly moved/consumed its storage");
            same(reference, source);
            throws<placv::ArgumentError>([&]() -> void { static_cast<void>(gaussianBlur(source.clone(), 2, 1)); });
        }
        void histogramAndColor()
        {
            Image source(7, 5, PixelType::UInt16);
            for (std::size_t i = 0; i < source.samples<std::uint16_t>().size(); ++i)
            {
                source.samples<std::uint16_t>()[i] = static_cast<std::uint16_t>(i * 1000);
            }
            same(thresholdOtsu(source), thresholdOtsu(source.clone()));
            require(otsuThreshold(source) == otsuThreshold(source.clone()), "Temporary Otsu cutoff changed");
            same(adaptiveThreshold(source), adaptiveThreshold(source.clone()));
            same(equalizeHist(source), equalizeHist(source.clone()));
            same(clahe(source), clahe(source.clone()));
            same(bitwiseNot(source), bitwiseNot(source.clone()));
            same(cvtColor(source, ColorConversion::GrayToRGB), cvtColor(source.clone(), ColorConversion::GrayToRGB));
        }
        void multipleInputs()
        {
            Image left(7, 5, PixelType::Float64), right(left.info());
            for (std::size_t i = 0; i < left.samples<double>().size(); ++i)
            {
                left.samples<double>()[i] = static_cast<double>(i);
                right.samples<double>()[i] = 100 - static_cast<double>(i);
            }
            const Image difference = absdiff(left, right);
            same(difference, absdiff(left.clone(), right));
            same(difference, absdiff(left, right.clone()));
            same(difference, absdiff(left.clone(), right.clone()));
            same(difference, absdiff(left.view(), right.clone()));
            same(difference, absdiff(left.clone(), right.view()));
            const Image& const_left = left;
            same(difference, absdiff(std::move(const_left), right.clone()));
            same(magnitude(left, right), magnitude(left.clone(), right.clone()));
            same(addWeighted(left, right, {.alpha = .25, .beta = .75, .gamma = 2}),
                 addWeighted(left.clone(), right.clone(), {.alpha = .25, .beta = .75, .gamma = 2}));
            const Image a = convertTo(left, PixelType::UInt16), b = convertTo(right, PixelType::UInt16);
            same(bitwiseAnd(a, b), bitwiseAnd(a.clone(), b));
            same(bitwiseOr(a, b), bitwiseOr(a, b.clone()));
            same(bitwiseXor(a, b), bitwiseXor(a.clone(), b.clone()));
            Image map_x(4, 3, PixelType::Float32), map_y(4, 3, PixelType::Float64);
            for (std::size_t y = 0; y < 3; ++y)
            {
                for (std::size_t x = 0; x < 4; ++x)
                {
                    map_x.at<float>(x, y) = static_cast<float>(x) + .25f;
                    map_y.at<double>(x, y) = static_cast<double>(y) + .5;
                }
            }
            const Image remapped = remap(left, map_x, map_y);
            same(remapped, remap(left.clone(), map_x, map_y));
            same(remapped, remap(left, map_x.clone(), map_y));
            same(remapped, remap(left, map_x, map_y.clone()));
            same(remapped, remap(left.clone(), map_x.clone(), map_y));
            same(remapped, remap(left.clone(), map_x, map_y.clone()));
            same(remapped, remap(left, map_x.clone(), map_y.clone()));
            same(remapped, remap(left.clone(), map_x.clone(), map_y.clone()));
            same(remapped, remap(left.view(), map_x.clone(), map_y.view()));
        }
        void fileChain(const std::filesystem::path& root)
        {
            Image source(7, 5, PixelType::UInt16);
            for (std::size_t i = 0; i < source.samples<std::uint16_t>().size(); ++i)
            {
                source.samples<std::uint16_t>()[i] = static_cast<std::uint16_t>(i * 1000);
            }
            const std::filesystem::path path = root / "input.tif";
            writeImage(path, source);
            const Image loaded = readImage(path);
            same(gaussianBlur(loaded, 5, 1.2), gaussianBlur(readImage(path), 5, 1.2));
            const Image converted = convertTo(loaded, PixelType::Float32);
            const Image smoothed = gaussianBlur(converted, 5, 1.2);
            const Image gradient = sobel(smoothed, 1, 0);
            const Image expected = normalizeMinMax(gradient, 0, 255, PixelType::UInt8);
            const Image result =
                normalizeMinMax(sobel(gaussianBlur(convertTo(readImage(path), PixelType::Float32), 5, 1.2), 1, 0),
                                0,
                                255,
                                PixelType::UInt8);
            same(expected, result);
            writeImage(root / "output.png", threshold(meanBlur(readImage(path)), 10000));
            require(countNonZero(readImage(root / "output.png")) > 0, "Nested read/process/write/count failed");
#if PLACV_TEST_CUDA
            const GpuImage device = upload(meanBlur(readImage(path)));
            same(meanBlur(loaded), download(device));
#endif
        }
    } // namespace
    void temporaryInputTests(const std::filesystem::path& root)
    {
        singleInput<std::uint8_t>();
        singleInput<std::int8_t>();
        singleInput<std::uint16_t>();
        singleInput<std::int16_t>();
        singleInput<std::uint32_t>();
        singleInput<std::int32_t>();
        singleInput<float>();
        singleInput<double>();
        histogramAndColor();
        multipleInputs();
        fileChain(root);
    }
} // namespace test
