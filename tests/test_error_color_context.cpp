#include <cmath>
#include <functional>
#include <limits>
#include <type_traits>

#include "test_support.h"

namespace test
{
    namespace
    {
        using namespace placv;

        template <typename Function> void category(ErrorCategory expected, Function function)
        {
            try
            {
                function();
            }
            catch (const Error& error)
            {
                require(error.category() == expected && std::string(error.what()).size() != 0,
                        "Common Error catch lost category or diagnostic");
                return;
            }
            require(false, "Expected a library Error");
        }

        void errors(const std::filesystem::path& root)
        {
            static_assert(std::is_base_of_v<Error, ArgumentError> && std::is_base_of_v<Error, RangeError> &&
                          std::is_base_of_v<Error, ResourceError> && std::is_base_of_v<Error, StateError> &&
                          std::is_base_of_v<Error, ComputationError> && std::is_base_of_v<Error, DeviceError> &&
                          std::is_base_of_v<IoError, ImageReadError> && std::is_base_of_v<IoError, ImageWriteError>);
            category(ErrorCategory::Argument, [] { Image invalid(0, 1); });
            Image image(1, 1);
            category(ErrorCategory::Range, [&] { static_cast<void>(image.at<std::uint8_t>(2, 0)); });
            category(ErrorCategory::Resource, [] { Image too_large(SIZE_MAX, 2); });
            Image nonfinite(1, 1, PixelType::Float64);
            nonfinite.at<double>(0, 0) = std::numeric_limits<double>::quiet_NaN();
            category(ErrorCategory::Computation, [&] { statistics(nonfinite, {.ignoreNonFinite = false}); });
            const std::filesystem::path missing = root / "missing.pgm";
            category(ErrorCategory::Io, [&] { readImage(missing); });
            try
            {
                readImage(missing);
            }
            catch (const IoError& error)
            {
                require(error.path() == missing && error.code() == IoErrorCode::OpenFailed,
                        "Shared IoError must retain path and code");
            }
            const std::vector<std::uint8_t> bytes{'P', '5', '\n', '1', ' ', '1', '\n', '2', '5', '5', '\n'};
            const std::filesystem::path truncated = save(root, "short.pgm", bytes);
            readError(truncated, IoErrorCode::TruncatedData);
            const std::filesystem::path valid = root / "valid.pgm";
            writeImage(valid, image);
            ImageReader reader(valid);
            ImageReader moved(std::move(reader));
            category(ErrorCategory::State, [&] { static_cast<void>(reader.info()); });
            try
            {
                writeImage(root / "missing-directory" / "out.pgm", image);
                require(false, "Write open failure was not reported");
            }
            catch (const IoError& error)
            {
                require(error.code() == IoErrorCode::OpenFailed, "Writer must use the shared IO code set");
            }
        }

        template <typename T> void colorLabels()
        {
            Image gray({3, 2, 1, pixelTypeOf<T>(), ColorModel::Gray});
            Image unspecified({3, 2, 1, pixelTypeOf<T>(), ColorModel::Unspecified});
            std::fill(gray.samples<T>().begin(), gray.samples<T>().end(), T{6});
            std::fill(unspecified.samples<T>().begin(), unspecified.samples<T>().end(), T{2});
            Image difference = absdiff(gray, unspecified);
            require(difference.at<T>(0, 0) == T{4} && difference.info().colorModel == ColorModel::Gray,
                    "Arithmetic must accept different color labels and retain the left label");
            require(absdiff(unspecified, gray).info().colorModel == ColorModel::Unspecified,
                    "Binary output label must come from its first input");
            Image destination({3, 2, 1, pixelTypeOf<T>(), ColorModel::Unspecified});
            absdiff(gray, unspecified, destination.view());
            require(destination.at<T>(1, 1) == T{4} && destination.info().colorModel == ColorModel::Unspecified,
                    "Pixel-only view outputs must retain the caller's label");
            addWeighted(gray, unspecified, destination.view(), {.alpha = 2, .beta = 1});
            require(destination.at<T>(1, 1) == T{14}, "Weighted arithmetic rejected differing labels");
            if constexpr (std::is_integral_v<T>)
            {
                require(bitwiseAnd(gray, unspecified).at<T>(0, 0) == T{2}, "Bitwise matching used color labels");
            }
            else
            {
                require(std::abs(magnitude(gray, unspecified).template at<T>(0, 0) - std::sqrt(T{40})) < .00001,
                        "Magnitude matching used color labels");
            }
        }

        void context()
        {
            Image image(4, 4, PixelType::Float32);
            std::fill(image.samples<float>().begin(), image.samples<float>().end(), 7.0F);
            const GpuContext explicit_device{0};
#if PLACV_TEST_CUDA
            require(gpuAvailable(), "CUDA test requires an available GPU");
            GpuImage source = upload(image, explicit_device);
            GpuImage output;
            Image cpu;
            upload(image, output, explicit_device);
            download(source, cpu, explicit_device);
            require(cpu.at<float>(0, 0) == 7, "Context transfer failed");
            convertTo(source, output, PixelType::Float32, 2, 0, explicit_device);
            require(download(output, explicit_device).at<float>(0, 0) == 14, "Context conversion failed");
            threshold(source, output, 6, 255, ThresholdMode::Binary, explicit_device);
            meanBlur(source, output, 3, BorderMode::Reflect101, explicit_device);
            gaussianBlur(source, output, 3, 1, BorderMode::Reflect101, explicit_device);
            resize(source, output, {4, 4}, Interpolation::Linear, explicit_device);
            pyrDown(source, output, BorderMode::Reflect101, explicit_device);
            require(buildGaussianPyramid(source, 2, BorderMode::Reflect101, explicit_device).size() == 2,
                    "Context pyramid failed");
            const GpuImage map = upload(image);
            const GpuImage mapped = remap(source, map, map, {}, explicit_device);
            const GpuImage affine = warpAffine(source, {}, {4, 4}, {}, explicit_device);
            const GpuImage perspective = warpPerspective(source, {}, {4, 4}, {}, explicit_device);
            require(download(affine).at<float>(0, 0) == 7 && download(perspective).at<float>(0, 0) == 7 &&
                        mapped.width() == 4,
                    "Context geometry failed");
            const GpuContext wrong{1};
            const std::vector<std::function<void()>> rejected{
                [&] { download(source, cpu, wrong); },
                [&] { convertTo(source, output, PixelType::UInt8, 1, 0, wrong); },
                [&] { threshold(source, output, 6, 255, ThresholdMode::Binary, wrong); },
                [&] { meanBlur(source, output, 3, BorderMode::Reflect101, wrong); },
                [&] { gaussianBlur(source, output, 3, 1, BorderMode::Reflect101, wrong); },
                [&] { resize(source, output, {4, 4}, Interpolation::Linear, wrong); },
                [&] { pyrDown(source, output, BorderMode::Reflect101, wrong); },
                [&] { buildGaussianPyramid(source, 2, BorderMode::Reflect101, wrong); },
                [&] { remap(source, map, map, {}, wrong); },
                [&] { warpAffine(source, {}, {4, 4}, {}, wrong); },
                [&] { warpPerspective(source, {}, {4, 4}, {}, wrong); }};
            for (const std::function<void()>& operation : rejected)
            {
                category(ErrorCategory::Device, operation);
            }
            require(cpu.at<float>(0, 0) == 7 && download(output).at<float>(0, 0) == 7,
                    "Context validation must happen before destination writes");
            throws<ArgumentError>([&] { upload(image, GpuContext{-1}); });
            throws<ArgumentError>([&] { download(source, GpuContext{-1}); });
#else
            GpuImage source, output;
            const std::vector<std::function<void()>> rejected{
                [&] { upload(image, output, explicit_device); },
                [&] { download(source, image, explicit_device); },
                [&] { convertTo(source, output, PixelType::UInt8, 1, 0, explicit_device); },
                [&] { threshold(source, output, 6, 255, ThresholdMode::Binary, explicit_device); },
                [&] { meanBlur(source, output, 3, BorderMode::Reflect101, explicit_device); },
                [&] { gaussianBlur(source, output, 3, 1, BorderMode::Reflect101, explicit_device); },
                [&] { resize(source, output, {4, 4}, Interpolation::Linear, explicit_device); },
                [&] { pyrDown(source, output, BorderMode::Reflect101, explicit_device); },
                [&] { buildGaussianPyramid(source, 2, BorderMode::Reflect101, explicit_device); },
                [&] { remap(source, source, source, {}, explicit_device); },
                [&] { warpAffine(source, {}, {4, 4}, {}, explicit_device); },
                [&] { warpPerspective(source, {}, {4, 4}, {}, explicit_device); }};
            for (const std::function<void()>& operation : rejected)
            {
                category(ErrorCategory::Device, operation);
            }
#endif
        }
    } // namespace

    void errorColorContextTests(const std::filesystem::path& root)
    {
        errors(root);
        colorLabels<std::uint8_t>();
        colorLabels<std::int8_t>();
        colorLabels<std::uint16_t>();
        colorLabels<std::int16_t>();
        colorLabels<std::uint32_t>();
        colorLabels<std::int32_t>();
        colorLabels<float>();
        colorLabels<double>();
        context();
    }
} // namespace test
