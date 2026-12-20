#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "test_support.h"
#if PLACV_TEST_CUDA
#include <placv/tensor.h>
#endif

namespace test
{
    namespace
    {
        template <typename Source>
        concept GaussianRequiresParameters =
            !requires(const Source& source) { placv::gaussianBlur(source); } && !requires(const Source& source) {
                placv::gaussianBlur(source, std::size_t{5});
            } && requires(const Source& source) {
                placv::gaussianBlur(source, std::size_t{5}, 1.2);
                placv::gaussianBlur(source, std::size_t{5}, 1.2, placv::BorderMode::Replicate);
            };

        template <typename Source, typename Destination>
        concept GaussianOutputRequiresParameters = !requires(const Source& source, Destination& destination) {
            placv::gaussianBlur(source, destination);
        } && !requires(const Source& source, Destination& destination) {
            placv::gaussianBlur(source, destination, std::size_t{5});
        } && requires(const Source& source, Destination& destination) {
            placv::gaussianBlur(source, destination, std::size_t{5}, 1.2);
            placv::gaussianBlur(source, destination, std::size_t{5}, 1.2, placv::BorderMode::Replicate);
        };

        static_assert(GaussianRequiresParameters<placv::Image>);
        static_assert(GaussianRequiresParameters<placv::ImageView>);
        static_assert(GaussianRequiresParameters<placv::ConstImageView>);
        static_assert(GaussianRequiresParameters<placv::GpuImage>);
        static_assert(GaussianOutputRequiresParameters<placv::Image, placv::Image>);
        static_assert(GaussianOutputRequiresParameters<placv::ConstImageView, placv::ImageView>);
        static_assert(GaussianOutputRequiresParameters<placv::GpuImage, placv::GpuImage>);
    } // namespace

#if PLACV_TEST_CUDA
    namespace
    {
        using namespace placv;
        template <typename T> void compare(const Image& expected, const Image& actual, double tolerance = 0)
        {
            require(expected.info() == actual.info(), "GPU output layout differs from CPU");
            const std::span<const T> left = expected.samples<T>(), right = actual.samples<T>();
            for (std::size_t i = 0; i < left.size(); ++i)
            {
                const double a = static_cast<double>(left[i]), b = static_cast<double>(right[i]);
                require((std::isnan(a) && std::isnan(b)) || a == b ||
                            (std::isfinite(a) && std::isfinite(b) &&
                             std::abs(a - b) <= tolerance * std::max(1.0, std::abs(a))),
                        "GPU result differs from CPU beyond operation/type tolerance");
            }
        }
        template <typename T> void transferReuse()
        {
            Image parent(6, 5, pixelTypeOf<T>(), 2);
            const ImageView source = parent.view({1, 1, 3, 2});
            GpuImage device;
            Image restored;
            for (unsigned iteration = 0; iteration < 3; ++iteration)
            {
                for (std::size_t y = 0; y < source.height(); ++y)
                {
                    const std::span<T> row = source.row<T>(y);
                    for (std::size_t i = 0; i < row.size(); ++i)
                    {
                        row[i] = static_cast<T>(iteration * 20 + i + y);
                    }
                }
                upload(source, device);
                const std::byte* pointer = restored.empty() ? nullptr : restored.bytes().data();
                download(device, restored);
                compare<T>(convertTo(source, pixelTypeOf<T>()), restored);
                require(!pointer || restored.bytes().data() == pointer, "download replaced matching CPU storage");
            }
            const Image saved = restored.clone();
            throws<placv::DeviceError>([&] { upload(source, device, GpuContext{INT32_MAX}); });
            compare<T>(saved, download(device));
            GpuImage empty;
            throws<placv::ArgumentError>([&] { download(empty, restored); });
            compare<T>(saved, restored);
            Image different(1, 2, pixelTypeOf<T>());
            upload(different, device);
            download(device, restored);
            require(restored.size() == Size{1, 2} && restored.bands() == 1, "Transfer layout replacement failed");
        }

        template <typename T> void residentWorkflow()
        {
            Image parent(19, 13, pixelTypeOf<T>(), 2);
            const ImageView source = parent.view({2, 1, 13, 9});
            for (std::size_t y = 0; y < source.height(); ++y)
            {
                const std::span<T> row = source.row<T>(y);
                for (std::size_t i = 0; i < row.size(); ++i)
                {
                    const int value = static_cast<int>((i * 7 + y * 19) % 101);
                    row[i] = static_cast<T>(std::is_signed_v<T> ? value - 50 : value);
                }
            }
            GpuImage device = upload(source);
            require(device.info() == source.info() && device.deviceIndex() == 0, "Upload lost logical image layout");
            const Image cpu = convertTo(source, pixelTypeOf<T>());
            const Image restored = download(device);
            compare<T>(cpu, restored);
            const double tolerance = std::is_same_v<T, float> ? 2e-6 : (std::is_same_v<T, double> ? 2e-13 : 0);
            GpuImage scratch;
            for (const BorderMode border : {BorderMode::Replicate, BorderMode::Reflect101})
            {
                const Image mean = meanBlur(source, 3, border);
                meanBlur(device, scratch, 3, border);
                compare<T>(mean, download(scratch), tolerance);
                const Image gaussian = gaussianBlur(source, 5, 1.2, border);
                gaussianBlur(device, scratch, 5, 1.2, border);
                compare<T>(gaussian, download(scratch), tolerance);
                const Image down = pyrDown(source, border);
                pyrDown(device, scratch, border);
                compare<T>(down, download(scratch), tolerance);
            }
            for (const Interpolation interpolation : {Interpolation::Nearest, Interpolation::Linear})
            {
                const Image resized = resize(source, {17, 7}, interpolation);
                resize(device, scratch, {17, 7}, interpolation);
                compare<T>(resized, download(scratch), tolerance);
            }
            for (const ThresholdMode mode : {ThresholdMode::Binary,
                                             ThresholdMode::BinaryInverse,
                                             ThresholdMode::Truncate,
                                             ThresholdMode::ToZero,
                                             ThresholdMode::ToZeroInverse})
            {
                const Image binary = threshold(source, 43.5, 91.5, mode);
                threshold(device, scratch, 43.5, 91.5, mode);
                compare<T>(binary, download(scratch));
            }
            for (const PixelType output_type : {PixelType::Int8,
                                                PixelType::UInt8,
                                                PixelType::UInt16,
                                                PixelType::Int16,
                                                PixelType::Int32,
                                                PixelType::UInt32,
                                                PixelType::Float32,
                                                PixelType::Float64})
            {
                const Image converted = convertTo(source, output_type, 1.25, -40.5);
                convertTo(device, scratch, output_type, 1.25, -40.5);
                const Image result = download(scratch);
                require(std::equal(converted.bytes().begin(), converted.bytes().end(), result.bytes().begin()),
                        "GPU type conversion saturation/rounding differs from CPU");
            }
            const AffineTransform affine{1, .1, -.7, -.05, 1, .4};
            const PerspectiveTransform perspective{1, .1, -.7, -.05, 1, .4, .01, -.002, 1};
            Image map_x(7, 6, PixelType::Float32), map_y(7, 6, PixelType::Float64);
            for (std::size_t y = 0; y < 6; ++y)
            {
                for (std::size_t x = 0; x < 7; ++x)
                {
                    map_x.at<float>(x, y) = static_cast<float>(x) * 2.2f - .25f;
                    map_y.at<double>(x, y) = static_cast<double>(y) * 1.7 - .5;
                }
            }
            map_x.at<float>(0, 0) = std::numeric_limits<float>::quiet_NaN();
            const GpuImage dx = upload(map_x), dy = upload(map_y);
            for (const BorderMode border : {BorderMode::Constant, BorderMode::Replicate, BorderMode::Reflect101})
            {
                const Image remapped =
                    remap(source,
                          map_x,
                          map_y,
                          {.interpolation = Interpolation::Linear, .border = border, .borderValue = 17});
                const GpuImage remapped_gpu = remap(
                    device, dx, dy, {.interpolation = Interpolation::Linear, .border = border, .borderValue = 17});
                compare<T>(remapped, download(remapped_gpu), tolerance);
                const Image warped =
                    warpAffine(source,
                               affine,
                               {11, 10},
                               {.interpolation = Interpolation::Linear, .border = border, .borderValue = 17});
                const GpuImage warped_gpu =
                    warpAffine(device,
                               affine,
                               {11, 10},
                               {.interpolation = Interpolation::Linear, .border = border, .borderValue = 17});
                compare<T>(warped, download(warped_gpu), tolerance);
                const Image projected =
                    warpPerspective(source,
                                    perspective,
                                    {11, 10},
                                    {.interpolation = Interpolation::Nearest, .border = border, .borderValue = 17});
                const GpuImage projected_gpu =
                    warpPerspective(device,
                                    perspective,
                                    {11, 10},
                                    {.interpolation = Interpolation::Nearest, .border = border, .borderValue = 17});
                compare<T>(projected, download(projected_gpu), tolerance);
            }
            const std::vector<Image> pyramid = buildGaussianPyramid(source, 9);
            const std::vector<GpuImage> device_pyramid = buildGaussianPyramid(device, 9);
            require(pyramid.size() == device_pyramid.size(), "GPU pyramid levels differ from CPU");
            for (std::size_t i = 0; i < pyramid.size(); ++i)
            {
                compare<T>(pyramid[i], download(device_pyramid[i]), tolerance);
            }
            const Image saved = download(scratch);
            throws<placv::ArgumentError>([&]() -> void { resize(device, scratch, {0, 1}); });
            const Image after = download(scratch);
            require(std::equal(saved.bytes().begin(), saved.bytes().end(), after.bytes().begin()),
                    "GPU invalid parameters changed destination");
            throws<placv::ArgumentError>([&]() -> void { meanBlur(device, device); });
            throws<placv::ArgumentError>([&]() -> void { static_cast<void>(meanBlur(device, 2)); });
        }
        void sharedGrayImage()
        {
            GpuImage empty;
            throws<ArgumentError>([&] { static_cast<void>(shareGrayTensor(empty)); });
            Image rgb(7, 5, pixelTypeOf<float>(), 3);
            auto color = upload(rgb);
            throws<ArgumentError>([&] { static_cast<void>(shareGrayTensor(color)); });
            Image bytes(7, 5, pixelTypeOf<std::uint8_t>());
            auto integer = upload(bytes);
            throws<ArgumentError>([&] { static_cast<void>(shareGrayTensor(integer)); });

            plamatrix::Tensor retained;
            {
                Image source(7, 5, pixelTypeOf<float>());
                auto values = source.samples<float>();
                std::fill(values.begin(), values.end(), 0.25F);
                auto gpuImage = upload(source);
                retained = shareGrayTensor(gpuImage);
                require(retained.is_cuda() && retained.device().index() == gpuImage.deviceIndex() &&
                            retained.dtype() == plamatrix::kFloat32 && retained.dim() == 2 &&
                            retained.size(0) == 5 && retained.size(1) == 7 &&
                            retained.stride(0) == 7 && retained.stride(1) == 1,
                        "Unexpected shared Tensor layout or device");
                std::fill(values.begin(), values.end(), 0.75F);
                upload(source, gpuImage);
                require(retained.data_ptr<float>() == shareGrayTensor(gpuImage).data_ptr<float>(),
                        "Uploading a matching layout must preserve the shared allocation");
                require(retained.select(0, 4).select(0, 6).item<float>() == 0.75F, "Tensor lost reused pixels");
                retained.select(0, 2).fill_(0.125);
                const auto result = download(gpuImage);
                require(result.samples<float>()[14] == 0.125F, "Tensor write did not reach GpuImage");
            }
            require(retained.select(0, 2).select(0, 0).item<float>() == 0.125F, "Tensor lost its owner");
        }

        void transferExtremes()
        {
            Image u32(3, 1, PixelType::UInt32);
            u32.at<std::uint32_t>(0, 0) = UINT32_MAX;
            u32.at<std::uint32_t>(1, 0) = 2147483648U;
            const GpuImage du32 = upload(u32);
            compare<std::uint32_t>(u32, download(du32));
            Image f64(5, 1, PixelType::Float64);
            const std::array<double, 5> values{-0.0,
                                               std::numeric_limits<double>::quiet_NaN(),
                                               std::numeric_limits<double>::infinity(),
                                               -std::numeric_limits<double>::infinity(),
                                               1e300};
            std::copy(values.begin(), values.end(), f64.samples<double>().begin());
            GpuImage df64 = upload(f64);
            const GpuImage copy = convertTo(df64, PixelType::Float64);
            const Image restored = download(copy);
            require(std::equal(f64.bytes().begin(), f64.bytes().end(), restored.bytes().begin()),
                    "GPU identity transfer/copy changed IEEE-754 sample bits");
            const Image converted = convertTo(f64, PixelType::Int32);
            const GpuImage integers = convertTo(df64, PixelType::Int32);
            compare<std::int32_t>(converted, download(integers));
            const Image limited = convertTo(f64, PixelType::Float32);
            const GpuImage limited_gpu = convertTo(df64, PixelType::Float32);
            compare<float>(limited, download(limited_gpu));
            const Image binary = threshold(f64, 0, 91.5);
            const GpuImage binary_gpu = threshold(df64, 0, 91.5);
            compare<double>(binary, download(binary_gpu));
            // An underflowed zero coefficient must not import a neighbouring NaN/Inf.
            const Image narrow = gaussianBlur(f64, 3, 1e-200);
            const GpuImage narrow_gpu = gaussianBlur(df64, 3, 1e-200);
            compare<double>(narrow, download(narrow_gpu));
            const Image interpolated = resize(f64, {9, 1});
            const GpuImage interpolated_gpu = resize(df64, {9, 1});
            compare<double>(interpolated, download(interpolated_gpu), 2e-13);
            GpuImage moved = std::move(df64);
            require(df64.empty() && !moved.empty(), "GpuImage move did not empty its source");
        }
    } // namespace
#endif
    void gpuTests()
    {
        using namespace placv;
        GpuImage empty;
        require(empty.empty() && empty.deviceIndex() == -1 && empty.width() == 0, "Invalid empty GpuImage");
        require(!gpuAvailable(-1) && !gpuAvailable(INT32_MAX), "Invalid device reported available");
#if PLACV_TEST_CUDA
        require(gpuAvailable(), "CUDA test build requires an available Float64-capable GPU; no CPU fallback");
        transferReuse<std::uint8_t>();
        transferReuse<std::int8_t>();
        transferReuse<std::uint16_t>();
        transferReuse<std::int16_t>();
        transferReuse<std::uint32_t>();
        transferReuse<std::int32_t>();
        transferReuse<float>();
        transferReuse<double>();
        residentWorkflow<std::uint8_t>();
        residentWorkflow<std::int8_t>();
        residentWorkflow<std::uint16_t>();
        residentWorkflow<std::int16_t>();
        residentWorkflow<std::uint32_t>();
        residentWorkflow<std::int32_t>();
        residentWorkflow<float>();
        residentWorkflow<double>();
        sharedGrayImage();
        transferExtremes();
        Image source(1, 1);
        throws<placv::DeviceError>([&]() -> void { static_cast<void>(upload(source, GpuContext{INT32_MAX})); });
#else
        require(!gpuAvailable(), "CPU build unexpectedly reports CUDA available");
        Image source(1, 1);
        throws<placv::DeviceError>([&]() -> void { static_cast<void>(upload(source)); });
        throws<placv::DeviceError>([&] { upload(source, empty); });
        throws<placv::DeviceError>([&] { download(empty, source); });
        throws<placv::DeviceError>([&]() -> void { static_cast<void>(meanBlur(empty)); });
#endif
    }
} // namespace test
