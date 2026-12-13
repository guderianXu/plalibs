#include <cmath>
#include <algorithm>
#include <climits>

#include "runtime.h"
#include "../imgproc/geometry_math.h"

namespace placv
{
    namespace
    {
        void finite(double value)
        {
            if (!std::isfinite(value))
            {
                throw ArgumentError("GPU parameter must be finite");
            }
        }
        void borderFilter(BorderMode border)
        {
            if (border != BorderMode::Replicate && border != BorderMode::Reflect101)
            {
                throw ArgumentError("GPU filter requires Replicate or Reflect101 border");
            }
        }
        void kernelSize(std::size_t size)
        {
            if (size == 0 || size % 2 == 0 || size > INT_MAX)
            {
                throw ArgumentError("GPU kernel must be positive, odd and fit int32");
            }
        }
        void filter(const GpuImage& source,
                    GpuImage& destination,
                    const std::vector<double>& weights,
                    BorderMode border,
                    bool downsample)
        {
            const detail::GpuStorage& storage = detail::GpuAccess::get(source);
            borderFilter(border);
            ImageInfo info = storage.info;
            if (downsample)
            {
                info.width = (info.width + 1) / 2;
                info.height = (info.height + 1) / 2;
            }
            // Allocate all workspaces before writing a reusable user destination.
            ImageInfo scratch_info = storage.info;
            scratch_info.pixelType = PixelType::Float64;
            GpuImage scratch = gpu::allocate(scratch_info, storage.device);
            gpu::pm::Tensor coefficients;
            gpu::onDevice(storage.device,
                          [&]() -> void
                          {
                              gpu::pm::Tensor host = gpu::pm::empty(
                                  {static_cast<gpu::pm::Index>(weights.size())},
                                  gpu::pm::TensorOptions().dtype(gpu::pm::kFloat64).device(gpu::pm::kCPU));
                              std::copy(weights.begin(), weights.end(), host.data_ptr<double>());
                              coefficients = host.cuda(storage.device);
                          });
            gpu::output(source,
                        destination,
                        info,
                        [&](GpuImage& output) -> void
                        {
                            gpu::launchFilter(gpu::view(source),
                                              gpu::view(output),
                                              gpu::view(scratch),
                                              coefficients.data_ptr<double>(),
                                              weights.size(),
                                              border,
                                              downsample);
                        });
        }
    } // namespace
    void convertTo(const GpuImage& source,
                   GpuImage& destination,
                   PixelType type,
                   double scale,
                   double offset,
                   const GpuContext& context)
    {
        gpu::validateContext(source, context);
        finite(scale);
        finite(offset);
        ImageInfo info = detail::GpuAccess::get(source).info;
        info.pixelType = type;
        gpu::output(source,
                    destination,
                    info,
                    [&](GpuImage& output) -> void
                    { gpu::launchPoint(gpu::view(source), gpu::view(output), 0, scale, offset); });
    }
    GpuImage convertTo(const GpuImage& source, PixelType type, double scale, double offset, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        convertTo(source, result, type, scale, offset, context);
        return result;
    }
    void threshold(const GpuImage& source,
                   GpuImage& destination,
                   double value,
                   double maximum,
                   ThresholdMode mode,
                   const GpuContext& context)
    {
        gpu::validateContext(source, context);
        finite(value);
        finite(maximum);
        if (mode < ThresholdMode::Binary || mode > ThresholdMode::ToZeroInverse)
        {
            throw ArgumentError("Unknown GPU threshold mode");
        }
        gpu::output(source,
                    destination,
                    detail::GpuAccess::get(source).info,
                    [&](GpuImage& output) -> void
                    { gpu::launchPoint(gpu::view(source), gpu::view(output), 1, value, maximum, mode); });
    }
    GpuImage
    threshold(const GpuImage& source, double value, double maximum, ThresholdMode mode, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        threshold(source, result, value, maximum, mode, context);
        return result;
    }
    void meanBlur(const GpuImage& source,
                  GpuImage& destination,
                  std::size_t kernel_size,
                  BorderMode border,
                  const GpuContext& context)
    {
        gpu::validateContext(source, context);
        kernelSize(kernel_size);
        filter(source,
               destination,
               std::vector<double>(kernel_size, 1.0 / static_cast<double>(kernel_size)),
               border,
               false);
    }
    GpuImage meanBlur(const GpuImage& source, std::size_t kernel_size, BorderMode border, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        meanBlur(source, result, kernel_size, border, context);
        return result;
    }
    void gaussianBlur(const GpuImage& source,
                      GpuImage& destination,
                      std::size_t kernel_size,
                      double sigma,
                      BorderMode border,
                      const GpuContext& context)
    {
        gpu::validateContext(source, context);
        kernelSize(kernel_size);
        finite(sigma);
        if (sigma <= 0)
        {
            throw ArgumentError("GPU Gaussian sigma must be positive");
        }
        std::vector<double> weights(kernel_size);
        double total = 0;
        for (std::size_t i = 0; i < kernel_size; ++i)
        {
            const double x = static_cast<double>(i) - static_cast<double>(kernel_size / 2);
            const double ratio = x / sigma;
            weights[i] = std::exp(-.5 * ratio * ratio);
            total += weights[i];
        }
        for (double& value : weights)
        {
            value /= total;
        }
        filter(source, destination, weights, border, false);
    }
    GpuImage gaussianBlur(
        const GpuImage& source, std::size_t kernel_size, double sigma, BorderMode border, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        gaussianBlur(source, result, kernel_size, sigma, border, context);
        return result;
    }
    void resize(const GpuImage& source,
                GpuImage& destination,
                Size size,
                Interpolation interpolation,
                const GpuContext& context)
    {
        gpu::validateContext(source, context);
        detail::validateWarp(interpolation, BorderMode::Replicate);
        ImageInfo info = detail::GpuAccess::get(source).info;
        info.width = size.width;
        info.height = size.height;
        gpu::output(source,
                    destination,
                    info,
                    [&](GpuImage& output) -> void
                    { gpu::launchResize(gpu::view(source), gpu::view(output), interpolation); });
    }
    GpuImage resize(const GpuImage& source, Size size, Interpolation interpolation, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        resize(source, result, size, interpolation, context);
        return result;
    }
    void pyrDown(const GpuImage& source, GpuImage& destination, BorderMode border, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        filter(source, destination, {1.0 / 16, 4.0 / 16, 6.0 / 16, 4.0 / 16, 1.0 / 16}, border, true);
    }
    GpuImage pyrDown(const GpuImage& source, BorderMode border, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        GpuImage result;
        pyrDown(source, result, border, context);
        return result;
    }
    std::vector<GpuImage>
    buildGaussianPyramid(const GpuImage& source, std::size_t levels, BorderMode border, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        borderFilter(border);
        if (levels == 0)
        {
            throw ArgumentError("GPU pyramid requires at least one level");
        }
        std::vector<GpuImage> result;
        result.push_back(convertTo(source, source.pixelType(), 1, 0, context));
        while (result.size() < levels && (result.back().width() > 1 || result.back().height() > 1))
        {
            result.push_back(pyrDown(result.back(), border, context));
        }
        return result;
    }
    GpuImage remap(const GpuImage& source,
                   const GpuImage& map_x,
                   const GpuImage& map_y,
                   const WarpOptions& options,
                   const GpuContext& context)
    {
        gpu::validateContext(source, context);
        detail::validateWarp(options.interpolation, options.border);
        const detail::GpuStorage& input = detail::GpuAccess::get(source);
        const detail::GpuStorage& x = detail::GpuAccess::get(map_x);
        const detail::GpuStorage& y = detail::GpuAccess::get(map_y);
        if (x.device != input.device || y.device != input.device || x.info.bands != 1 || y.info.bands != 1 ||
            x.info.width != y.info.width || x.info.height != y.info.height ||
            (x.info.pixelType != PixelType::Float32 && x.info.pixelType != PixelType::Float64) ||
            (y.info.pixelType != PixelType::Float32 && y.info.pixelType != PixelType::Float64))
        {
            throw ArgumentError("GPU remap requires matching Float32/Float64 single-band maps on the source device");
        }
        ImageInfo info = input.info;
        info.width = x.info.width;
        info.height = x.info.height;
        GpuImage result = gpu::allocate(info, input.device);
        gpu::onDevice(input.device,
                      [&]() -> void
                      {
                          gpu::launchRemap(gpu::view(source),
                                           gpu::view(map_x),
                                           gpu::view(map_y),
                                           gpu::view(result),
                                           options.interpolation,
                                           options.border,
                                           options.borderValue);
                      });
        return result;
    }
    GpuImage warpPerspective(const GpuImage& source,
                             const PerspectiveTransform& transform,
                             Size size,
                             const WarpOptions& options,
                             const GpuContext& context)
    {
        gpu::validateContext(source, context);
        detail::validateWarp(options.interpolation, options.border);
        const std::array<double, 9> inverse = detail::inverseTransform(transform);
        gpu::Matrix matrix;
        std::copy(inverse.begin(), inverse.end(), matrix.values);
        const detail::GpuStorage& input = detail::GpuAccess::get(source);
        ImageInfo info = input.info;
        info.width = size.width;
        info.height = size.height;
        GpuImage result = gpu::allocate(info, input.device);
        gpu::onDevice(input.device,
                      [&]() -> void
                      {
                          gpu::launchWarp(gpu::view(source),
                                          gpu::view(result),
                                          matrix,
                                          options.interpolation,
                                          options.border,
                                          options.borderValue);
                      });
        return result;
    }
    GpuImage warpAffine(const GpuImage& source,
                        const AffineTransform& transform,
                        Size size,
                        const WarpOptions& options,
                        const GpuContext& context)
    {
        gpu::validateContext(source, context);
        return warpPerspective(source, detail::projective(transform), size, options, context);
    }
} // namespace placv
