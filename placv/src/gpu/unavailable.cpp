#include "placv/gpu.h"

namespace placv
{
    namespace
    {
        [[noreturn]] void unavailable()
        {
            throw DeviceError(
                "PlaCV was built without CUDA; configure PLACV_WITH_CUDA=ON with a CUDA-enabled PlaMatrix package");
        }
    } // namespace
    bool gpuAvailable(int) noexcept
    {
        return false;
    }
    GpuImage upload(ConstImageView, const GpuContext&)
    {
        unavailable();
    }
    void upload(ConstImageView, GpuImage&, const GpuContext&)
    {
        unavailable();
    }
    Image download(const GpuImage&, const GpuContext&)
    {
        unavailable();
    }
    void download(const GpuImage&, Image&, const GpuContext&)
    {
        unavailable();
    }
    GpuImage convertTo(const GpuImage&, PixelType, double, double, const GpuContext&)
    {
        unavailable();
    }
    void convertTo(const GpuImage&, GpuImage&, PixelType, double, double, const GpuContext&)
    {
        unavailable();
    }
    GpuImage threshold(const GpuImage&, double, double, ThresholdMode, const GpuContext&)
    {
        unavailable();
    }
    void threshold(const GpuImage&, GpuImage&, double, double, ThresholdMode, const GpuContext&)
    {
        unavailable();
    }
    GpuImage meanBlur(const GpuImage&, std::size_t, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    void meanBlur(const GpuImage&, GpuImage&, std::size_t, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    GpuImage gaussianBlur(const GpuImage&, std::size_t, double, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    void gaussianBlur(const GpuImage&, GpuImage&, std::size_t, double, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    GpuImage resize(const GpuImage&, Size, Interpolation, const GpuContext&)
    {
        unavailable();
    }
    void resize(const GpuImage&, GpuImage&, Size, Interpolation, const GpuContext&)
    {
        unavailable();
    }
    GpuImage pyrDown(const GpuImage&, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    void pyrDown(const GpuImage&, GpuImage&, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    std::vector<GpuImage> buildGaussianPyramid(const GpuImage&, std::size_t, BorderMode, const GpuContext&)
    {
        unavailable();
    }
    GpuImage remap(const GpuImage&, const GpuImage&, const GpuImage&, const WarpOptions&, const GpuContext&)
    {
        unavailable();
    }
    GpuImage warpAffine(const GpuImage&, const AffineTransform&, Size, const WarpOptions&, const GpuContext&)
    {
        unavailable();
    }
    GpuImage warpPerspective(const GpuImage&, const PerspectiveTransform&, Size, const WarpOptions&, const GpuContext&)
    {
        unavailable();
    }
} // namespace placv
