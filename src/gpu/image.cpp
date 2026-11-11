#include "storage.h"

namespace placv
{
    GpuImage::GpuImage() = default;
    GpuImage::~GpuImage() = default;
    GpuImage::GpuImage(GpuImage&&) noexcept = default;
    GpuImage& GpuImage::operator=(GpuImage&&) noexcept = default;
    bool GpuImage::empty() const noexcept
    {
        return !_storage;
    }
    const ImageInfo& GpuImage::info() const noexcept
    {
        static const ImageInfo empty_info;
        return _storage ? _storage->info : empty_info;
    }
    std::size_t GpuImage::width() const noexcept
    {
        return info().width;
    }
    std::size_t GpuImage::height() const noexcept
    {
        return info().height;
    }
    std::size_t GpuImage::bands() const noexcept
    {
        return info().bands;
    }
    PixelType GpuImage::pixelType() const noexcept
    {
        return info().pixelType;
    }
    int GpuImage::deviceIndex() const noexcept
    {
        return _storage ? _storage->device : -1;
    }
} // namespace placv
