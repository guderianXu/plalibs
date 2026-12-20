#include <algorithm>
#include <limits>
#include <optional>
#include <span>

#include "placv/tensor.h"
#include "runtime.h"
#include "../imgproc/detail.h"

namespace placv::gpu
{
    pm::ScalarType scalarType(PixelType type)
    {
        switch (type)
        {
        case PixelType::UInt8:
            return pm::kUInt8;
        case PixelType::UInt16:
            return pm::kUInt16;
        case PixelType::Int8:
        case PixelType::Int16:
        case PixelType::Int32:
            return pm::kInt32;
        case PixelType::UInt32:
            return pm::kInt64;
        case PixelType::Float32:
            return pm::kFloat32;
        case PixelType::Float64:
            return pm::kFloat64;
        }
        throw ArgumentError("Unknown GPU pixel type");
    }
    void validateInfo(const ImageInfo& info)
    {
        info.validate();
        const std::size_t count = info.sampleCount();
        const std::size_t storage_size = info.pixelType == PixelType::UInt32
                                             ? 8
                                             : (info.pixelType == PixelType::Int8 || info.pixelType == PixelType::Int16
                                                    ? 4
                                                    : pixelTypeSize(info.pixelType));
        if (count > static_cast<std::size_t>(std::numeric_limits<pm::Index>::max()) / storage_size ||
            info.width > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
            info.height > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        {
            throw ResourceError("GPU image exceeds Tensor byte-count or CUDA coordinate limits");
        }
        static_cast<void>(scalarType(info.pixelType));
    }
    GpuImage allocate(const ImageInfo& info, int device)
    {
        validateInfo(info);
        if (!gpuAvailable(device))
        {
            throw DeviceError("PlaCV CUDA device " + std::to_string(device) + " is unavailable");
        }
        std::unique_ptr<detail::GpuStorage> storage = std::make_unique<detail::GpuStorage>();
        storage->info = info;
        storage->device = device;
        onDevice(device,
                 [&]() -> void
                 {
                     storage->tensor = pm::empty(
                         {static_cast<pm::Index>(info.sampleCount())},
                         pm::TensorOptions().dtype(scalarType(info.pixelType)).device(pm::Device(pm::kCUDA, device)));
                 });
        GpuImage result;
        detail::GpuAccess::set(result, std::move(storage));
        return result;
    }
    View view(const GpuImage& image)
    {
        const detail::GpuStorage& storage = detail::GpuAccess::get(image);
        void* data = nullptr;
        switch (scalarType(storage.info.pixelType))
        {
        case pm::kUInt8:
            data = storage.tensor.data_ptr<std::uint8_t>();
            break;
        case pm::kUInt16:
            data = storage.tensor.data_ptr<std::uint16_t>();
            break;
        case pm::kInt32:
            data = storage.tensor.data_ptr<std::int32_t>();
            break;
        case pm::kInt64:
            data = storage.tensor.data_ptr<pm::Index>();
            break;
        case pm::kFloat32:
            data = storage.tensor.data_ptr<float>();
            break;
        case pm::kFloat64:
            data = storage.tensor.data_ptr<double>();
            break;
        default:
            throw StateError("Unexpected Tensor storage type");
        }
        return {data, storage.info.width, storage.info.height, storage.info.bands, storage.info.pixelType};
    }
    template <typename S, typename D> void uploadRows(ConstImageView source, D* target)
    {
        const std::size_t row_size = source.info().width * source.info().bands;
        for (std::size_t y = 0; y < source.info().height; ++y)
        {
            const std::span<const S> row = source.row<S>(y);
            std::copy(row.begin(), row.end(), target + y * row_size);
        }
    }
    template <typename D, typename S> void downloadRows(const S* source, Image& target)
    {
        const std::span<D> pixels = target.samples<D>();
        for (std::size_t i = 0; i < pixels.size(); ++i)
        {
            pixels[i] = static_cast<D>(source[i]);
        }
    }
} // namespace placv::gpu

namespace placv
{
    plamatrix::Tensor shareGrayTensor(GpuImage& source)
    {
        const auto& storage = detail::GpuAccess::get(source);
        if (source.bands() != 1 || source.pixelType() != PixelType::Float32)
        {
            throw ArgumentError("shareGrayTensor requires one Float32 band");
        }
        return storage.tensor.view({static_cast<plamatrix::Index>(source.height()),
                                    static_cast<plamatrix::Index>(source.width())});
    }

    bool gpuAvailable(int device_index) noexcept
    {
        if (device_index < 0)
        {
            return false;
        }
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || device_index >= count)
        {
            return false;
        }
        try
        {
            return gpu::pm::isAvailable(gpu::pm::Device(gpu::pm::kCUDA, device_index), gpu::pm::kFloat64);
        }
        catch (...)
        {
            return false;
        }
    }
    void upload(ConstImageView source, GpuImage& destination, const GpuContext& context)
    {
        const int device_index = context.deviceIndex.value_or(0);
        if (device_index < 0)
        {
            throw ArgumentError("GPU device index must be nonnegative");
        }
        detail::validate(source);
        gpu::validateInfo(source.info());
        const bool reuse =
            !destination.empty() && destination.info() == source.info() && destination.deviceIndex() == device_index;
        GpuImage replacement;
        if (!reuse)
        {
            replacement = gpu::allocate(source.info(), device_index);
        }
        GpuImage& output = reuse ? destination : replacement;
        gpu::onDevice(
            device_index,
            [&]() -> void
            {
                detail::dispatch(
                    source.pixelType(),
                    [&]<typename T>() -> void
                    {
                        void* target = gpu::view(output).data;
                        if constexpr (std::is_same_v<T, std::int8_t> || std::is_same_v<T, std::int16_t> ||
                                      std::is_same_v<T, std::uint32_t>)
                        {
                            using Promoted =
                                std::conditional_t<std::is_same_v<T, std::uint32_t>, gpu::pm::Index, std::int32_t>;
                            std::vector<Promoted> host(source.info().sampleCount());
                            gpu::uploadRows<T>(source, host.data());
                            gpu::check(
                                cudaMemcpy(target, host.data(), host.size() * sizeof(Promoted), cudaMemcpyHostToDevice),
                                "upload promoted pixels");
                        }
                        else
                        {
                            const std::size_t row_bytes = source.info().rowBytes();
                            gpu::check(cudaMemcpy2D(target,
                                                    row_bytes,
                                                    source.row<T>(0).data(),
                                                    source.rowStrideBytes(),
                                                    row_bytes,
                                                    source.height(),
                                                    cudaMemcpyHostToDevice),
                                       "upload pixels");
                        }
                    });
                gpu::check(cudaDeviceSynchronize(), "upload synchronization");
            });
        if (!reuse)
        {
            destination = std::move(replacement);
        }
    }
    GpuImage upload(ConstImageView source, const GpuContext& context)
    {
        const int device_index = context.deviceIndex.value_or(0);
        if (device_index < 0)
        {
            throw ArgumentError("GPU device index must be nonnegative");
        }
        GpuImage result;
        upload(source, result, context);
        return result;
    }
    void download(const GpuImage& source, Image& destination, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        const detail::GpuStorage& storage = detail::GpuAccess::get(source);
        const bool reuse = destination.info() == storage.info;
        std::optional<Image> replacement;
        if (!reuse)
        {
            replacement.emplace(storage.info);
        }
        Image& result = reuse ? destination : *replacement;
        bool writing = false;
        try
        {
            gpu::onDevice(
                storage.device,
                [&]() -> void
                {
                    detail::dispatch(
                        storage.info.pixelType,
                        [&]<typename T>() -> void
                        {
                            const void* pixels = gpu::view(source).data;
                            if constexpr (std::is_same_v<T, std::int8_t> || std::is_same_v<T, std::int16_t> ||
                                          std::is_same_v<T, std::uint32_t>)
                            {
                                using Promoted =
                                    std::conditional_t<std::is_same_v<T, std::uint32_t>, gpu::pm::Index, std::int32_t>;
                                std::vector<Promoted> host(storage.info.sampleCount());
                                gpu::check(
                                    cudaMemcpy(
                                        host.data(), pixels, host.size() * sizeof(Promoted), cudaMemcpyDeviceToHost),
                                    "download promoted pixels");
                                writing = true;
                                gpu::downloadRows<T>(host.data(), result);
                            }
                            else
                            {
                                writing = true;
                                gpu::check(cudaMemcpy(result.samples<T>().data(),
                                                      pixels,
                                                      storage.info.byteCount(),
                                                      cudaMemcpyDeviceToHost),
                                           "download pixels");
                            }
                        });
                    gpu::check(cudaDeviceSynchronize(), "download synchronization");
                });
            result.create(storage.info);
        }
        catch (...)
        {
            if (reuse && writing)
            {
                destination.create(storage.info);
            }
            throw;
        }
        if (!reuse)
        {
            destination = std::move(*replacement);
        }
    }
    Image download(const GpuImage& source, const GpuContext& context)
    {
        gpu::validateContext(source, context);
        Image result;
        download(source, result, context);
        return result;
    }
} // namespace placv
