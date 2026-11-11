#include <limits>
#include <utility>

#include "placv/core/image.h"

namespace placv
{
    namespace
    {
        std::size_t multiply(std::size_t left, std::size_t right)
        {
            if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
            {
                throw ResourceError("Image dimensions exceed addressable storage");
            }
            return left * right;
        }
    } // namespace

    std::size_t pixelTypeSize(PixelType type)
    {
        switch (type)
        {
        case PixelType::UInt8:
        case PixelType::Int8:
            return 1;
        case PixelType::UInt16:
        case PixelType::Int16:
            return 2;
        case PixelType::UInt32:
        case PixelType::Int32:
        case PixelType::Float32:
            return 4;
        case PixelType::Float64:
            return 8;
        }
        throw ArgumentError("Unknown image pixel type");
    }

    const char* pixelTypeName(PixelType type)
    {
        switch (type)
        {
        case PixelType::UInt8:
            return "UInt8";
        case PixelType::Int8:
            return "Int8";
        case PixelType::UInt16:
            return "UInt16";
        case PixelType::Int16:
            return "Int16";
        case PixelType::UInt32:
            return "UInt32";
        case PixelType::Int32:
            return "Int32";
        case PixelType::Float32:
            return "Float32";
        case PixelType::Float64:
            return "Float64";
        }
        throw ArgumentError("Unknown image pixel type");
    }

    void ImageInfo::validate() const
    {
        if (width == 0 || height == 0 || bands == 0)
        {
            throw ArgumentError("Image width, height and band count must be positive");
        }
        switch (colorModel)
        {
        case ColorModel::Unspecified:
            break;
        case ColorModel::Gray:
            if (bands != 1)
            {
                throw ArgumentError("Gray image requires one band");
            }
            break;
        case ColorModel::RGB:
            if (bands != 3)
            {
                throw ArgumentError("RGB image requires three bands");
            }
            break;
        case ColorModel::GrayAlpha:
            if (bands != 2)
            {
                throw ArgumentError("GrayAlpha image requires two bands");
            }
            break;
        case ColorModel::RGBA:
            if (bands != 4)
            {
                throw ArgumentError("RGBA image requires four bands");
            }
            break;
        default:
            throw ArgumentError("Unknown image color model");
        }
        static_cast<void>(byteCount());
    }

    std::size_t ImageInfo::sampleCount() const
    {
        return multiply(multiply(width, height), bands);
    }
    std::size_t ImageInfo::rowBytes() const
    {
        return multiply(multiply(width, bands), pixelTypeSize(pixelType));
    }
    std::size_t ImageInfo::byteCount() const
    {
        return multiply(sampleCount(), pixelTypeSize(pixelType));
    }

    Image::Image(ImageInfo info, ImageMetadata metadata) : _info(info)
    {
        _info.validate();
        setMetadata(std::move(metadata));
        const auto count = _info.sampleCount();
        switch (_info.pixelType)
        {
        case PixelType::UInt8:
            _storage.emplace<std::vector<std::uint8_t>>(count);
            break;
        case PixelType::Int8:
            _storage.emplace<std::vector<std::int8_t>>(count);
            break;
        case PixelType::UInt16:
            _storage.emplace<std::vector<std::uint16_t>>(count);
            break;
        case PixelType::Int16:
            _storage.emplace<std::vector<std::int16_t>>(count);
            break;
        case PixelType::UInt32:
            _storage.emplace<std::vector<std::uint32_t>>(count);
            break;
        case PixelType::Int32:
            _storage.emplace<std::vector<std::int32_t>>(count);
            break;
        case PixelType::Float32:
            _storage.emplace<std::vector<float>>(count);
            break;
        case PixelType::Float64:
            _storage.emplace<std::vector<double>>(count);
            break;
        }
    }

    Image::Image(Image&& other) noexcept
    {
        swap(other);
    }

    Image Image::clone() const
    {
        Image copy;
        copy._info = _info;
        copy._metadata = _metadata;
        copy._storage = _storage;
        return copy;
    }

    Image& Image::operator=(Image&& other) noexcept
    {
        if (this != &other)
        {
            Image moved(std::move(other));
            swap(moved);
        }
        return *this;
    }

    void Image::setMetadata(ImageMetadata metadata)
    {
        if (metadata.geoTiff)
        {
            metadata.geoTiff->validate();
        }
        if (!metadata.bands.empty() && metadata.bands.size() != _info.bands)
        {
            throw ArgumentError("Image band metadata count must match image bands");
        }
        _metadata = std::move(metadata);
    }

    void Image::swap(Image& other) noexcept
    {
        using std::swap;
        swap(_info, other._info);
        swap(_metadata, other._metadata);
        _storage.swap(other._storage);
    }

    void Image::create(ImageInfo info)
    {
        info.validate();
        if (_info == info)
        {
            // Clear in place: constructing an empty map can itself allocate on MSVC.
            _metadata.sourcePath.clear();
            _metadata.format.clear();
            _metadata.bands.clear();
            _metadata.attributes.clear();
            _metadata.geoTiff.reset();
            return;
        }
        Image replacement(info);
        swap(replacement);
    }

    std::span<std::byte> Image::bytes() &
    {
        return std::visit(
            [](auto& storage) -> std::span<std::byte>
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(storage)>, std::monostate>)
                {
                    return {};
                }
                else
                {
                    return std::as_writable_bytes(std::span(storage));
                }
            },
            _storage);
    }

    std::span<const std::byte> Image::bytes() const&
    {
        return std::visit(
            [](const auto& storage) -> std::span<const std::byte>
            {
                if constexpr (std::is_same_v<std::decay_t<decltype(storage)>, std::monostate>)
                {
                    return {};
                }
                else
                {
                    return std::as_bytes(std::span(storage));
                }
            },
            _storage);
    }

    ImageView Image::view() &
    {
        return ImageView(bytes().data(), _info, rowStrideBytes());
    }
    ConstImageView Image::view() const&
    {
        return ConstImageView(bytes().data(), _info, rowStrideBytes());
    }
} // namespace placv
