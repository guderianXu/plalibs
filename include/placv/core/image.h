#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <vector>

#include "placv/core/image_view.h"
#include "placv/core/size.h"

namespace placv
{
    /// Move-only owning CPU image. clone() explicitly copies pixels and metadata.
    /// Moving leaves the source empty.
    /// Storage consists of correctly aligned, live scalar objects, initially zero.
    class Image
    {
    public:
        Image() = default;
        explicit Image(ImageInfo info, ImageMetadata metadata = {});
        /// Zero-filled CPU image; color semantics remain unspecified unless supplied via ImageInfo.
        Image(std::size_t width, std::size_t height, PixelType type = PixelType::UInt8, std::size_t bands = 1)
            : Image(ImageInfo{width, height, bands, type})
        {
        }
        Image(const Image&) = delete;
        Image(Image&& other) noexcept;
        Image& operator=(const Image&) = delete;
        Image& operator=(Image&& other) noexcept;

        bool empty() const noexcept
        {
            return _info.width == 0;
        }
        const ImageInfo& info() const noexcept
        {
            return _info;
        }
        std::size_t width() const noexcept
        {
            return _info.width;
        }
        std::size_t height() const noexcept
        {
            return _info.height;
        }
        Size size() const noexcept
        {
            return {_info.width, _info.height};
        }
        std::size_t bands() const noexcept
        {
            return _info.bands;
        }
        PixelType pixelType() const noexcept
        {
            return _info.pixelType;
        }
        std::size_t rowStrideBytes() const
        {
            return empty() ? 0 : _info.rowBytes();
        }
        std::size_t byteCount() const
        {
            return empty() ? 0 : _info.byteCount();
        }
        const ImageMetadata& metadata() const noexcept
        {
            return _metadata;
        }
        /// Empty band metadata or exactly one entry per band; errors preserve the old metadata.
        void setMetadata(ImageMetadata metadata);
        void swap(Image& other) noexcept;
        /// Ensure this exact layout. Matching layout retains pixels and view validity;
        /// otherwise allocate zero-filled storage. Always clear metadata on success.
        /// Validation/allocation failure leaves the Image unchanged.
        void create(ImageInfo info);
        Image clone() const;

        template <typename T> std::span<T> samples() &
        {
            return sampleSpan<T>(*this);
        }
        template <typename T> std::span<const T> samples() const&
        {
            return sampleSpan<T>(*this);
        }
        template <typename T> std::span<T> samples() && = delete;
        template <typename T> std::span<const T> samples() const&& = delete;

        std::span<std::byte> bytes() &;
        std::span<const std::byte> bytes() const&;
        std::span<std::byte> bytes() && = delete;
        std::span<const std::byte> bytes() const&& = delete;

        ImageView view() &;
        ConstImageView view() const&;
        ImageView view() && = delete;
        ConstImageView view() const&& = delete;
        /// Borrow a region directly. Coordinates use x, y, width, height; pixels are not copied.
        ImageView view(ImageRegion region) &
        {
            return view().subview(region);
        }
        ConstImageView view(ImageRegion region) const&
        {
            return view().subview(region);
        }
        ImageView view(ImageRegion) && = delete;
        ConstImageView view(ImageRegion) const&& = delete;

        /// Checked row access, in pixel-interleaved band order.
        template <typename T> std::span<T> row(std::size_t y) &
        {
            return view().template row<T>(y);
        }
        template <typename T> std::span<const T> row(std::size_t y) const&
        {
            return view().template row<T>(y);
        }
        template <typename T> std::span<T> row(std::size_t) && = delete;
        template <typename T> std::span<const T> row(std::size_t) const&& = delete;

        /// Borrow pixels for synchronous input parameters, without copying or allocating.
        operator ConstImageView() const&
        {
            return view();
        }
        operator ConstImageView() const&& = delete;

        template <typename T> T& at(std::size_t x, std::size_t y, std::size_t band = 0) &
        {
            return view().template at<T>(x, y, band);
        }
        template <typename T> const T& at(std::size_t x, std::size_t y, std::size_t band = 0) const&
        {
            return view().template at<T>(x, y, band);
        }
        /// Temporary owners return values so references cannot outlive their storage.
        template <typename T> T at(std::size_t x, std::size_t y, std::size_t band = 0) const&&
        {
            return static_cast<const Image&>(*this).template at<T>(x, y, band);
        }

    private:
        using Storage = std::variant<std::monostate,
                                     std::vector<std::uint8_t>,
                                     std::vector<std::int8_t>,
                                     std::vector<std::uint16_t>,
                                     std::vector<std::int16_t>,
                                     std::vector<std::uint32_t>,
                                     std::vector<std::int32_t>,
                                     std::vector<float>,
                                     std::vector<double>>;

        template <typename T, typename Self> static auto sampleSpan(Self& self)
        {
            static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
            using Value = std::conditional_t<std::is_const_v<Self>, const T, T>;
            const auto expected = pixelTypeOf<T>();
            if (self.empty())
            {
                return std::span<Value>{};
            }
            if (self.pixelType() != expected)
            {
                throw ArgumentError("Image pixel type mismatch");
            }
            auto& data = std::get<std::vector<T>>(self._storage);
            return std::span<Value>(data);
        }

        ImageInfo _info;
        ImageMetadata _metadata;
        Storage _storage;
    };
} // namespace placv
