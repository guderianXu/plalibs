#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <type_traits>

#include "placv/core/image_info.h"
#include "placv/core/size.h"

namespace placv
{
    class Image;

    /// Borrowed view. The owning Image must outlive it and retain its storage.
    /// Views survive pixel edits, but not owner destruction or storage replacement.
    template <bool IsConst> class BasicImageView
    {
    public:
        template <bool OtherConst>
            requires(IsConst && !OtherConst)
        BasicImageView(const BasicImageView<OtherConst>& other) noexcept
            : _data(other._data), _info(other._info), _rowStrideBytes(other._rowStrideBytes)
        {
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
        bool empty() const noexcept
        {
            return _data == nullptr;
        }
        std::size_t rowStrideBytes() const noexcept
        {
            return _rowStrideBytes;
        }
        bool isContinuous() const
        {
            return empty() || _rowStrideBytes == _info.rowBytes();
        }

        /// True when any actual pixel bytes overlap (row padding is excluded).
        /// Disjoint ROIs in the same Image are allowed as processing source/destination.
        bool overlaps(BasicImageView<true> other) const
        {
            if (empty() || other.empty())
            {
                return false;
            }
            const std::less<const std::byte*> less;
            const auto row_bytes = _info.rowBytes();
            const auto other_bytes = other._info.rowBytes();
            const auto* a = _data;
            const auto* b = other._data;
            const auto* a_end = a + (_info.height - 1) * _rowStrideBytes + row_bytes;
            const auto* b_end = b + (other._info.height - 1) * other._rowStrideBytes + other_bytes;
            if (!less(a, b_end) || !less(b, a_end))
            {
                return false;
            }
            std::size_t y = 0, other_y = 0;
            while (y < _info.height && other_y < other._info.height)
            {
                if (less(a, b + other_bytes) && less(b, a + row_bytes))
                {
                    return true;
                }
                if (!less(b, a + row_bytes))
                {
                    if (++y < _info.height)
                    {
                        a += _rowStrideBytes;
                    }
                }
                else
                {
                    if (++other_y < other._info.height)
                    {
                        b += other._rowStrideBytes;
                    }
                }
            }
            return false;
        }

        template <typename T> auto row(std::size_t y) const -> std::span<std::conditional_t<IsConst, const T, T>>
        {
            static_assert(!std::is_const_v<T> && !std::is_volatile_v<T>);
            if (pixelTypeOf<T>() != _info.pixelType)
            {
                throw ArgumentError("Image view pixel type mismatch");
            }
            if (y >= _info.height)
            {
                throw RangeError("Image view row out of range");
            }
            using Pointer = std::conditional_t<IsConst, const T*, T*>;
            return {reinterpret_cast<Pointer>(_data + y * _rowStrideBytes), _info.width * _info.bands};
        }

        template <typename T>
        auto at(std::size_t x, std::size_t y, std::size_t band = 0) const -> std::conditional_t<IsConst, const T&, T&>
        {
            if (x >= _info.width || band >= _info.bands)
            {
                throw RangeError("Image view pixel or band out of range");
            }
            return row<T>(y)[x * _info.bands + band];
        }

        /// Valid nonempty ROI; nested ROIs retain the original row stride.
        BasicImageView subview(ImageRegion region) const
        {
            validateRegion(_info, region);
            auto info = _info;
            info.width = region.width;
            info.height = region.height;
            const auto offset = region.y * _rowStrideBytes + region.x * _info.bands * pixelTypeSize(_info.pixelType);
            return BasicImageView(_data + offset, info, _rowStrideBytes);
        }

        BasicImageView<true> asConst() const
        {
            return BasicImageView<true>(_data, _info, _rowStrideBytes);
        }

        static void validateRegion(const ImageInfo& info, ImageRegion region)
        {
            if (region.width == 0 || region.height == 0 || region.x > info.width || region.y > info.height ||
                region.width > info.width - region.x || region.height > info.height - region.y)
            {
                throw RangeError("Image region must be nonempty and inside image bounds");
            }
        }

    private:
        friend class Image;
        template <bool> friend class BasicImageView;
        using Byte = std::conditional_t<IsConst, const std::byte, std::byte>;

        BasicImageView(Byte* data, ImageInfo info, std::size_t row_stride) noexcept
            : _data(data), _info(info), _rowStrideBytes(row_stride)
        {
        }

        Byte* _data = nullptr;
        ImageInfo _info;
        std::size_t _rowStrideBytes = 0;
    };

    using ImageView = BasicImageView<false>;
    using ConstImageView = BasicImageView<true>;
} // namespace placv
