#pragma once

#include <concepts>
#include <type_traits>

#include "placv/core/image.h"

namespace placv::detail
{
    // Only for synchronous value-returning function inputs, never stored by a wrapper.
    template <typename T>
    concept ImageInput =
        !std::is_volatile_v<std::remove_reference_t<T>> &&
        (std::same_as<std::remove_cvref_t<T>, Image> || std::same_as<std::remove_cvref_t<T>, ImageView> ||
         std::same_as<std::remove_cvref_t<T>, ConstImageView>);
    template <typename T>
    concept TemporaryImageInput = std::same_as<std::remove_cvref_t<T>, Image> && std::is_rvalue_reference_v<T&&>;

    inline ConstImageView inputView(const Image& image)
    {
        return image.view();
    }
    ConstImageView inputView(const Image&&) = delete;
    inline ConstImageView inputView(ConstImageView image)
    {
        return image;
    }
} // namespace placv::detail
