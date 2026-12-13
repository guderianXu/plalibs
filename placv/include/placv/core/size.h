#pragma once

#include <cstddef>

namespace placv
{
    // Pixel dimensions, width first. Processing operations reject zero sizes unless documented.
    struct Size
    {
        std::size_t width = 0;
        std::size_t height = 0;
        bool operator==(const Size&) const = default;
    };
} // namespace placv
