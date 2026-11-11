#pragma once

#include "decoder.h"

namespace placv::detail::codec::tiff
{
    std::vector<std::uint8_t>
    decompress(std::span<const std::uint8_t> bytes, unsigned compression, std::size_t expected);
    void undoPredictor(std::vector<std::uint8_t>& bytes,
                       std::size_t width,
                       std::size_t height,
                       unsigned channels,
                       unsigned bits,
                       bool little);
} // namespace placv::detail::codec::tiff
