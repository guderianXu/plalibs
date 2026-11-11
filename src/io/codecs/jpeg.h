// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#pragma once

#include <array>
#include <vector>

#include "decoder.h"

namespace placv::detail::codec::jpeg
{
    constexpr std::array<unsigned, 64> zigzag{0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                              12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                              35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                              58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

    struct Huffman
    {
        std::array<unsigned, 17> counts{};
        std::vector<unsigned> values;
        bool ready = false;
    };

    class Entropy
    {
    public:
        explicit Entropy(Bytes& bytes) : _bytes(bytes)
        {
        }
        unsigned read(unsigned count);
        unsigned symbol(const Huffman& table);
        int extend(unsigned count);
        void align()
        {
            _remaining = 0;
        }

    private:
        Bytes& _bytes;
        unsigned _byte = 0, _remaining = 0;
    };

    struct Component
    {
        unsigned id = 0, h = 0, v = 0, quant = 0, dc = 0, ac = 0;
        std::size_t cols = 0, rows = 0, actualCols = 0, actualRows = 0;
        int predictor = 0;
        std::array<int, 64> progression;
        std::array<unsigned, 64> quantValues{};
        bool quantCaptured = false;
        std::vector<std::array<int, 64>> coefficients;
        std::vector<std::uint8_t> samples;
        Component()
        {
            progression.fill(-1);
        }
    };

    class Decoder
    {
    public:
        Decoder(std::span<const std::uint8_t> bytes, const DecodeOptions& options) : _stream(bytes), _options(options)
        {
        }
        void decode(Image& output);

    private:
        void frame(std::span<const std::uint8_t> payload, bool progressive);
        void quantization(std::span<const std::uint8_t> payload);
        void huffman(std::span<const std::uint8_t> payload);
        void scan(std::span<const std::uint8_t> payload);
        void block(Entropy& bits,
                   Component& component,
                   std::array<int, 64>& coefficients,
                   unsigned start,
                   unsigned end,
                   unsigned high,
                   unsigned low,
                   unsigned& eob_run);
        void render(Image& output);

        Bytes _stream;
        DecodeOptions _options;
        std::size_t _width = 0, _height = 0, _mcuCols = 0, _mcuRows = 0, _storageBytes = 0;
        unsigned _maxH = 0, _maxV = 0, _restart = 0;
        int _adobeTransform = -1;
        bool _progressive = false, _frameReady = false, _scanned = false;
        std::array<std::array<unsigned, 64>, 4> _quant{};
        std::array<bool, 4> _quantReady{};
        std::array<Huffman, 4> _dc, _ac;
        std::vector<Component> _components;
    };
} // namespace placv::detail::codec::jpeg
