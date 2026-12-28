#pragma once

#include <array>
#include <utility>
#include <vector>

#include "decoder.h"

namespace plamatch::detail::jpeg
{
    constexpr std::array<unsigned, 64> zigzag{0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
                                              12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
                                              35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
                                              58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

    struct Huffman
    {
        static constexpr unsigned prefixBits = 10;
        struct Code
        {
            std::uint8_t value = 0, length = 0;
            std::int16_t amplitude = 0;
        };

        std::array<unsigned, 17> counts{};
        std::vector<std::uint8_t> values;
        std::array<Code, 1 << prefixBits> prefix{};
        bool ready = false;
        void prepare();
    };

    class Entropy
    {
    public:
        explicit Entropy(Bytes& bytes) : _bytes(bytes)
        {
        }
        unsigned read(unsigned count);
        Huffman::Code code(const Huffman& table);
        int extend(unsigned count);
        int amplitude(Huffman::Code code)
        {
            const unsigned count = code.value & 15;
            if (!code.amplitude) return extend(count);
            _remaining -= count;
            return code.amplitude;
        }
        void align();

    private:
        void fill(unsigned count);
        Huffman::Code longCode(const Huffman& table);
        Bytes& _bytes;
        std::uint64_t _buffer = 0;
        unsigned _remaining = 0;
    };

    constexpr std::size_t parallelPixels = 2'000'000;
    // Three rows for vertical interpolation and one for concurrent IDCT.
    constexpr std::size_t stripRows = 4;
    using Block = std::array<int, 64>;
    using Quantizers = std::array<unsigned, 64>;

    struct Component
    {
        unsigned id = 0, h = 0, v = 0, quant = 0, dc = 0, ac = 0;
        std::size_t cols = 0, rows = 0, actualCols = 0, actualRows = 0;
        int predictor = 0;
        std::array<int, 64> progression;
        Quantizers quantValues{};
        bool quantCaptured = false;
        std::vector<Block> coefficients;
        std::vector<std::uint8_t> samples;
        void reconstruct(std::size_t bx, std::size_t by, const Block& block) noexcept;
        Component()
        {
            progression.fill(-1);
        }
    };

    class Decoder
    {
    public:
        Decoder(std::span<const std::uint8_t> bytes, const DecodeOptions& options, std::vector<float> gray = {})
            : _stream(bytes), _options(options), _gray(std::move(gray))
        {
        }
        template<class Output> Output decode();

    private:
        void frame(std::span<const std::uint8_t> payload, bool progressive, std::size_t pixelBytes);
        void quantization(std::span<const std::uint8_t> payload);
        void huffman(std::span<const std::uint8_t> payload);
        void scan(std::span<const std::uint8_t> payload);
        void prepareSamples(bool interleaved, std::size_t queueBytes);
        void renderStrip(std::size_t index);
        void block(Entropy& bits,
                   Component& component,
                   Block& coefficients,
                   unsigned start,
                   unsigned end,
                   unsigned high,
                   unsigned low,
                   unsigned& eob_run);
        void parse(std::size_t pixelBytes);

        Bytes _stream;
        DecodeOptions _options;
        std::vector<float> _gray;
        std::size_t _width = 0, _height = 0, _mcuCols = 0, _mcuRows = 0;
        std::size_t _workers = 1;
        unsigned _maxH = 0, _maxV = 0, _restart = 0;
        int _adobeTransform = -1;
        bool _progressive = false, _frameReady = false, _scanned = false;
        bool _grayOutput = false, _strips = false;
        std::array<std::array<unsigned, 64>, 4> _quant{};
        std::array<bool, 4> _quantReady{};
        std::array<Huffman, 4> _dc, _ac;
        std::vector<Component> _components;
    };
} // namespace plamatch::detail::jpeg
