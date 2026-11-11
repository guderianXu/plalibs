// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#include <algorithm>
#include <limits>

#include "decoder.h"

namespace placv::detail::codec
{
    namespace
    {
        class Bits
        {
        public:
            explicit Bits(std::span<const std::uint8_t> bytes) : _bytes(bytes)
            {
            }
            unsigned read(unsigned count)
            {
                unsigned result = 0;
                for (unsigned i = 0; i < count; ++i)
                {
                    if (_bit / 8 >= _bytes.size())
                    {
                        throw ComputationError("truncated DEFLATE stream");
                    }
                    result |= ((_bytes[_bit / 8] >> (_bit % 8)) & 1U) << i;
                    ++_bit;
                }
                return result;
            }
            void align()
            {
                _bit = (_bit + 7) & ~std::size_t{7};
            }
            std::size_t consumed() const
            {
                return (_bit + 7) / 8;
            }

        private:
            std::span<const std::uint8_t> _bytes;
            std::size_t _bit = 0;
        };

        class Huffman
        {
        public:
            explicit Huffman(std::span<const unsigned> lengths)
            {
                std::array<unsigned, 16> counts{}, next{};
                for (const auto length : lengths)
                {
                    if (length > 15)
                    {
                        throw ComputationError("invalid DEFLATE code length");
                    }
                    if (length != 0)
                    {
                        ++counts[length];
                    }
                }
                int left = 1;
                unsigned code = 0;
                for (unsigned bits = 1; bits <= 15; ++bits)
                {
                    left = 2 * left - static_cast<int>(counts[bits]);
                    if (left < 0)
                    {
                        throw ComputationError("oversubscribed DEFLATE tree");
                    }
                    code = (code + counts[bits - 1]) << 1;
                    next[bits] = code;
                }
                _nodes.emplace_back();
                for (std::size_t symbol = 0; symbol < lengths.size(); ++symbol)
                {
                    const auto length = lengths[symbol];
                    if (length == 0)
                    {
                        continue;
                    }
                    const auto value = next[length]++;
                    int node = 0;
                    for (unsigned bit = length; bit > 0; --bit)
                    {
                        const auto side = (value >> (bit - 1)) & 1U;
                        if (_nodes[node].child[side] == -1)
                        {
                            const auto index = static_cast<int>(_nodes.size());
                            _nodes[node].child[side] = index;
                            _nodes.emplace_back();
                        }
                        node = _nodes[node].child[side];
                    }
                    _nodes[node].symbol = static_cast<int>(symbol);
                }
            }
            unsigned decode(Bits& bits) const
            {
                int node = 0;
                for (int length = 0; length < 15; ++length)
                {
                    node = _nodes[node].child[bits.read(1)];
                    if (node == -1)
                    {
                        break;
                    }
                    if (_nodes[node].symbol >= 0)
                    {
                        return static_cast<unsigned>(_nodes[node].symbol);
                    }
                }
                throw ComputationError("invalid DEFLATE Huffman symbol");
            }

        private:
            struct Node
            {
                std::array<int, 2> child{-1, -1};
                int symbol = -1;
            };
            std::vector<Node> _nodes;
        };

        std::pair<Huffman, Huffman> trees(Bits& bits, bool fixed)
        {
            std::vector<unsigned> literals, distances;
            if (fixed)
            {
                literals.resize(288);
                for (unsigned i = 0; i < 288; ++i)
                {
                    literals[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
                }
                distances.assign(32, 5);
                return {Huffman(literals), Huffman(distances)};
            }
            const auto literal_count = bits.read(5) + 257, distance_count = bits.read(5) + 1;
            const auto code_count = bits.read(4) + 4;
            if (literal_count > 286)
            {
                throw ComputationError("invalid DEFLATE literal count");
            }
            // RFC 1951's permutation; kept explicit below for auditability.
            constexpr unsigned permutation[]{16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            std::array<unsigned, 19> code_lengths{};
            for (unsigned i = 0; i < code_count; ++i)
            {
                code_lengths[permutation[i]] = bits.read(3);
            }
            const Huffman code_tree(code_lengths);
            std::vector<unsigned> lengths;
            while (lengths.size() < literal_count + distance_count)
            {
                const auto symbol = code_tree.decode(bits);
                if (symbol < 16)
                {
                    lengths.push_back(symbol);
                    continue;
                }
                if (symbol > 18 || (symbol == 16 && lengths.empty()))
                {
                    throw ComputationError("invalid DEFLATE repeat");
                }
                const unsigned count = symbol == 16   ? bits.read(2) + 3
                                       : symbol == 17 ? bits.read(3) + 3
                                                      : bits.read(7) + 11;
                const unsigned value = symbol == 16 ? lengths.back() : 0;
                if (count > literal_count + distance_count - lengths.size())
                {
                    throw ComputationError("DEFLATE repeat exceeds tree");
                }
                lengths.insert(lengths.end(), count, value);
            }
            if (lengths[256] == 0)
            {
                throw ComputationError("DEFLATE end code missing");
            }
            return {Huffman(std::span(lengths).first(literal_count)),
                    Huffman(std::span(lengths).subspan(literal_count))};
        }

        void compressedBlock(Bits& bits,
                             const Huffman& literals,
                             const Huffman& distances,
                             std::vector<std::uint8_t>& output,
                             std::size_t expected)
        {
            constexpr unsigned length_base[]{3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                             31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
            constexpr unsigned length_extra[]{0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                              2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
            constexpr unsigned distance_base[]{1,    2,    3,    4,    5,    7,    9,    13,    17,    25,
                                               33,   49,   65,   97,   129,  193,  257,  385,   513,   769,
                                               1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
            constexpr unsigned distance_extra[]{0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                                6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
            for (;;)
            {
                auto symbol = literals.decode(bits);
                if (symbol == 256)
                {
                    return;
                }
                if (symbol < 256)
                {
                    if (output.size() == expected)
                    {
                        throw ComputationError("DEFLATE output exceeds image size");
                    }
                    output.push_back(static_cast<std::uint8_t>(symbol));
                    continue;
                }
                if (symbol > 285)
                {
                    throw ComputationError("reserved DEFLATE length");
                }
                symbol -= 257;
                const auto length = length_base[symbol] + bits.read(length_extra[symbol]);
                const auto distance_symbol = distances.decode(bits);
                if (distance_symbol >= 30)
                {
                    throw ComputationError("reserved DEFLATE distance");
                }
                const auto distance = distance_base[distance_symbol] + bits.read(distance_extra[distance_symbol]);
                if (distance > output.size() || length > expected - output.size())
                {
                    throw ComputationError("invalid DEFLATE back reference");
                }
                for (unsigned i = 0; i < length; ++i)
                {
                    output.push_back(output[output.size() - distance]);
                }
            }
        }
    } // namespace

    std::vector<std::uint8_t> inflateZlib(std::span<const std::uint8_t> bytes, std::size_t expected)
    {
        if (bytes.size() < 6 || (bytes[0] & 15) != 8 || (bytes[0] >> 4) > 7 ||
            ((unsigned(bytes[0]) << 8) + bytes[1]) % 31 != 0 || (bytes[1] & 32) != 0)
        {
            throw ComputationError("invalid or unsupported PNG zlib header");
        }
        const auto stream = bytes.subspan(2, bytes.size() - 6);
        Bits bits(stream);
        std::vector<std::uint8_t> output;
        output.reserve(expected);
        bool final = false;
        while (!final)
        {
            final = bits.read(1) != 0;
            const auto type = bits.read(2);
            if (type == 0)
            {
                bits.align();
                const auto length = bits.read(16), complement = bits.read(16);
                if ((length ^ complement) != 65535 || length > expected - output.size())
                {
                    throw ComputationError("invalid stored DEFLATE block");
                }
                for (unsigned i = 0; i < length; ++i)
                {
                    output.push_back(static_cast<std::uint8_t>(bits.read(8)));
                }
            }
            else if (type == 1 || type == 2)
            {
                auto [literals, distances] = trees(bits, type == 1);
                compressedBlock(bits, literals, distances, output, expected);
            }
            else
            {
                throw ComputationError("reserved DEFLATE block type");
            }
        }
        if (output.size() != expected || bits.consumed() != stream.size())
        {
            throw ComputationError("PNG decompressed size or stream length mismatch");
        }
        std::uint32_t a = 1, b = 0;
        for (const auto value : output)
        {
            a = (a + value) % 65521;
            b = (b + a) % 65521;
        }
        Bytes checksum(bytes.last(4));
        if (checksum.be32() != ((b << 16) | a))
        {
            throw ComputationError("PNG zlib Adler-32 mismatch");
        }
        return output;
    }
} // namespace placv::detail::codec
