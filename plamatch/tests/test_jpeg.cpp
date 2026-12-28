#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include <plamatch/image.h>

namespace
{
    using namespace plamatch;
    using Byte = std::uint8_t;
    using Bytes = std::vector<Byte>;

    void require(bool ok, const char* why)
    {
        if (!ok) throw std::runtime_error(why);
    }

    void segment(Bytes& out, Byte tag, const Bytes& data)
    {
        const auto length = data.size() + 2;
        out.insert(out.end(), {255, tag, Byte(length >> 8), Byte(length)});
        out.insert(out.end(), data.begin(), data.end());
    }

    void huffman(Bytes& out, Byte id, Byte length, Byte value)
    {
        // One legal code consisting of 'length' zero bits.
        Bytes table(18, 0);
        table[0] = id;
        table[length] = 1;
        table[17] = value;
        segment(out, 196, table);
    }

    Bytes header(Byte frame, const Bytes& dimensions)
    {
        Bytes out{255, 216};
        Bytes q(65, 8);
        q[0] = 0;
        segment(out, 219, q);
        segment(out, frame, dimensions);
        return out;
    }

    Bytes mono(Byte dc, Byte dcBits, Byte ac, Byte acBits, const Bytes& entropy, Byte width = 1, bool restart = false)
    {
        auto out = header(192, {8, 0, 1, 0, width, 1, 1, 17, 0});
        huffman(out, 0, dcBits, dc);
        huffman(out, 16, acBits, ac);
        if (restart) segment(out, 221, {0, 1});
        segment(out, 218, {1, 1, 0, 0, 63, 0});
        out.insert(out.end(), entropy.begin(), entropy.end());
        out.insert(out.end(), {255, 217});
        return out;
    }

    void rejected(const Bytes& jpeg, DecodeOptions limits = {})
    {
        for (bool gray : {false, true})
        {
            try
            {
                if (gray) decodeGrayImage(jpeg, limits);
                else decodeImage(jpeg, limits);
            }
            catch (const std::runtime_error&)
            {
                continue;
            }
            throw std::runtime_error("malformed or over-budget JPEG was accepted");
        }
    }

    Image compare(const Bytes& jpeg)
    {
        const auto rgb = decodeImage(jpeg);
        const auto gray = decodeGrayImage(jpeg);
        require(gray.width == rgb.width && gray.height == rgb.height && gray.gray == toGray(rgb).gray,
                "direct JPEG grayscale differs from rounded RGB8 conversion");
        return rgb;
    }

    void entropyCases()
    {
        const auto tiny = mono(0, 1, 0, 1, {0x3f});
        require(compare(tiny).rgb == Bytes(3, 128), "short final code");
        require(compare(mono(0, 16, 0, 16, {0, 0, 0, 0})).rgb == Bytes(3, 128), "16-bit code");
        require(compare(mono(8, 8, 0, 1, {0, 255, 0, 127})).rgb == Bytes(3, 255), "stuffed entropy byte");
        require(compare(mono(1, 1, 0, 1, {0x5f, 255, 208, 0x5f}, 9, true)).rgb == Bytes(27, 129),
                "restart alignment and predictor reset");
        rejected(mono(0, 1, 0, 1, {}));
        rejected(mono(0, 16, 0, 16, {0, 0, 0}));
        rejected(mono(0, 1, 0, 1, {0x3f, 42}));
        rejected(mono(0, 1, 0, 1, {0x3f, 255, 0}));
        rejected(mono(0, 1, 0, 1, {0x3f, 255, 209, 0x3f}, 9, true));
        rejected(mono(0, 1, 0, 1, {0x3f, 0x3f}, 9, true));
        rejected(mono(12, 1, 0, 1, {0, 0, 0}));
        rejected(mono(0, 1, 11, 1, {0, 0, 0}));
        rejected(mono(0, 1, 240, 1, {0}));
        rejected(mono(0, 1, 16, 1, {0}));
        for (std::size_t n = 0; n < tiny.size(); ++n) rejected(Bytes(tiny.begin(), tiny.begin() + n));
        DecodeOptions limits;
        limits.maxWorkingBytes = 64;
        rejected(tiny, limits);
        limits.maxWorkingBytes = 64 + 3;
        require(decodeImage(tiny, limits).rgb == Bytes(3, 128), "sequential coefficient budget");
        bool refused = false;
        try { decodeGrayImage(tiny, limits); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "missing float output budget");
        limits.maxWorkingBytes = 64 + sizeof(float);
        require(decodeGrayImage(tiny, limits).gray.size() == 1, "float output budget");
        limits = {};
        limits.maxInputBytes = tiny.size() - 1;
        rejected(tiny, limits);

        auto progressive = header(194, {8, 0, 1, 0, 1, 1, 1, 17, 0});
        huffman(progressive, 0, 1, 0);
        huffman(progressive, 16, 1, 1);
        segment(progressive, 218, {1, 1, 0, 0, 0, 0});
        progressive.push_back(0x7f);
        huffman(progressive, 16, 12, 0);
        segment(progressive, 218, {1, 1, 0, 1, 63, 0});
        progressive.insert(progressive.end(), {0, 15, 255, 217});
        require(compare(progressive).rgb == Bytes(3, 128), "redefined progressive Huffman table");
        limits = {};
        limits.maxWorkingBytes = 64 * (sizeof(int) + 1) - 1;
        rejected(progressive, limits);
        ++limits.maxWorkingBytes;
        require(decodeGrayImage(progressive, limits).gray.size() == 1, "progressive coefficient budget");

        // A wide quantizer and a high initial approximation can exceed a
        // 32-bit long. Preserve the platform's scalar lround/clamp behavior.
        auto wide = header(194, {8, 0, 1, 0, 1, 1, 1, 17, 0});
        Bytes q{16};
        for (int i = 0; i < 64; ++i) q.insert(q.end(), {32, 0});
        segment(wide, 219, q);
        huffman(wide, 0, 1, 11);
        segment(wide, 218, {1, 1, 0, 0, 0, 11});
        wide.insert(wide.end(), {127, 255, 0, 255, 217});
        volatile double value = 128.0 + 2047.0 * 2048 * 8192 / 8;
        const auto expected = static_cast<Byte>(std::clamp(std::lround(value), 0L, 255L));
        require(compare(wide).rgb == Bytes(3, expected), "wide-quantizer scalar rounding");
    }

    Bytes color(Byte h, Byte v, bool separate, bool direct, int w = 71, int height = 37, bool restart = false)
    {
        auto out = header(193, {8, Byte(height >> 8), Byte(height), Byte(w >> 8), Byte(w),
                                3, 1, Byte(16 * h + v), 0, 2, 17, 0, 3, 17, 0});
        huffman(out, 0, 1, 6);
        huffman(out, 16, 1, 0);
        const auto columns = (w + 8 * h - 1) / (8 * h);
        const auto rows = (height + 8 * v - 1) / (8 * v);
        std::array<int, 3> count{};
        const auto block = [&](int c)
        {
            // DC code 0, six magnitude bits, EOB code 0. Alternate DC deltas.
            const auto delta = 32 + c * 8;
            out.push_back(Byte((count[c]++ % 2 ? 63 - delta : delta) * 2));
        };
        if (separate)
        {
            for (int c = 0; c < 3; ++c)
            {
                segment(out, 218, {1, Byte(c + 1), 0, 0, 63, 0});
                const auto blocks = c ? rows * columns : ((w + 7) / 8) * ((height + 7) / 8);
                for (int i = 0; i < blocks; ++i) block(c);
            }
        }
        else
        {
            if (restart) segment(out, 221, {Byte(columns >> 8), Byte(columns)});
            segment(out, 218, {3, 1, 0, 2, 0, 3, 0, 0, 63, 0});
            for (int mcu = 0; mcu < rows * columns; ++mcu)
            {
                if (restart && mcu && mcu % columns == 0)
                    out.insert(out.end(), {255, Byte(208 + (mcu / columns - 1) % 8)});
                for (int i = 0; i < h * v; ++i) block(0);
                block(1);
                block(2);
            }
        }
        if (direct) segment(out, 238, {'A', 'd', 'o', 'b', 'e', 0, 100, 0, 0, 0, 0, 0});
        out.insert(out.end(), {255, 217});
        return out;
    }

    void colorCases()
    {
        for (bool separate : {false, true})
            for (bool direct : {false, true})
                for (Byte h : {1, 2, 3, 4})
                    for (Byte v : {1, 2})
                    {
                        const auto image = compare(color(h, v, separate, direct));
                        const Bytes first = direct ? Bytes{160, 168, 176} : Bytes{227, 112, 231};
                        require(image.width == 71 && image.height == 37 &&
                                std::equal(first.begin(), first.end(), image.rgb.begin()), "color transform");
                    }
        // Roll through the three MCU rows several times. A late Adobe
        // marker must still select RGB after all entropy bytes are consumed.
        for (int height : {49, 63, 64, 65, 112, 131})
            for (bool direct : {false, true})
                for (Byte h : {1, 2})
                    for (Byte v : {1, 2}) compare(color(h, v, false, direct, 73, height));
    }

    void largeScan()
    {
        // The row length is not a multiple of the IDCT queue capacity.
        // Alternating chroma catches early overwrite and missing tail pixels.
        for (Byte v : {1, 2})
            for (bool restart : {false, true}) compare(color(2, v, false, false, 2017, 1007, restart));
        // Multiple handoffs, a partial last group and a non-vector-width edge.
        constexpr std::size_t width = 2003, height = 1007;
        constexpr auto blocks = ((width + 15) / 16) * ((height + 15) / 16) * 6;
        auto out = header(192, {8, Byte(height >> 8), Byte(height), Byte(width >> 8), Byte(width),
                                3, 1, 34, 0, 2, 17, 0, 3, 17, 0});
        huffman(out, 0, 1, 0);
        huffman(out, 16, 1, 0);
        segment(out, 218, {3, 1, 0, 2, 0, 3, 0, 0, 63, 0});
        out.insert(out.end(), (blocks + 3) / 4, 0);
        out.insert(out.end(), {255, 217});
        const auto rgb = compare(out);
        require(rgb.width == width && rgb.height == height &&
                std::all_of(rgb.rgb.begin(), rgb.rgb.end(), [](Byte x) { return x == 128; }),
                "incomplete or overlapping large JPEG reconstruction");
        // The public working-budget boundary is independent of strip eligibility.
        DecodeOptions limits;
        limits.maxWorkingBytes = 64 * blocks + width * height * sizeof(float);
        require(decodeGrayImage(out, limits).gray == toGray(rgb).gray, "exact large JPEG budget");
        --limits.maxWorkingBytes;
        bool refused = false;
        try { (void)decodeGrayImage(out, limits); }
        catch (const std::runtime_error&) { refused = true; }
        require(refused, "short JPEG strip bypassed the working budget");
        out.resize(out.size() - 379);
        rejected(out);
    }
} // namespace

int main()
{
    try
    {
        entropyCases();
        colorCases();
        largeScan();
        std::cout << "JPEG entropy, restart, progressive scans, sampling and grayscale passed\n";
        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
