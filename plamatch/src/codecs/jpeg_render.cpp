#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../parallel_rows.h"
#include "jpeg.h"
#include "jpeg_simd.h"

namespace plamatch::detail::jpeg
{
    namespace
    {
        std::uint8_t clampSample(double value)
        {
            return static_cast<std::uint8_t>(std::clamp(std::lround(value), 0L, 255L));
        }

        template<class T>
        void store(T* dst, std::size_t x, std::uint8_t r, std::uint8_t g, std::uint8_t b)
        {
            if constexpr (std::is_same_v<T, float>)
                dst[x] = grayFromRgb(r, g, b);
            else
            {
                dst[3 * x] = r;
                dst[3 * x + 1] = g;
                dst[3 * x + 2] = b;
            }
        }

        template<class T>
        void convert(T* dst, std::size_t x, double luma, double cb, double cr)
        {
            const auto r = clampSample(luma + 1.402 * cr);
            const auto g = clampSample(luma - 0.344136 * cb - 0.714136 * cr);
            const auto b = clampSample(luma + 1.772 * cb);
            store(dst, x, r, g, b);
        }

        // Centre-aligned 2:1 upsampling weights are exactly 3/4 and 1/4.
        // Clamp to the padded component raster, as for general JPEG sampling.
        struct Chroma
        {
            const std::uint8_t* center;
            const std::uint8_t* neighbor;
            std::size_t width;

            Chroma(const Component& c, std::size_t y, bool halfHeight, bool strips = false)
            {
                width = c.cols * 8;
                const auto row = halfHeight ? y / 2 : y;
                const auto other = y % 2 ? std::min(row + 1, 8 * c.rows - 1) : (row ? row - 1 : 0);
                const auto line = [&](std::size_t r)
                {
                    return c.samples.data() + (strips ? r % (stripRows * 8 * c.v) : r) * width;
                };
                center = line(row);
                neighbor = halfHeight ? line(other) : center;
            }

            double at(std::size_t x, bool halfWidth) const
            {
                const auto i = halfWidth ? x / 2 : x;
                const auto a = 3 * center[i] + neighbor[i];
                if (!halfWidth) return 0.25 * a - 128;
                const auto j = x % 2 ? std::min(i + 1, width - 1) : (i ? i - 1 : 0);
                return 0.0625 * (3 * a + 3 * center[j] + neighbor[j]) - 128;
            }
        };

#if defined(PLAMATCH_X86_SIMD)
        PLAMATCH_AVX512_INLINE __m512d load8(const std::uint8_t* p)
        {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
            return _mm512_cvtepi32_pd(_mm512_castsi512_si256(_mm512_cvtepu8_epi32(bytes)));
        }

        template<bool HalfWidth, bool HalfHeight>
        PLAMATCH_AVX512_INLINE __m512d chroma8(const Chroma& line, std::size_t x)
        {
            const auto i = HalfWidth ? x / 2 - 1 : x;
            auto v = load8(line.center + i);
            if constexpr (HalfHeight)
                v = _mm512_add_pd(_mm512_mul_pd(v, _mm512_set1_pd(0.75)),
                                  _mm512_mul_pd(load8(line.neighbor + i), _mm512_set1_pd(0.25)));
            if constexpr (HalfWidth)
            {
                const auto a = _mm512_permutexvar_pd(_mm512_setr_epi64(1, 1, 2, 2, 3, 3, 4, 4), v);
                const auto b = _mm512_permutexvar_pd(_mm512_setr_epi64(0, 2, 1, 3, 2, 4, 3, 5), v);
                v = _mm512_add_pd(_mm512_mul_pd(a, _mm512_set1_pd(0.75)), _mm512_mul_pd(b, _mm512_set1_pd(0.25)));
            }
            return _mm512_sub_pd(v, _mm512_set1_pd(128));
        }

        PLAMATCH_AVX512_INLINE void store8(float* dst, std::size_t x, __m256i r, __m256i g, __m256i b)
        {
            // Match toGray, including its shortcut for equal RGB8 components.
            const auto scale = _mm256_set1_ps(255);
            const auto red = _mm256_div_ps(_mm256_cvtepi32_ps(r), scale);
            const auto green = _mm256_div_ps(_mm256_cvtepi32_ps(g), scale);
            const auto blue = _mm256_div_ps(_mm256_cvtepi32_ps(b), scale);
            const auto mono = _mm256_and_ps(_mm256_cmp_ps(red, green, _CMP_EQ_OQ),
                                            _mm256_cmp_ps(red, blue, _CMP_EQ_OQ));
            auto gray = _mm256_add_ps(_mm256_mul_ps(red, _mm256_set1_ps(0.299F)),
                                      _mm256_mul_ps(green, _mm256_set1_ps(0.587F)));
            gray = _mm256_add_ps(gray, _mm256_mul_ps(blue, _mm256_set1_ps(0.114F)));
            _mm256_storeu_ps(dst + x, _mm256_blendv_ps(gray, red, mono));
        }

        PLAMATCH_AVX512_INLINE void store8(std::uint8_t* dst, std::size_t x, __m256i r, __m256i g, __m256i b)
        {
            const auto rg = _mm512_inserti64x4(_mm512_castsi256_si512(r), g, 1);
            const auto blue = _mm512_castsi256_si512(b);
            const auto first = _mm512_setr_epi32(0, 8, 16, 1, 9, 17, 2, 10, 18, 3, 11, 19, 4, 12, 20, 5);
            const auto last = _mm512_setr_epi32(13, 21, 6, 14, 22, 7, 15, 23, 0, 0, 0, 0, 0, 0, 0, 0);
            auto* p = dst + 3 * x;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p),
                             _mm512_cvtepi32_epi8(_mm512_permutex2var_epi32(rg, first, blue)));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(p + 16),
                             _mm512_cvtepi32_epi8(_mm512_permutex2var_epi32(rg, last, blue)));
        }

        template<bool HalfWidth, bool HalfHeight, class T>
        PLAMATCH_AVX512 std::size_t vectorRow(T* dst, const std::uint8_t* luma, const Chroma& cb, const Chroma& cr,
                                              std::size_t x, std::size_t width)
        {
            for (; x + 8 <= width && (!HalfWidth || x / 2 + 7 <= cb.width); x += 8)
            {
                const auto y = load8(luma + x);
                const auto u = chroma8<HalfWidth, HalfHeight>(cb, x);
                const auto v = chroma8<HalfWidth, HalfHeight>(cr, x);
                const auto r = _mm512_add_pd(y, _mm512_mul_pd(v, _mm512_set1_pd(1.402)));
                const auto g = _mm512_sub_pd(_mm512_sub_pd(y, _mm512_mul_pd(u, _mm512_set1_pd(0.344136))),
                                             _mm512_mul_pd(v, _mm512_set1_pd(0.714136)));
                const auto b = _mm512_add_pd(y, _mm512_mul_pd(u, _mm512_set1_pd(1.772)));
                store8(dst, x, roundedSamples(r), roundedSamples(g), roundedSamples(b));
            }
            return x;
        }
#endif

        template<class T>
        void colorRow(T* dst, std::size_t width, const std::uint8_t* luma, const Chroma& cb, const Chroma& cr,
                      bool halfWidth, bool halfHeight)
        {
            std::size_t x = 0;
#if defined(PLAMATCH_X86_SIMD)
            if (width >= 16 && cpuFeatures().avx512)
            {
                // The left pair has a repeated edge sample. Leave the right
                // edge to the same scalar code when a full load would cross it.
                if (halfWidth)
                    for (; x < 2; ++x)
                        convert(dst, x, luma[x], cb.at(x, true), cr.at(x, true));
                const auto run = halfWidth ? (halfHeight ? vectorRow<true, true, T> : vectorRow<true, false, T>)
                                           : (halfHeight ? vectorRow<false, true, T> : vectorRow<false, false, T>);
                x = run(dst, luma, cb, cr, x, width);
            }
#else
            (void)halfHeight;
#endif
            for (; x < width; ++x)
                convert(dst, x, luma[x], cb.at(x, halfWidth), cr.at(x, halfWidth));
        }

        double sample(const Component& component, double x, double y)
        {
            const auto width = component.cols * 8, height = component.rows * 8;
            x = std::clamp(x, 0.0, static_cast<double>(width - 1));
            y = std::clamp(y, 0.0, static_cast<double>(height - 1));
            const auto a = static_cast<std::size_t>(x), b = static_cast<std::size_t>(y);
            const auto c = std::min(a + 1, width - 1), d = std::min(b + 1, height - 1);
            const double fx = x - a, fy = y - b;
            return (1 - fy) * ((1 - fx) * component.samples[b * width + a] + fx * component.samples[b * width + c]) +
                   fy * ((1 - fx) * component.samples[d * width + a] + fx * component.samples[d * width + c]);
        }
    } // namespace

    void Decoder::prepareSamples(bool interleaved, std::size_t queueBytes)
    {
        if (_grayOutput && interleaved && _mcuRows > stripRows && _adobeTransform != 0)
        {
            const auto& a = _components[0];
            const auto& b = _components[1];
            const auto& c = _components[2];
            const auto bytes = _stream.rest();
            constexpr std::uint8_t adobe[]{255, 238};
            // A later APP14 may still switch the colour transform to RGB.
            _strips = a.h == _maxH && a.v == _maxV && b.h == c.h && b.v == c.v &&
                      _maxH / b.h <= 2 && _maxV / b.v <= 2 &&
                      !(a.id == 'R' && b.id == 'G' && c.id == 'B') &&
                      std::search(bytes.begin(), bytes.end(), adobe, adobe + 2) == bytes.end();
        }
        // The frame checks account for the full sample planes and the output.
        // A live output plus an IDCT queue must fit at the same time, too.
        if (_grayOutput && queueBytes)
        {
            const auto available = _options.maxWorkingBytes - _width * _height * sizeof(float);
            std::size_t planes = 0;
            for (const auto& c : _components) planes += (_strips ? stripRows * c.v : c.rows) * c.cols * 64;
            if (queueBytes > available - planes)
            {
                _strips = false;
                std::vector<float>().swap(_gray);
            }
        }
        if (_strips) _gray.resize(_width * _height);
        for (auto& c : _components)
        {
            // Unvisited padding in a non-interleaved scan represents zero DCT.
            const auto rows = _strips ? stripRows * c.v : c.rows;
            c.samples.resize(rows * c.cols * 64, 128);
        }
    }

    void Decoder::renderStrip(std::size_t index)
    {
        const auto& a = _components[0];
        const auto& b = _components[1];
        const auto& c = _components[2];
        const bool halfHeight = b.v < _maxV;
        const auto lines = 8 * _maxV;
        const auto end = std::min(_height, (index + 1) * lines);
        for (auto y = index * lines; y < end; ++y)
        {
            const auto* row = a.samples.data() + (y % (stripRows * lines)) * a.cols * 8;
            colorRow(_gray.data() + y * _width, _width, row, Chroma(b, y, halfHeight, true),
                     Chroma(c, y, halfHeight, true), b.h < _maxH, halfHeight);
        }
    }

    template<class Output>
    Output Decoder::decode()
    {
        constexpr bool gray = std::is_same_v<Output, GrayImage>;
        _grayOutput = gray;
        parse(gray ? sizeof(float) : 3);
        Output output;
        output.width = _width;
        output.height = _height;
        using T = std::conditional_t<gray, float, std::uint8_t>;
        const auto stride = _width * (gray ? 1 : 3);
        T* dst;
        if constexpr (gray)
        {
            output.gray = std::move(_gray);
            if (_strips) return output;
            output.gray.resize(stride * _height);
            dst = output.gray.data();
        }
        else
        {
            output.rgb.resize(stride * _height);
            dst = output.rgb.data();
        }

        const auto& a = _components[0];
        if (_components.size() == 1)
        {
            for (std::size_t y = 0; y < _height; ++y, dst += stride)
            {
                const auto* row = a.samples.data() + y * a.cols * 8;
                for (std::size_t x = 0; x < _width; ++x)
                    store(dst, x, row[x], row[x], row[x]);
            }
            return output;
        }
        const auto& b = _components[1];
        const auto& c = _components[2];
        const bool rgb = _adobeTransform == 0 || (a.id == 'R' && b.id == 'G' && c.id == 'B');
        const bool common = a.h == _maxH && a.v == _maxV && b.h == c.h && b.v == c.v &&
                            _maxH / b.h <= 2 && _maxV / b.v <= 2;
        parallelRows(_height, _workers, [&](std::size_t, std::size_t first, std::size_t last)
        {
            auto* row = dst + first * stride;
            for (std::size_t y = first; y < last; ++y, row += stride)
            {
                if (common && !rgb)
                {
                    const bool halfHeight = b.v < _maxV;
                    colorRow(row, _width, a.samples.data() + y * a.cols * 8, Chroma(b, y, halfHeight),
                             Chroma(c, y, halfHeight), b.h < _maxH, halfHeight);
                    continue;
                }
                if (common && b.h == _maxH && b.v == _maxV)
                {
                    const auto offset = y * a.cols * 8;
                    for (std::size_t x = 0; x < _width; ++x)
                        store(row, x, a.samples[offset + x], b.samples[offset + x], c.samples[offset + x]);
                    continue;
                }
                // Uncommon component layouts retain general bilinear sampling.
                for (std::size_t x = 0; x < _width; ++x)
                {
                    const auto at = [&](const Component& plane)
                    {
                        return sample(plane, (x + 0.5) * plane.h / _maxH - 0.5, (y + 0.5) * plane.v / _maxV - 0.5);
                    };
                    if (rgb)
                        store(row, x, clampSample(at(a)), clampSample(at(b)), clampSample(at(c)));
                    else
                        convert(row, x, at(a), at(b) - 128, at(c) - 128);
                }
            }
        });
        return output;
    }
} // namespace plamatch::detail::jpeg

namespace plamatch::detail
{
    Image decodeJpeg(std::span<const std::uint8_t> bytes, const DecodeOptions& options)
    {
        return jpeg::Decoder(bytes, options).decode<Image>();
    }

    GrayImage decodeGrayJpeg(std::span<const std::uint8_t> bytes, const DecodeOptions& options,
                             std::vector<float> reusable)
    {
        return jpeg::Decoder(bytes, options, std::move(reusable)).decode<GrayImage>();
    }
} // namespace plamatch::detail
