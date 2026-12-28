#include <algorithm>
#include <string>
#include <thread>

#include "jpeg.h"

namespace plamatch::detail::jpeg
{
    void Decoder::quantization(std::span<const std::uint8_t> payload)
    {
        Bytes bytes(payload);
        while (bytes.remaining())
        {
            const auto info = bytes.byte();
            const unsigned index = info & 15, precision = info >> 4;
            if (index > 3 || precision > 1)
            {
                throw std::runtime_error("invalid JPEG quantization table");
            }
            for (unsigned i = 0; i < 64; ++i)
            {
                const unsigned value = precision ? bytes.be16() : bytes.byte();
                if (value == 0)
                {
                    throw std::runtime_error("zero JPEG quantizer");
                }
                _quant[index][zigzag[i]] = value;
            }
            _quantReady[index] = true;
        }
    }

    void Decoder::huffman(std::span<const std::uint8_t> payload)
    {
        Bytes bytes(payload);
        while (bytes.remaining())
        {
            const auto info = bytes.byte();
            if ((info & 15) > 3 || (info >> 4) > 1)
            {
                throw std::runtime_error("invalid JPEG Huffman table");
            }
            auto& table = (info >> 4) ? _ac[info & 15] : _dc[info & 15];
            unsigned total = 0;
            int left = 1;
            for (unsigned length = 1; length <= 16; ++length)
            {
                table.counts[length] = bytes.byte();
                total += table.counts[length];
                left = 2 * left - static_cast<int>(table.counts[length]);
                if (left < 0)
                {
                    throw std::runtime_error("oversubscribed JPEG Huffman tree");
                }
            }
            if (total == 0 || total > 256 || left == 0)
            {
                throw std::runtime_error("invalid JPEG Huffman code space");
            }
            table.values.clear();
            for (unsigned i = 0; i < total; ++i)
            {
                table.values.push_back(bytes.byte());
            }
            table.prepare();
        }
    }

    void Decoder::frame(std::span<const std::uint8_t> payload, bool progressive, std::size_t pixelBytes)
    {
        if (_frameReady)
        {
            throw std::runtime_error("multiple JPEG frames unsupported");
        }
        Bytes bytes(payload);
        if (bytes.byte() != 8)
        {
            throw std::runtime_error("only 8-bit JPEG sample precision is supported");
        }
        _height = bytes.be16();
        _width = bytes.be16();
        checkImageSize(_width, _height, _options);
        // A sequential scan budgets the output alongside its sample planes.
        // Progressive scans need that space for coefficients during parsing.
        if (progressive || _gray.capacity() != _width * _height)
            std::vector<float>().swap(_gray);
        const unsigned count = bytes.byte();
        if (count != 1 && count != 3)
        {
            throw std::runtime_error("only grayscale and RGB/YCbCr JPEG are supported");
        }
        _components.resize(count);
        for (auto& component : _components)
        {
            component.id = bytes.byte();
            const auto sampling = bytes.byte();
            component.h = sampling >> 4;
            component.v = sampling & 15;
            component.quant = bytes.byte();
            if (component.h == 0 || component.v == 0 || component.h > 4 || component.v > 4 || component.quant > 3)
            {
                throw std::runtime_error("invalid JPEG component sampling");
            }
            _maxH = std::max(_maxH, component.h);
            _maxV = std::max(_maxV, component.v);
        }
        for (std::size_t i = 0; i < count; ++i)
        {
            for (std::size_t j = 0; j < i; ++j)
            {
                if (_components[i].id == _components[j].id)
                {
                    throw std::runtime_error("duplicate JPEG component");
                }
            }
        }
        if (bytes.remaining() != 0)
        {
            throw std::runtime_error("invalid JPEG frame length");
        }
        _mcuCols = (_width + 8 * _maxH - 1) / (8 * _maxH);
        _mcuRows = (_height + 8 * _maxV - 1) / (8 * _maxV);
        std::size_t planes = 0;
        for (auto& component : _components)
        {
            if (_maxH % component.h || _maxV % component.v)
            {
                throw std::runtime_error("fractional JPEG sampling unsupported");
            }
            component.cols = _mcuCols * component.h;
            component.rows = _mcuRows * component.v;
            component.actualCols = (_width * component.h + 8 * _maxH - 1) / (8 * _maxH);
            component.actualRows = (_height * component.v + 8 * _maxV - 1) / (8 * _maxV);
            const auto storage = checkedProduct(checkedProduct(component.cols, component.rows), 64);
            if (storage > _options.maxWorkingBytes - planes)
                throw std::runtime_error("JPEG sample buffers exceed maxWorkingBytes");
            planes += storage;
        }
        // Sequential scans reconstruct blocks immediately. Progressive coefficient
        // planes are released before allocating the final RGB8 or float raster.
        const auto available = _options.maxWorkingBytes - planes;
        if (checkedProduct(checkedProduct(_width, _height), pixelBytes) > available ||
            (progressive && planes > available / sizeof(int)))
            throw std::runtime_error("JPEG output or coefficient buffers exceed maxWorkingBytes");
        // Wait for the first scan header to determine whether a sequential
        // image can use a few MCU rows instead of full-size sample planes.
        if (progressive)
            for (auto& component : _components) component.coefficients.resize(component.cols * component.rows);
        if (_width * _height >= parallelPixels)
        {
            // Large batches already parallelize across files. Leave spare cores
            // for concurrent feature extraction and avoid nested thread bursts.
            const auto share = std::thread::hardware_concurrency() / concurrentFiles;
            _workers = std::clamp<std::size_t>(share / 4, 1, 4);
        }
        _frameReady = true;
        _progressive = progressive;
    }

    void Decoder::parse(std::size_t pixelBytes)
    {
        if (_stream.be16() != 0xFFD8)
        {
            throw std::runtime_error("invalid JPEG SOI");
        }
        while (_stream.remaining())
        {
            if (_stream.byte() != 255)
            {
                throw std::runtime_error("expected JPEG marker");
            }
            unsigned marker;
            do
            {
                marker = _stream.byte();
            } while (marker == 255);
            if (marker == 217)
            {
                if (!_scanned)
                {
                    throw std::runtime_error("JPEG has no image scan");
                }
                for (const auto& component : _components)
                {
                    if (component.progression[0] < 0)
                    {
                        throw std::runtime_error("JPEG component has no DC scan");
                    }
                }
                if (_adobeTransform > 1)
                {
                    throw std::runtime_error("unsupported JPEG Adobe colour transform");
                }
                if (_progressive)
                {
                    for (auto& component : _components)
                    {
                        component.samples.resize(component.coefficients.size() * 64);
                        for (std::size_t y = 0; y < component.rows; ++y)
                            for (std::size_t x = 0; x < component.cols; ++x)
                                component.reconstruct(x, y, component.coefficients[y * component.cols + x]);
                        std::vector<Block>().swap(component.coefficients);
                    }
                }
                return;
            }
            if (marker == 0 || marker == 216 || (marker >= 208 && marker <= 215) || marker == 1)
            {
                throw std::runtime_error("unexpected standalone JPEG marker");
            }
            const auto length = _stream.be16();
            if (length < 2)
            {
                throw std::runtime_error("invalid JPEG segment length");
            }
            const auto payload = _stream.take(length - 2);
            switch (marker)
            {
            case 192:
            case 193:
            case 194:
                frame(payload, marker == 194, pixelBytes);
                break;
            case 196:
                huffman(payload);
                break;
            case 219:
                quantization(payload);
                break;
            case 221:
                if (payload.size() != 2)
                {
                    throw std::runtime_error("invalid JPEG restart interval");
                }
                _restart = (unsigned(payload[0]) << 8) | payload[1];
                break;
            case 218:
                scan(payload);
                _scanned = true;
                break;
            case 238:
                if (payload.size() >= 12 && std::equal(payload.begin(), payload.begin() + 5, "Adobe"))
                {
                    _adobeTransform = payload[11];
                }
                break;
            default:
                if (!((marker >= 224 && marker <= 239) || marker == 254))
                {
                    throw std::runtime_error("unsupported JPEG coding marker: " + std::to_string(marker));
                }
            }
        }
        throw std::runtime_error("JPEG EOI missing");
    }
} // namespace plamatch::detail::jpeg
