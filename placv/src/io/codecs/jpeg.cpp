// Adapted from the local PlaMatch standalone codec; see docs/CODEC_SOURCES.md.
#include <algorithm>
#include <string>

#include "jpeg.h"

namespace placv::detail::codec::jpeg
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
                throw ComputationError("invalid JPEG quantization table");
            }
            for (unsigned i = 0; i < 64; ++i)
            {
                const unsigned value = precision ? bytes.be16() : bytes.byte();
                if (value == 0)
                {
                    throw ComputationError("zero JPEG quantizer");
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
                throw ComputationError("invalid JPEG Huffman table");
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
                    throw ComputationError("oversubscribed JPEG Huffman tree");
                }
            }
            if (total == 0 || total > 256 || left == 0)
            {
                throw ComputationError("invalid JPEG Huffman code space");
            }
            table.values.clear();
            for (unsigned i = 0; i < total; ++i)
            {
                table.values.push_back(bytes.byte());
            }
            table.ready = true;
        }
    }

    void Decoder::frame(std::span<const std::uint8_t> payload, bool progressive)
    {
        if (_frameReady)
        {
            throw ComputationError("multiple JPEG frames unsupported");
        }
        Bytes bytes(payload);
        if (bytes.byte() != 8)
        {
            throw ComputationError("only 8-bit JPEG sample precision is supported");
        }
        _height = bytes.be16();
        _width = bytes.be16();
        checkImageSize(_width, _height, _options);
        const unsigned count = bytes.byte();
        if (count != 1 && count != 3)
        {
            throw ComputationError("only grayscale and RGB/YCbCr JPEG are supported");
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
                throw ComputationError("invalid JPEG component sampling");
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
                    throw ComputationError("duplicate JPEG component");
                }
            }
        }
        if (bytes.remaining() != 0)
        {
            throw ComputationError("invalid JPEG frame length");
        }
        _mcuCols = (_width + 8 * _maxH - 1) / (8 * _maxH);
        _mcuRows = (_height + 8 * _maxV - 1) / (8 * _maxV);
        _storageBytes = checkedProduct(checkedProduct(_width, _height), 3);
        for (auto& component : _components)
        {
            if (_maxH % component.h || _maxV % component.v)
            {
                throw ComputationError("fractional JPEG sampling unsupported");
            }
            component.cols = _mcuCols * component.h;
            component.rows = _mcuRows * component.v;
            component.actualCols = (_width * component.h + 8 * _maxH - 1) / (8 * _maxH);
            component.actualRows = (_height * component.v + 8 * _maxV - 1) / (8 * _maxV);
            const auto blocks = checkedProduct(component.cols, component.rows);
            const auto storage = checkedProduct(blocks, 64 * (sizeof(int) + 1));
            if (storage > _options.maxWorkingBytes || _storageBytes > _options.maxWorkingBytes - storage)
            {
                throw ComputationError("JPEG coefficient buffers exceed maxWorkingBytes");
            }
            _storageBytes += storage;
            component.coefficients.resize(blocks);
        }
        _frameReady = true;
        _progressive = progressive;
    }

    void Decoder::decode(Image& output)
    {
        if (_stream.be16() != 0xFFD8)
        {
            throw ComputationError("invalid JPEG SOI");
        }
        while (_stream.remaining())
        {
            if (_stream.byte() != 255)
            {
                throw ComputationError("expected JPEG marker");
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
                    throw ComputationError("JPEG has no image scan");
                }
                for (const auto& component : _components)
                {
                    if (component.progression[0] < 0)
                    {
                        throw ComputationError("JPEG component has no DC scan");
                    }
                }
                render(output);
                return;
            }
            if (marker == 0 || marker == 216 || (marker >= 208 && marker <= 215) || marker == 1)
            {
                throw ComputationError("unexpected standalone JPEG marker");
            }
            const auto length = _stream.be16();
            if (length < 2)
            {
                throw ComputationError("invalid JPEG segment length");
            }
            const auto payload = _stream.take(length - 2);
            switch (marker)
            {
            case 192:
            case 193:
            case 194:
                frame(payload, marker == 194);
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
                    throw ComputationError("invalid JPEG restart interval");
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
                    throw ComputationError("unsupported JPEG coding marker: " + std::to_string(marker));
                }
            }
        }
        throw ComputationError("JPEG EOI missing");
    }
} // namespace placv::detail::codec::jpeg

namespace placv::detail::codec
{
    void decodeJpeg(std::span<const std::uint8_t> bytes, const DecodeOptions& options, Image& output)
    {
        jpeg::Decoder(bytes, options).decode(output);
    }
} // namespace placv::detail::codec
