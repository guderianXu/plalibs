#include <algorithm>
#include <cctype>
#include <cstring>
#include <new>
#include <optional>

#include "detail/raster.h"
#include "detail/tiff_metadata.h"

namespace placv
{
    namespace
    {
        template <typename Function> decltype(auto) withFileError(detail::File& file, Function&& function)
        {
            try
            {
                return function();
            }
            catch (const ImageReadError&)
            {
                throw;
            }
            catch (const ResourceError& error)
            {
                file.fail(IoErrorCode::ResourceLimit, error.what());
            }
            catch (const std::bad_alloc&)
            {
                file.fail(IoErrorCode::ResourceLimit, "Image memory allocation failed");
            }
            catch (const std::length_error&)
            {
                file.fail(IoErrorCode::ResourceLimit, "Image storage exceeds container size limits");
            }
            catch (const std::exception& error)
            {
                std::string text = error.what();
                std::transform(text.begin(),
                               text.end(),
                               text.begin(),
                               [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                const auto code = text.find("unsupported") != std::string::npos ? IoErrorCode::UnsupportedFormat
                                  : text.find("truncated") != std::string::npos ? IoErrorCode::TruncatedData
                                  : text.find("budget") != std::string::npos ||
                                          text.find("limit") != std::string::npos ||
                                          text.find("overflow") != std::string::npos
                                      ? IoErrorCode::ResourceLimit
                                      : IoErrorCode::InvalidData;
                file.fail(code, error.what());
            }
        }
    } // namespace

    class ImageReader::Impl
    {
    public:
        Impl(const std::filesystem::path& path, ImageReadOptions options) : _file(path), _options(std::move(options))
        {
            if (_options.maxHeaderBytes == 0 || _options.maxWorkingBytes == 0)
            {
                throw ArgumentError("Image header and working budgets must be positive");
            }
            _raster = withFileError(
                _file,
                [&]
                {
                    if (_options.tiffOverview)
                    {
                        if (_options.raw)
                        {
                            throw ArgumentError("RAW and TIFF overview selection are mutually exclusive");
                        }
                        return detail::parseTiff(_file, _options);
                    }
                    if (_options.raw)
                    {
                        return detail::parseRaw(_file, *_options.raw);
                    }
                    const auto prefix =
                        _file.read(0, static_cast<std::size_t>(std::min<std::uint64_t>(_file.size(), 8)));
                    if (prefix.size() < 2)
                    {
                        _file.fail(IoErrorCode::TruncatedData, "Image signature is truncated");
                    }
                    if (prefix[0] == 'P')
                    {
                        return detail::parsePnm(_file, _options);
                    }
                    if (prefix[0] == 'B' && prefix[1] == 'M')
                    {
                        return detail::parseBmp(_file, _options);
                    }
                    if (prefix[0] == 137 && prefix[1] == 'P')
                    {
                        return detail::parsePng(_file, _options);
                    }
                    if (prefix[0] == 255 && prefix[1] == 216)
                    {
                        return detail::parseJpeg(_file, _options);
                    }
                    if ((prefix[0] == 'I' && prefix[1] == 'I') || (prefix[0] == 'M' && prefix[1] == 'M'))
                    {
                        return detail::parseTiff(_file, _options);
                    }
                    _file.fail(
                        IoErrorCode::UnsupportedFormat,
                        "Unsupported image signature; expected PNG/JPEG/TIFF/BMP/PNM/PFM, or explicit RAW options");
                });
            _raster.metadata.sourcePath = path;
            if (!_raster.metadata.bands.empty() && _raster.metadata.bands.size() != _raster.info.bands)
            {
                _file.fail(IoErrorCode::InvalidData, "Band metadata count does not match image");
            }
        }

        const ImageInfo& info() const noexcept
        {
            return _raster.info;
        }
        const ImageMetadata& metadata() const noexcept
        {
            return _raster.metadata;
        }
        void read(ImageRegion region, Image& destination)
        {
            ImageView::validateRegion(_raster.info, region);
            withFileError(
                _file,
                [&]() -> void
                {
                    ImageInfo info = _raster.info;
                    info.width = region.width;
                    info.height = region.height;
                    if (info.byteCount() > _options.maxDecodedBytes)
                    {
                        _file.fail(IoErrorCode::ResourceLimit,
                                   "Image output exceeds maxDecodedBytes; use a smaller window or increase the limit");
                    }
                    const bool compressed =
                        _raster.kind == detail::RasterKind::Png || _raster.kind == detail::RasterKind::Jpeg;
                    const bool whole = region.x == 0 && region.y == 0 && region.width == _raster.info.width &&
                                       region.height == _raster.info.height;
                    std::size_t minimum_work = info.byteCount();
                    if (compressed)
                    {
                        if (_raster.info.byteCount() > _options.maxDecodedBytes)
                        {
                            _file.fail(IoErrorCode::ResourceLimit, "PNG/JPEG full decode exceeds maxDecodedBytes");
                        }
                        if (_file.size() > _options.maxInputBytes || _file.size() > _options.maxWorkingBytes)
                        {
                            _file.fail(IoErrorCode::ResourceLimit, "Encoded image exceeds input/working budget");
                        }
                        if (!whole)
                        {
                            const std::size_t full_bytes = _raster.info.byteCount();
                            if (full_bytes > _options.maxWorkingBytes ||
                                minimum_work > _options.maxWorkingBytes - full_bytes)
                            {
                                _file.fail(IoErrorCode::ResourceLimit, "PNG/JPEG crop exceeds working budget");
                            }
                            minimum_work += full_bytes;
                        }
                        const std::size_t encoded_bytes = static_cast<std::size_t>(_file.size());
                        if (minimum_work > _options.maxWorkingBytes - encoded_bytes)
                        {
                            _file.fail(IoErrorCode::ResourceLimit, "Encoded image and output exceed working budget");
                        }
                    }
                    if (minimum_work > _options.maxWorkingBytes)
                    {
                        _file.fail(IoErrorCode::ResourceLimit, "Output exceeds working budget");
                    }
                    ImageMetadata metadata =
                        compressed && whole ? _raster.metadata : detail::windowMetadata(_raster, region);
                    const bool reuse = destination.info() == info;
                    std::optional<Image> replacement;
                    if (!reuse)
                    {
                        replacement.emplace(info);
                    }
                    Image& result = reuse ? destination : *replacement;
                    try
                    {
                        if (_raster.kind == detail::RasterKind::Tiff)
                        {
                            detail::readTiff(_file, _raster, region, _options, result);
                        }
                        else if (_raster.kind == detail::RasterKind::AsciiPnm)
                        {
                            detail::readPnmText(_file, _raster, region, _options, result);
                        }
                        else if (!compressed)
                        {
                            detail::readBinary(_file, _raster, region, _options, result);
                        }
                        else if (whole)
                        {
                            detail::readCompressed(_file, _raster, _options, result);
                        }
                        else
                        {
                            Image full(_raster.info);
                            ImageReadOptions decode_options = _options;
                            decode_options.maxWorkingBytes -= info.byteCount();
                            detail::readCompressed(_file, _raster, decode_options, full);
                            const std::size_t pixel_bytes = info.bands * pixelTypeSize(info.pixelType);
                            for (std::size_t y = 0; y < info.height; ++y)
                            {
                                std::memcpy(result.bytes().data() + y * info.rowBytes(),
                                            full.bytes().data() + (region.y + y) * full.rowStrideBytes() +
                                                region.x * pixel_bytes,
                                            info.rowBytes());
                            }
                        }
                        result.setMetadata(std::move(metadata));
                    }
                    catch (...)
                    {
                        if (reuse)
                        {
                            destination.create(info);
                        }
                        throw;
                    }
                    if (!reuse)
                    {
                        destination = std::move(*replacement);
                    }
                });
        }

    private:
        detail::File _file;
        ImageReadOptions _options;
        detail::Raster _raster;
    };

    ImageReader::ImageReader(const std::filesystem::path& path, ImageReadOptions options)
        : _impl(std::make_unique<Impl>(path, std::move(options)))
    {
    }
    ImageReader::~ImageReader() = default;
    ImageReader::ImageReader(ImageReader&&) noexcept = default;
    ImageReader& ImageReader::operator=(ImageReader&&) noexcept = default;
    const ImageInfo& ImageReader::info() const
    {
        if (!_impl)
        {
            throw StateError("ImageReader has been moved from");
        }
        return _impl->info();
    }
    const ImageMetadata& ImageReader::metadata() const
    {
        if (!_impl)
        {
            throw StateError("ImageReader has been moved from");
        }
        return _impl->metadata();
    }
    Image ImageReader::read()
    {
        Image output;
        read(output);
        return output;
    }
    void ImageReader::read(Image& destination)
    {
        const ImageInfo& shape = info();
        readWindow(destination, {0, 0, shape.width, shape.height});
    }
    Image ImageReader::readWindow(ImageRegion region)
    {
        Image output;
        readWindow(output, region);
        return output;
    }
    void ImageReader::readWindow(Image& destination, ImageRegion region)
    {
        if (!_impl)
        {
            throw StateError("ImageReader has been moved from");
        }
        _impl->read(region, destination);
    }
    std::vector<Size> readTiffOverviews(const std::filesystem::path& path, std::size_t maxHeaderBytes)
    {
        detail::File file(path);
        return withFileError(file, [&]
        {
            ImageReadOptions options;
            options.maxHeaderBytes = maxHeaderBytes;
            std::vector<Size> sizes;
            for (const auto& level : detail::overviewDirectories(file, options))
            {
                sizes.push_back(level.size);
            }
            return sizes;
        });
    }

    std::optional<GeoTiffMetadata> readGeoTiffMetadata(const std::filesystem::path& path,
                                                      std::size_t max_header_bytes)
    {
        if (max_header_bytes == 0)
        {
            throw ArgumentError("GeoTIFF header budget must be positive");
        }
        ImageReadOptions options;
        options.maxHeaderBytes = max_header_bytes;
        detail::File file(path);
        return withFileError(file,
                             [&]() -> std::optional<GeoTiffMetadata>
                             {
                                 detail::TiffDirectory directory(file, options);
                                 return detail::readGeoTiffTags(directory);
                             });
    }

    ImageInfo readImageInfo(const std::filesystem::path& path, ImageReadOptions options)
    {
        return ImageReader(path, std::move(options)).info();
    }
    Image readImage(const std::filesystem::path& path, ImageReadOptions options)
    {
        Image output;
        readImage(path, output, std::move(options));
        return output;
    }
    void readImage(const std::filesystem::path& path, Image& destination, ImageReadOptions options)
    {
        ImageReader(path, std::move(options)).read(destination);
    }
    Image readImageWindow(const std::filesystem::path& path, ImageRegion region, ImageReadOptions options)
    {
        Image output;
        readImageWindow(path, output, region, std::move(options));
        return output;
    }
    void
    readImageWindow(const std::filesystem::path& path, Image& destination, ImageRegion region, ImageReadOptions options)
    {
        ImageReader(path, std::move(options)).readWindow(destination, region);
    }
} // namespace placv
