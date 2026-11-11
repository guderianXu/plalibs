#include <limits>
#include <new>

#include "write_common.h"
#include "write_tiff_metadata.h"

namespace placv
{
    namespace
    {
        ImageFormat resolveFormat(const std::filesystem::path& path, ImageFormat requested)
        {
            if (requested != ImageFormat::FromExtension)
            {
                return requested;
            }
            const std::string extension = detail::outputExtension(path);
            if (extension == ".png")
            {
                return ImageFormat::Png;
            }
            if (extension == ".jpg" || extension == ".jpeg" || extension == ".jpe")
            {
                return ImageFormat::Jpeg;
            }
            if (extension == ".tif" || extension == ".tiff")
            {
                return ImageFormat::Tiff;
            }
            if (extension == ".bmp")
            {
                return ImageFormat::Bmp;
            }
            if (extension == ".pnm" || extension == ".pgm" || extension == ".ppm" || extension == ".pbm")
            {
                return ImageFormat::Pnm;
            }
            if (extension == ".pfm")
            {
                return ImageFormat::Pfm;
            }
            if (extension == ".raw")
            {
                return ImageFormat::Raw;
            }
            throw ImageWriteError(IoErrorCode::UnsupportedFormat,
                                  path,
                                  "Unknown output extension; select ImageWriteOptions::format explicitly");
        }
        void validateOutput(const std::filesystem::path& path,
                            ConstImageView image,
                            ImageFormat format,
                            const ImageWriteOptions& options)
        {
            if (image.empty())
            {
                throw ArgumentError("Cannot write an empty image");
            }
            image.info().validate();
            static_cast<void>(detail::littleEndian(options.byteOrder));
            const bool u8 = image.pixelType() == PixelType::UInt8;
            const bool u16 = image.pixelType() == PixelType::UInt16;
            bool supported = false;
            switch (format)
            {
            case ImageFormat::Png:
                supported =
                    (u8 || u16) && image.bands() <= 4 && image.width() <= INT32_MAX && image.height() <= INT32_MAX;
                break;
            case ImageFormat::Jpeg:
                if (options.jpegQuality < 1 || options.jpegQuality > 100)
                {
                    throw ArgumentError("JPEG quality must be in [1,100]");
                }
                supported = u8 && (image.bands() == 1 || image.bands() == 3) && image.width() <= 65535 &&
                            image.height() <= 65535;
                break;
            case ImageFormat::Tiff:
                supported = image.bands() <= 65535;
                break;
            case ImageFormat::Bmp:
            {
                supported = u8 && (image.bands() == 1 || image.bands() == 3) && image.width() <= INT32_MAX &&
                            image.height() <= INT32_MAX;
                if (supported)
                {
                    const std::uint64_t packed = image.width() * static_cast<std::uint64_t>(image.bands());
                    const std::uint64_t stride = (packed + 3) & ~std::uint64_t{3};
                    const std::uint64_t header = image.bands() == 1 ? 1078 : 54;
                    supported = stride <= (UINT32_MAX - header) / image.height();
                }
                break;
            }
            case ImageFormat::Pnm:
            {
                const std::string extension = detail::outputExtension(path);
                supported = (u8 || u16) && (image.bands() == 1 || image.bands() == 3);
                if (extension == ".pgm")
                {
                    supported = supported && image.bands() == 1;
                }
                if (extension == ".ppm")
                {
                    supported = supported && image.bands() == 3;
                }
                if (extension == ".pbm")
                {
                    supported = u8 && image.bands() == 1;
                    if (supported)
                    {
                        for (std::size_t y = 0; y < image.height(); ++y)
                        {
                            for (const std::uint8_t value : image.row<std::uint8_t>(y))
                            {
                                if (value != 0 && value != 255)
                                {
                                    supported = false;
                                }
                            }
                        }
                    }
                }
                break;
            }
            case ImageFormat::Pfm:
                supported = image.pixelType() == PixelType::Float32 && (image.bands() == 1 || image.bands() == 3);
                break;
            case ImageFormat::Raw:
                supported = options.rawLayout == RawLayout::PixelInterleaved ||
                            options.rawLayout == RawLayout::BandSequential ||
                            options.rawLayout == RawLayout::LineInterleaved;
                break;
            default:
                break;
            }
            if (!supported)
            {
                throw ImageWriteError(
                    IoErrorCode::UnsupportedFormat,
                    path,
                    "Output format does not support this pixel type, band count, dimensions or RAW layout");
            }
        }
    } // namespace

    namespace
    {
        void writeWithMetadata(const std::filesystem::path& path,
                               ConstImageView image,
                               const ImageWriteOptions& options,
                               const ImageMetadata* metadata)
        {
            try
            {
                const ImageFormat format = resolveFormat(path, options.format);
                validateOutput(path, image, format, options);
                if (!options.preserveMetadata)
                {
                    metadata = nullptr;
                }
                if (metadata)
                {
                    detail::validateTiffMetadata(*metadata, image.info());
                    if (format != ImageFormat::Tiff && detail::hasTiffSpatialMetadata(*metadata))
                    {
                        throw ImageWriteError(IoErrorCode::UnsupportedFormat,
                                              path,
                                              "Output format cannot retain GeoTIFF/GDAL metadata; choose TIFF or "
                                              "explicitly set preserveMetadata=false");
                    }
                }
                detail::WriteSink sink(path);
                switch (format)
                {
                case ImageFormat::Png:
                    detail::writePng(sink, image);
                    break;
                case ImageFormat::Jpeg:
                    detail::writeJpeg(sink, image, options.jpegQuality);
                    break;
                case ImageFormat::Tiff:
                    detail::writeTiff(
                        sink, image, detail::littleEndian(options.byteOrder), options.forceBigTiff, metadata);
                    break;
                default:
                    detail::writePlain(sink, image, format, options);
                    break;
                }
                sink.finish();
            }
            catch (const ImageWriteError&)
            {
                throw;
            }
            catch (const ResourceError& error)
            {
                throw ImageWriteError(IoErrorCode::ResourceLimit, path, error.what());
            }
            catch (const std::bad_alloc&)
            {
                throw ImageWriteError(IoErrorCode::ResourceLimit, path, "Image encoder memory allocation failed");
            }
            catch (const std::length_error&)
            {
                throw ImageWriteError(
                    IoErrorCode::ResourceLimit, path, "Image encoder buffer exceeds container limits");
            }
            catch (const std::exception& error)
            {
                throw ImageWriteError(IoErrorCode::InvalidData, path, error.what());
            }
        }
    } // namespace

    void writeImage(const std::filesystem::path& path, ConstImageView image, ImageWriteOptions options)
    {
        writeWithMetadata(path, image, options, options.metadata ? &*options.metadata : nullptr);
    }
    void writeImage(const std::filesystem::path& path, const Image& image, ImageWriteOptions options)
    {
        writeWithMetadata(path, image.view(), options, options.metadata ? &*options.metadata : &image.metadata());
    }
} // namespace placv
