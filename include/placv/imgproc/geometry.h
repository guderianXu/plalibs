#pragma once

#include <vector>

#include "placv/core/image.h"
#include "placv/core/detail/image_input.h"
#include "placv/imgproc/transform.h"
#include "placv/imgproc/types.h"

namespace placv
{
    // Absolute source x/y coordinates, one Float32/64 band per map, same map sizes.
    // Nonfinite coordinates use options.borderValue. Input images precede destination.
    Image remap(ConstImageView source, ConstImageView map_x, ConstImageView map_y, const WarpOptions& options = {});
    void remap(ConstImageView source,
               ConstImageView map_x,
               ConstImageView map_y,
               ImageView destination,
               const WarpOptions& options = {});
    void remap(ConstImageView source,
               ConstImageView map_x,
               ConstImageView map_y,
               Image& destination,
               const WarpOptions& options = {});

    // Forward source -> destination transform; sampling inverts it internally.
    // Returned/owning output uses size; explicit views determine their own size.
    // Singular/nonfinite transforms are rejected before any output writes.
    Image
    warpAffine(ConstImageView source, const AffineTransform& transform, Size size, const WarpOptions& options = {});
    void warpAffine(ConstImageView source,
                    ImageView destination,
                    const AffineTransform& transform,
                    const WarpOptions& options = {});
    void warpAffine(ConstImageView source,
                    Image& destination,
                    const AffineTransform& transform,
                    Size size,
                    const WarpOptions& options = {});
    Image warpPerspective(ConstImageView source,
                          const PerspectiveTransform& transform,
                          Size size,
                          const WarpOptions& options = {});
    void warpPerspective(ConstImageView source,
                         ImageView destination,
                         const PerspectiveTransform& transform,
                         const WarpOptions& options = {});
    void warpPerspective(ConstImageView source,
                         Image& destination,
                         const PerspectiveTransform& transform,
                         Size size,
                         const WarpOptions& options = {});

    // Fixed binomial [1,4,6,4,1] filter, sample at source (2x,2y), ceil-half sizes.
    Image pyrDown(ConstImageView source, BorderMode border = BorderMode::Reflect101);
    void pyrDown(ConstImageView source, ImageView destination, BorderMode border = BorderMode::Reflect101);
    void pyrDown(ConstImageView source, Image& destination, BorderMode border = BorderMode::Reflect101);
    // Zero insertion reconstruction, Reflect101 border. Each zero dimension selects 2*source.
    // Explicit dimensions may differ from 2*source by one.
    Image pyrUp(ConstImageView source, Size size = {});
    void pyrUp(ConstImageView source, ImageView destination);
    void pyrUp(ConstImageView source, Image& destination, Size size = {});
    // levels includes the independently copied original; stops at 1x1 without duplicates.
    std::vector<Image>
    buildGaussianPyramid(ConstImageView source, std::size_t levels = 4, BorderMode border = BorderMode::Reflect101);

    inline Image
    warpAffine(const Image&& source, const AffineTransform& transform, Size size, const WarpOptions& options = {})
    {
        return warpAffine(source.view(), transform, size, options);
    }
    inline Image warpPerspective(const Image&& source,
                                 const PerspectiveTransform& transform,
                                 Size size,
                                 const WarpOptions& options = {})
    {
        return warpPerspective(source.view(), transform, size, options);
    }
    inline Image pyrDown(const Image&& source, BorderMode border = BorderMode::Reflect101)
    {
        return pyrDown(source.view(), border);
    }
    inline Image pyrUp(const Image&& source, Size size = {})
    {
        return pyrUp(source.view(), size);
    }
    inline std::vector<Image>
    buildGaussianPyramid(const Image&& source, std::size_t levels = 4, BorderMode border = BorderMode::Reflect101)
    {
        return buildGaussianPyramid(source.view(), levels, border);
    }

    template <detail::ImageInput Source, detail::ImageInput MapX, detail::ImageInput MapY>
        requires(detail::TemporaryImageInput<Source> || detail::TemporaryImageInput<MapX> ||
                 detail::TemporaryImageInput<MapY>)
    Image remap(Source&& source, MapX&& map_x, MapY&& map_y, const WarpOptions& options = {})
    {
        return remap(detail::inputView(source), detail::inputView(map_x), detail::inputView(map_y), options);
    }
} // namespace placv
