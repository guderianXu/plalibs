#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "placv/core/image.h"
#include "placv/imgproc/geometry.h"

namespace placv
{
    namespace detail
    {
        struct GpuStorage;
        struct GpuAccess;
    } // namespace detail

    /// Synchronous execution options. An unset device chooses device 0 for upload;
    /// resident operations/download infer the source device. An explicit device must
    /// match resident inputs: no implicit migration. Negative indices are invalid.
    /// Future stream selection must preserve completion-on-return; asynchronous
    /// submission will require a separate lifetime/completion contract.
    struct GpuContext
    {
        std::optional<int> deviceIndex;
    };

    /// Move-only, owning GPU image. Pixels remain resident until explicit download().
    /// All operations are synchronous; errors propagate and never fall back to CPU.
    /// No metadata is transferred. GPU storage may promote integer types internally,
    /// preserving every value; info() always describes the logical pixel type.
    class GpuImage
    {
    public:
        GpuImage();
        ~GpuImage();
        GpuImage(GpuImage&&) noexcept;
        GpuImage& operator=(GpuImage&&) noexcept;
        GpuImage(const GpuImage&) = delete;
        GpuImage& operator=(const GpuImage&) = delete;
        bool empty() const noexcept;
        const ImageInfo& info() const noexcept;
        std::size_t width() const noexcept;
        std::size_t height() const noexcept;
        Size size() const noexcept
        {
            const ImageInfo& layout = info();
            return {layout.width, layout.height};
        }
        std::size_t bands() const noexcept;
        PixelType pixelType() const noexcept;
        int deviceIndex() const noexcept; // -1 for an empty image.

    private:
        std::unique_ptr<detail::GpuStorage> _storage;
        friend struct detail::GpuAccess;
    };

    /// Availability query only. CPU-only builds return false; upload/operations throw.
    bool gpuAvailable(int device_index = 0) noexcept;
    GpuImage upload(ConstImageView source, const GpuContext& context = {});
    // Reuse matching layout/device, otherwise allocate and commit after success.
    // The context selects explicit/default device 0, not the destination device.
    // Native storage types copy directly; Int8/Int16/UInt32 use a CPU promotion buffer.
    void upload(ConstImageView source, GpuImage& destination, const GpuContext& context = {});
    inline GpuImage upload(const Image&& source, const GpuContext& context = {})
    {
        return upload(source.view(), context);
    }
    Image download(const GpuImage& source, const GpuContext& context = {});
    // Matching CPU storage is reused. Success clears metadata; a failed transfer into
    // reused storage may leave partial pixels and clears metadata. Parameter/allocation
    // failures before transfer preserve the destination. Transfers are synchronous.
    void download(const GpuImage& source, Image& destination, const GpuContext& context = {});

    // Matching destination storage is reused. In-place operation is rejected;
    // parameter errors preserve the destination. Runtime CUDA failures may leave it partial.
    GpuImage convertTo(
        const GpuImage& source, PixelType type, double scale = 1, double offset = 0, const GpuContext& context = {});
    void convertTo(const GpuImage& source,
                   GpuImage& destination,
                   PixelType type,
                   double scale = 1,
                   double offset = 0,
                   const GpuContext& context = {});
    GpuImage threshold(const GpuImage& source,
                       double value,
                       double maximum = 255,
                       ThresholdMode mode = ThresholdMode::Binary,
                       const GpuContext& context = {});
    void threshold(const GpuImage& source,
                   GpuImage& destination,
                   double value,
                   double maximum = 255,
                   ThresholdMode mode = ThresholdMode::Binary,
                   const GpuContext& context = {});
    GpuImage meanBlur(const GpuImage& source,
                      std::size_t kernel_size = 3,
                      BorderMode border = BorderMode::Reflect101,
                      const GpuContext& context = {});
    void meanBlur(const GpuImage& source,
                  GpuImage& destination,
                  std::size_t kernel_size = 3,
                  BorderMode border = BorderMode::Reflect101,
                  const GpuContext& context = {});
    // Same as CPU: kernel_size and finite sigma > 0 are required; no automatic sigma inference.
    GpuImage gaussianBlur(const GpuImage& source,
                          std::size_t kernel_size,
                          double sigma,
                          BorderMode border = BorderMode::Reflect101,
                          const GpuContext& context = {});
    void gaussianBlur(const GpuImage& source,
                      GpuImage& destination,
                      std::size_t kernel_size,
                      double sigma,
                      BorderMode border = BorderMode::Reflect101,
                      const GpuContext& context = {});
    GpuImage resize(const GpuImage& source,
                    Size size,
                    Interpolation interpolation = Interpolation::Linear,
                    const GpuContext& context = {});
    void resize(const GpuImage& source,
                GpuImage& destination,
                Size size,
                Interpolation interpolation = Interpolation::Linear,
                const GpuContext& context = {});
    GpuImage
    pyrDown(const GpuImage& source, BorderMode border = BorderMode::Reflect101, const GpuContext& context = {});
    void pyrDown(const GpuImage& source,
                 GpuImage& destination,
                 BorderMode border = BorderMode::Reflect101,
                 const GpuContext& context = {});
    std::vector<GpuImage> buildGaussianPyramid(const GpuImage& source,
                                               std::size_t levels = 4,
                                               BorderMode border = BorderMode::Reflect101,
                                               const GpuContext& context = {});
    // Map pixels must already reside on the same device; same contract as CPU remap.
    GpuImage remap(const GpuImage& source,
                   const GpuImage& map_x,
                   const GpuImage& map_y,
                   const WarpOptions& options = {},
                   const GpuContext& context = {});
    GpuImage warpAffine(const GpuImage& source,
                        const AffineTransform& transform,
                        Size size,
                        const WarpOptions& options = {},
                        const GpuContext& context = {});
    GpuImage warpPerspective(const GpuImage& source,
                             const PerspectiveTransform& transform,
                             Size size,
                             const WarpOptions& options = {},
                             const GpuContext& context = {});
} // namespace placv
