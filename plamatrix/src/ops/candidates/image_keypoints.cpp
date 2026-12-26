#include "image_keypoints.h"
#include "plamatrix/tensor/ops/image_descriptors.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    std::pair<Tensor, Tensor> orientation_peaks36(const Tensor& histogram)
    {
        if (histogram.dim() != 2 || histogram.size(1) != 36 || histogram.dtype() != kFloat32 ||
            (!histogram.is_cpu() && !histogram.is_cuda()))
            throw std::invalid_argument("expected CPU/CUDA Float32 [N,36] histograms");
        auto mask = internal::tensor::emptyForWrite(histogram.sizes(), histogram.options().dtype(kBool));
        auto angles = internal::tensor::emptyForWrite(histogram.sizes(), histogram.options());
        if (!histogram.numel()) return {mask, angles};
        const auto input = histogram.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda()) internal::candidates::peaksCuda(input, mask, angles);
        else
#endif
        for (Index i = 0; i < input.numel(); i += 36)
            internal::candidates::peaks(input.data_ptr<float>()+i, mask.data_ptr<bool>()+i, angles.data_ptr<float>()+i);
        return {mask, angles};
    }

    namespace
    {
        Tensor extrema(const Tensor& input, Index h, Index w, int octave,
                       [[maybe_unused]] const internal::descriptors::Layers* layers)
        {
            using namespace internal::candidates;
            if (h < 5 || w < 5) return empty({0,9}, input.options());
            const Index rows = (h-3)/2, cols = (w-3)/2;
            const TileGrid grid{5,h,w,2,rows,cols,2*rows*cols};
            const auto options = input.options().dtype(kBool);
            auto codes = internal::tensor::emptyForWrite({grid.count}, input.options().dtype(kUInt8));
            auto flags = internal::tensor::emptyForWrite({grid.count}, options);
#ifdef PLAMATRIX_WITH_CUDA
            if (layers) locateLaplacianCuda(input, *layers, grid, codes, flags);
            else if (input.is_cuda()) locateCuda(input, grid, codes, flags);
            else
#endif
            for (Index t = 0; t < grid.count; ++t)
                locate(input.data_ptr<float>(), grid, t, codes.data_ptr<std::uint8_t>(), flags.data_ptr<bool>());
            const auto selected = flags.nonzero();
            const Index n = 2 * selected.numel();
            if (!n) return empty({0,9}, input.options());
            auto points = internal::tensor::emptyForWrite({n,9}, input.options());
            auto keep = internal::tensor::emptyForWrite({n}, options);
#ifdef PLAMATRIX_WITH_CUDA
            if (layers) refineLaplacianCuda(input, *layers, grid, codes, selected, octave, points, keep);
            else if (input.is_cuda()) refineCuda(input, grid, codes, selected, octave, points, keep);
            else
#endif
            for (Index i = 0; i < n; ++i)
            {
                const Index tile = selected.data_ptr<Index>()[i / 2];
                keep.data_ptr<bool>()[i] = refineWinner(input.data_ptr<float>(), grid, tile,
                    codes.data_ptr<std::uint8_t>()[tile], int(i & 1), octave, points.data_ptr<float>() + 9*i);
            }
            const auto indices = keep.nonzero();
            return points.index_select(0, indices.view({indices.numel()}));
        }
    }

    Tensor hct_laplacian_extrema(const std::vector<Tensor>& images, const std::vector<float>& gains, int octave)
    {
        if (images.size() != 5 || octave < 0)
            throw std::invalid_argument("expected five HCT Gaussian planes and a nonnegative octave");
#ifdef PLAMATRIX_WITH_CUDA
        if (images.front().is_cuda())
        {
            std::vector<Tensor> owners;
            const auto layers = internal::descriptors::checkedLayers(images, gains, owners);
            const auto& input = owners.front();
            return extrema(input, input.size(0), input.size(1), octave, &layers);
        }
#endif
        return hct_extrema(laplacian_stack(images, gains), octave);
    }

    Tensor hct_extrema(const Tensor& volume, int octave)
    {
        if (volume.dim() != 3 || volume.size(0) != 5 || volume.dtype() != kFloat32 || octave < 0 ||
            (!volume.is_cpu() && !volume.is_cuda()))
            throw std::invalid_argument("expected CPU/CUDA Float32 [5,H,W] and nonnegative octave");
        return extrema(volume.contiguous(), volume.size(1), volume.size(2), octave, nullptr);
    }
}
