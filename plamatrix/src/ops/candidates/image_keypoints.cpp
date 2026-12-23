#include "image_keypoints.h"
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

    Tensor hct_extrema(const Tensor& volume, int octave)
    {
        using namespace internal::candidates;
        if (volume.dim() != 3 || volume.size(0) != 5 || volume.dtype() != kFloat32 || octave < 0 ||
            (!volume.is_cpu() && !volume.is_cuda()))
            throw std::invalid_argument("expected CPU/CUDA Float32 [5,H,W] and nonnegative octave");
        const auto h = volume.size(1), w = volume.size(2);
        if (h < 5 || w < 5) return empty({0,9}, volume.options());
        const Index rows = (h-3)/2, cols = (w-3)/2;
        const TileGrid grid{5,h,w,2,rows,cols,2*rows*cols};
        const auto input = volume.contiguous();
        const auto options = volume.options().dtype(kBool);
        auto addresses = internal::tensor::emptyForWrite({2*grid.count}, volume.options().dtype(kInt64));
        auto flags = internal::tensor::emptyForWrite({2*grid.count}, options);
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda()) locateCuda(input, grid, addresses, flags);
        else
#endif
        for (Index t = 0; t < grid.count; ++t)
            locate(input.data_ptr<float>(), grid, t, addresses.data_ptr<Index>(), flags.data_ptr<bool>());
        const auto selected = flags.nonzero();
        const Index n = selected.numel();
        if (!n) return empty({0,9}, volume.options());
        auto points = internal::tensor::emptyForWrite({n,9}, volume.options());
        auto keep = internal::tensor::emptyForWrite({n}, options);
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda()) refineCuda(input, addresses, selected, octave, points, keep);
        else
#endif
        for (Index i = 0; i < n; ++i)
        {
            const Index address = addresses.data_ptr<Index>()[selected.data_ptr<Index>()[i]];
            keep.data_ptr<bool>()[i] = refine(input.data_ptr<float>()+address, address, h, w, octave,
                                             points.data_ptr<float>()+9*i);
        }
        const auto indices = keep.nonzero();
        return points.index_select(0, indices.view({indices.numel()}));
    }
}
