#include "image_descriptors.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    namespace
    {
        void checkPlane(const Tensor& image)
        {
            if (image.dim() != 2 || image.dtype() != kFloat32 || (!image.is_cpu() && !image.is_cuda()))
                throw std::invalid_argument("expected a CPU/CUDA Float32 plane");
        }
    }

    Tensor laplacian_stack(const std::vector<Tensor>& images, const std::vector<float>& gains)
    {
        using namespace internal::descriptors;
        if (images.empty() || images.size() > 8 || gains.size() != images.size())
            throw std::invalid_argument("expected 1..8 layers and one gain per layer");
        const auto& first = images.front();
        checkPlane(first);
        const Index h = first.size(0), w = first.size(1), count = Index(images.size());
        Layers layers;
        std::vector<Tensor> inputs;
        for (Index k = 0; k < count; ++k)
        {
            const auto& image = images[k];
            checkPlane(image);
            if (image.device() != first.device() || image.sizes() != first.sizes() || !std::isfinite(gains[k]))
                throw std::invalid_argument("incompatible Laplacian layer or gain");
            inputs.push_back(image.contiguous());
            if (image.numel()) layers.data[k] = inputs.back().data_ptr<float>();
            layers.gain[k] = gains[k];
        }
        auto out = internal::tensor::emptyForWrite({count,h,w}, first.options());
        if (!out.numel()) return out;
#ifdef PLAMATRIX_WITH_CUDA
        if (first.is_cuda())
        {
            stackCuda(first, layers, out);
            return out;
        }
#endif
        auto* dst = out.data_ptr<float>();
        for (Index k = 0; k < count; ++k)
            for (Index i = 0; i < h*w; ++i)
                dst[k*h*w+i] = response(layers.data[k], i, h, w, layers.gain[k]);
        return out;
    }

    Tensor mldb498(const Tensor& image, const Tensor& frames)
    {
        using namespace internal::descriptors;
        checkPlane(image);
        if (frames.dim() != 2 || frames.size(1) != 4 || frames.device() != image.device() ||
            frames.dtype() != kFloat32)
            throw std::invalid_argument("expected compatible Float32 [N,4] frames");
        auto out = internal::tensor::emptyForWrite({frames.size(0),64}, image.options().dtype(kUInt8));
        if (!out.numel()) return out;
        if (!image.numel()) return zeros(out.sizes(), out.options());
        const auto src = image.contiguous(), points = frames.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (src.is_cuda())
        {
            describeCuda(src, points, out);
            return out;
        }
#endif
        const auto h = src.size(0), w = src.size(1);
        auto* dst = out.data_ptr<unsigned char>();
        for (Index r = 0; r < points.size(0); ++r)
        {
            const auto f = prepare(points.data_ptr<float>() + r*4, h, w);
            float values[1935], sums[90];
            for (int j = 0; j < 645; ++j) sample(src.data_ptr<float>(), h, w, f, j, values);
            for (int j = 0; j < 90; ++j) sums[j] = cellSum(values, j);
            for (int j = 0; j < 64; ++j) dst[r*64+j] = pack(sums, j);
        }
        return out;
    }
}
