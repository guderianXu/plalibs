#include "image_descriptors.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::internal::descriptors
{
    void checkPlane(const Tensor& image)
    {
        if (image.dim() != 2 || image.dtype() != kFloat32 || (!image.is_cpu() && !image.is_cuda()))
            throw std::invalid_argument("expected a CPU/CUDA Float32 plane");
    }

    Layers checkedLayers(const std::vector<Tensor>& images, const std::vector<float>& gains, std::vector<Tensor>& inputs)
    {
        if (images.empty() || images.size() > 8 || gains.size() != images.size())
            throw std::invalid_argument("expected 1..8 layers and one gain per layer");
        const auto& first = images.front();
        checkPlane(first);
        const Index count = Index(images.size());
        Layers layers;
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
        return layers;
    }
}

namespace plamatrix::v1
{
    Tensor laplacian_stack(const std::vector<Tensor>& images, const std::vector<float>& gains)
    {
        using namespace internal::descriptors;
        std::vector<Tensor> inputs;
        const auto layers = checkedLayers(images, gains, inputs);
        const auto& first = images.front();
        const Index h = first.size(0), w = first.size(1), count = Index(images.size());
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
        internal::descriptors::checkPlane(image);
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
            describeRow(src.data_ptr<float>(), h, w, points.data_ptr<float>() + 4 * r, dst + 64 * r);
        return out;
    }
}
