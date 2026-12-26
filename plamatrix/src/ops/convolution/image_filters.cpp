#include <algorithm>
#include <limits>

#include "image_filters.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    namespace
    {
        using namespace internal::filters;

        void checkImage(const Tensor& image)
        {
            if (image.dim() != 2 || (!image.is_cpu() && !image.is_cuda()) ||
                (image.dtype() != kFloat32 && image.dtype() != kFloat64))
                throw std::invalid_argument("expected a CPU or CUDA floating [H,W] image");
        }

        Kernel makeKernel(const Tensor& image, const std::vector<double>& weights)
        {
            if (weights.empty() || weights.size() > 33)
                throw std::invalid_argument("expected 1..33 symmetric coefficients");
            Kernel k;
            k.radius = int(weights.size()) - 1;
            for (std::size_t i = 0; i < weights.size(); ++i)
            {
                if (!std::isfinite(weights[i]) ||
                    (image.dtype() == kFloat32 && std::abs(weights[i]) > std::numeric_limits<float>::max()))
                    throw std::invalid_argument("invalid filter coefficient");
                k.weights[i] = weights[i];
            }
            return k;
        }

        template<class T>
        void filterCpu(const Tensor& image, const Kernel& k, Tensor& temp, Tensor& out)
        {
            const auto h = image.size(0), w = image.size(1);
            auto* src = image.data_ptr<T>();
            auto* buffer = temp.data_ptr<T>();
            auto* dst = out.data_ptr<T>();
            for (Index i = 0; i < image.numel(); ++i)
                buffer[i] = convolve(src, i, i % w, w, 1, k);
            for (Index i = 0; i < image.numel(); ++i)
                dst[i] = convolve(buffer, i, i / w, h, w, k);
        }

        template<class T>
        void histogramCpu(const Tensor& image, const Tensor& frames, T multiplier, int cap, Tensor& out)
        {
            const auto* src = image.data_ptr<T>();
            const auto* points = frames.data_ptr<T>();
            auto* dst = out.data_ptr<T>();
            for (Index i = 0; i < frames.size(0); ++i)
            {
                std::fill_n(dst + i * 36, 36, T(0));
                for (int y = -cap; y <= cap; ++y)
                    for (int x = -cap; x <= cap; ++x)
                    {
                        T weight{};
                        const int bin = vote(src, image.size(0), image.size(1), points + i*3, multiplier, cap, x, y, weight);
                        if (bin >= 0) dst[i*36 + bin] += weight;
                    }
            }
        }
    }

    Tensor symmetric_filter2d(const Tensor& image, const std::vector<double>& weights)
    {
        checkImage(image);
        const auto k = makeKernel(image, weights);
        auto out = internal::tensor::emptyForWrite(image.sizes(), image.options());
        if (!image.numel()) return out;
        const auto input = image.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda())
        {
            internal::filters::filterCuda(input, &k, &out, 1);
            return out;
        }
#endif
        auto temp = internal::tensor::emptyForWrite(image.sizes(), image.options());
        if (input.dtype() == kFloat32) filterCpu<float>(input, k, temp, out);
        else filterCpu<double>(input, k, temp, out);
        return out;
    }

    std::vector<Tensor> symmetric_filter2d_chain(const Tensor& image, const std::vector<std::vector<double>>& weights)
    {
        checkImage(image);
        std::vector<Kernel> kernels;
        kernels.reserve(weights.size());
        for (const auto& pass : weights) kernels.push_back(makeKernel(image, pass));
        std::vector<Tensor> outputs;
        outputs.reserve(weights.size());
        for (std::size_t i = 0; i < kernels.size(); ++i)
            outputs.push_back(internal::tensor::emptyForWrite(image.sizes(), image.options()));
        if (kernels.empty() || !image.numel()) return outputs;
        const auto input = image.contiguous();
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda())
        {
            internal::filters::filterCuda(input, kernels.data(), outputs.data(), outputs.size());
            return outputs;
        }
#endif
        auto temp = internal::tensor::emptyForWrite(image.sizes(), image.options());
        for (std::size_t i = 0; i < kernels.size(); ++i)
        {
            const auto& src = i ? outputs[i - 1] : input;
            if (input.dtype() == kFloat32) filterCpu<float>(src, kernels[i], temp, outputs[i]);
            else filterCpu<double>(src, kernels[i], temp, outputs[i]);
        }
        return outputs;
    }

    Tensor gradient_histogram36(const Tensor& image, const Tensor& frames, double multiplier, Index max_radius)
    {
        checkImage(image);
        if (frames.dim() != 2 || frames.size(1) != 3 || frames.device() != image.device() ||
            frames.dtype() != image.dtype() || max_radius < 0 || max_radius > 20 ||
            !(multiplier > 0 && std::isfinite(multiplier)) ||
            (image.dtype() == kFloat32 && multiplier > std::numeric_limits<float>::max()))
            throw std::invalid_argument("invalid gradient histogram frames, multiplier or radius");
        const auto shape = std::vector<Index>{frames.size(0), 36};
        if (!frames.numel() || !image.numel()) return zeros(shape, image.options());
        const auto input = image.contiguous(), points = frames.contiguous();
        auto out = internal::tensor::emptyForWrite(shape, image.options());
#ifdef PLAMATRIX_WITH_CUDA
        if (input.is_cuda()) internal::filters::histogramCuda(input, points, multiplier, int(max_radius), out);
        else
#endif
        if (input.dtype() == kFloat32) histogramCpu(input, points, float(multiplier), int(max_radius), out);
        else histogramCpu(input, points, multiplier, int(max_radius), out);
        return out;
    }
}
