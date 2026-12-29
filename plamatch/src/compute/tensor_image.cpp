#include "plamatch/tensor.h"

#include "../hct/internal.h"
#include "../sift/internal.h"
#include "tensor_features.h"

namespace plamatch
{
    void tensor_detail::checkPixels(const pm::Tensor& input)
    {
#if defined(PLAMATRIX_TENSOR_RANGE_API)
        const bool valid = pm::all_in_range(input, 0, 1);
#else
        const bool valid = input.ge(0).logical_and(input.le(1)).sum().item<pm::Index>() == input.numel();
#endif
        if (!valid) throw std::invalid_argument("grayscale values must be finite and in [0,1]");
    }

    namespace
    {
        namespace pm = plamatrix;

        template <typename Options, typename Validate, typename Extract>
        auto extract(const pm::Tensor& image, const Options& options, const pm::Tensor* mask,
                     Validate validate, Extract run)
        {
            const auto& execution = options.execution;
            detail::checkCancelled(execution);
            if (!image.defined() || image.dim() != 2 || image.dtype() != pm::kFloat32 ||
                image.size(0) <= 0 || image.size(1) <= 0 || image.size(0) > 100000 || image.size(1) > 100000)
                throw std::invalid_argument("expected a nonempty Float32 [height,width] image up to 100000 per axis");
            if ((!image.is_cpu() && !image.is_cuda()) ||
                (execution.execution == Execution::Cpu && !image.is_cpu()) ||
                (execution.execution == Execution::PlaMatrixGpu && !image.is_cuda()))
                throw std::invalid_argument("execution mode conflicts with Tensor image device");
            if (mask && (!mask->defined() || mask->device() != image.device() || mask->dtype() != image.dtype() ||
                         mask->sizes() != image.sizes()))
                throw std::invalid_argument("Tensor mask must match the image shape, type and device");
            validate(static_cast<std::size_t>(image.size(1)), static_cast<std::size_t>(image.size(0)), options);
            for (const auto type : {pm::kInt64, pm::kUInt8, pm::kBool})
                if (!pm::isAvailable(image.device(), type))
                    throw std::runtime_error("Tensor image device lacks required index/byte/bool support");
            tensor_detail::checkPixels(image);
            if (mask) tensor_detail::checkPixels(*mask);
            detail::checkCancelled(execution);
            return run(image.contiguous(), options, mask ? mask->contiguous() : pm::Tensor{});
        }
    } // namespace

    HctFeatures extractHctTensor(const plamatrix::Tensor& image, const HctOptions& options,
                                 const plamatrix::Tensor* mask)
    {
        return extract(image, options, mask, hct_detail::validateExtraction,
                       [](const auto& pixels, const auto& settings, const auto& valid)
                       { return tensor_detail::extractHctResident(pixels, settings, valid); });
    }

    SiftFeatures extractSiftTensor(const plamatrix::Tensor& image, const SiftOptions& options,
                                   const plamatrix::Tensor* mask)
    {
        return extract(image, options, mask, sift_detail::validateExtraction, tensor_detail::extractSiftResident);
    }
} // namespace plamatch
