#include <algorithm>

#include "hct_pyramid.h"
#include "image_descriptors.h"
#include "image_filters.h"
#include "plamatrix/internal/tensor/storage.h"

namespace plamatrix::v1
{
    namespace
    {
        using namespace internal::images;

        // Retain materialized views until the synchronous operation has completed.
        struct PyramidInputs
        {
            Pyramid pyramid;
            std::vector<Tensor> owners;
            Tensor points;

            PyramidInputs(const std::vector<Tensor>& planes, const Tensor& rows)
            {
                if (planes.empty() || planes.size() > 18 || planes.size() % 3 != 0 || rows.dim() != 2 ||
                    rows.size(1) != 9 || rows.dtype() != kFloat32 || (!rows.is_cuda() && !rows.is_cpu()))
                    throw std::invalid_argument("expected HCT pyramid triples and Float32 [N,9] points");
                pyramid.octaves = static_cast<int>(planes.size() / 3);
                for (std::size_t i = 0; i < planes.size(); ++i)
                {
                    const auto& image = planes[i];
                    if (image.dim() != 2 || !image.numel() || image.dtype() != kFloat32 ||
                        image.device() != rows.device() || image.sizes() != planes[i - i % 3].sizes())
                        throw std::invalid_argument("expected three equally sized HCT images per octave on one device");
                    owners.push_back(image.contiguous());
                    pyramid.planes[i] = {owners.back().data_ptr<float>(), image.size(0), image.size(1)};
                }
                points = rows.contiguous();
            }
        };
    }

    Tensor hct_pyramid_histogram36(const std::vector<Tensor>& planes, const Tensor& points)
    {
        const PyramidInputs input(planes, points);
        auto out = internal::tensor::emptyForWrite({points.size(0), 36}, points.options());
        if (!out.numel()) return out;
#ifdef PLAMATRIX_WITH_CUDA
        if (points.is_cuda())
        {
            internal::images::histogramCuda(input.pyramid, input.points, out);
            return out;
        }
#endif
        auto* dst = out.data_ptr<float>();
        for (Index i = 0; i < points.size(0); ++i)
        {
            const auto* row = input.points.data_ptr<float>() + 9 * i;
            const auto plane = input.pyramid.get(row);
            auto* hist = dst + 36 * i;
            std::fill_n(hist, 36, 0.f);
            if (!plane.data) continue;
            for (int y = -20; y <= 20; ++y)
                for (int x = -20; x <= 20; ++x)
                {
                    float weight{};
                    const int bin = internal::filters::vote(plane.data, plane.height, plane.width, row, 1.5f,
                                                            20, x, y, weight);
                    if (bin >= 0) hist[bin] += weight;
                }
        }
        return out;
    }

    Tensor hct_pyramid_mldb498(const std::vector<Tensor>& planes, const Tensor& points)
    {
        const PyramidInputs input(planes, points);
        auto out = internal::tensor::emptyForWrite({points.size(0), 64}, points.options().dtype(kUInt8));
        if (!out.numel()) return out;
#ifdef PLAMATRIX_WITH_CUDA
        if (points.is_cuda())
        {
            internal::images::describeCuda(input.pyramid, input.points, out);
            return out;
        }
#endif
        auto* dst = out.data_ptr<unsigned char>();
        for (Index i = 0; i < points.size(0); ++i)
        {
            const auto* row = input.points.data_ptr<float>() + 9 * i;
            const auto plane = input.pyramid.get(row);
            if (plane.data)
                internal::descriptors::describeRow(plane.data, plane.height, plane.width, row, dst + 64 * i);
            else
                std::fill_n(dst + 64 * i, 64, 0);
        }
        return out;
    }
}
