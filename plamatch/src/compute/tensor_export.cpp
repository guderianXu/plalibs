#include <algorithm>
#include <cmath>
#include <cstring>

#include "tensor_features.h"
#include "tensor_transfer.h"

namespace plamatch::tensor_detail
{
    pm::Tensor describeGroups(const std::vector<std::vector<pm::Tensor>>& pyramid,
                              const pm::Tensor& points,
                              bool hct,
                              const SiftOptions& sift_options,
                              const ExecutionOptions& execution)
    {
        if (points.size(0) == 0)
            return pm::empty({0, hct ? 64 : 128}, points.options().dtype(hct ? pm::kUInt8 : pm::kFloat32));
        std::vector<pm::Tensor> rows, descriptors;
        // Gaussian guard levels never contain refined feature rows.
        const auto valid_levels = hct ? std::size_t(3) : static_cast<std::size_t>(sift_options.intervals);
        for (std::size_t octave = 0; octave < pyramid.size(); ++octave)
        {
            for (std::size_t level = 1; level <= valid_levels && level < pyramid[octave].size() - 1; ++level)
            {
                detail::checkCancelled(execution);
                const auto selected =
                    compact(column(points, Octave)
                                .eq(static_cast<pm::Index>(octave))
                                .logical_and(column(points, Level).eq(static_cast<pm::Index>(level))));
                if (selected.numel() == 0)
                    continue;
                const auto batch = points.index_select(0, selected);
                const double maximum_scale =
                    sift_options.sigma * std::exp2((double(level) + 0.5) / sift_options.intervals);
                const int radius = static_cast<int>(std::ceil(3 * maximum_scale * std::sqrt(2.0) * 2.5));
                descriptors.push_back(
                    hct ? describeHct(pyramid[octave][level], batch, execution)
                        : describeSift(pyramid[octave][level], batch, radius, sift_options.rootSift, execution));
                rows.push_back(selected);
            }
        }
        const auto order = stableOrder({pm::cat(rows, 0)}, execution);
        return pm::cat(descriptors, 0).index_select(0, order);
    }

    void exportFeatures(const DeviceFeatures& features,
                        std::vector<Keypoint>& keypoints,
                        std::vector<BinaryDescriptor>* hct,
                        std::vector<SiftDescriptor>* sift,
                        float source_scale,
                        const ExecutionOptions& execution)
    {
        detail::checkCancelled(execution);
        auto geometry = features.points;
        if (!hct)
        {
            geometry = features.points.clone();
            const auto factor = sourceFactor(geometry, source_scale);
            geometry.select(1, X).copy_(column(features.points, X) * factor);
            geometry.select(1, Y).copy_(column(features.points, Y) * factor);
            geometry.select(1, Scale).copy_(column(features.points, Scale) * factor);
        }
        // HCT emits detector/bin order, keeps a subsequence and stably partitions by
        // polarity. All orientations of a detector therefore form one contiguous run.
        const auto sources = hct ? pm::Tensor{} : transfer(canonicalSources(features.detector, execution), pm::kCPU);
        const auto points = transfer(geometry.contiguous(), pm::Device(pm::kCPU)),
                   identities = transfer(features.detector, pm::Device(pm::kCPU)),
                   descriptors = transfer(features.descriptor, pm::Device(pm::kCPU));
        const auto* p = points.data_ptr<float>();
        const auto* ids = identities.data_ptr<pm::Index>();
        const auto* canonical = hct ? nullptr : sources.data_ptr<pm::Index>();
        const auto* bytes = hct ? descriptors.data_ptr<std::uint8_t>() : nullptr;
        keypoints.reserve(static_cast<std::size_t>(points.size(0)));
        if (hct) hct->reserve(static_cast<std::size_t>(points.size(0)));
        pm::Index first = 0;
        for (pm::Index i = 0; i < points.size(0); ++i)
        {
            const auto* row = p + i * Columns;
            float x = row[X], y = row[Y], scale = row[Scale];
            if (hct)
            {
                // Convert while assembling public rows, retaining Float32 arithmetic
                // before the values are promoted to the Keypoint double fields.
                if (i && ids[i] != ids[i - 1]) first = i;
                const float factor = std::ldexp(source_scale, static_cast<int>(row[Octave]));
                x = (x - 0.5f) * factor;
                y = (y - 0.5f) * factor;
                scale *= factor;
            }
            keypoints.push_back({x,
                                 y,
                                 scale,
                                 row[Angle],
                                 row[Response],
                                 static_cast<std::size_t>(ids[i]),
                                 static_cast<std::size_t>(hct ? first : canonical[i]),
                                 static_cast<int>(row[Polarity])});
            if (hct)
            {
                auto& descriptor = hct->emplace_back();
                std::memcpy(descriptor.data(), bytes + i * 64, 64);
            }
            else
            {
                SiftDescriptor descriptor{};
                std::memcpy(descriptor.data(), descriptors.data_ptr<float>() + i * 128, sizeof(descriptor));
                sift->push_back(descriptor);
            }
        }
    }
} // namespace plamatch::tensor_detail
