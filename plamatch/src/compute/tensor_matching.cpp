#include <algorithm>
#include <bit>
#include <limits>

#include "tensor_backend.h"

namespace plamatch::tensor_detail
{
    namespace
    {
        void mergeTile(DeviceNearest& best, const pm::Tensor& distances, pm::Index offset)
        {
            auto [values, ids] = distances.topk(std::min<pm::Index>(2, distances.size(1)), 1, false, true);
            ids = ids + offset;
            if (!best.distances.defined())
            {
                best = {std::move(ids), std::move(values)};
                return;
            }
            const auto merged = pm::cat({best.distances, values}, 1);
            const auto merged_ids = pm::cat({best.indices, ids}, 1);
            auto [next, order] = merged.topk(2, 1, false, true);
            best = {merged_ids.gather(1, order), std::move(next)};
        }

        DeviceNearest concatenate(const std::vector<DeviceNearest>& blocks)
        {
            std::vector<pm::Tensor> ids, distances;
            for (const auto& block : blocks)
            {
                ids.push_back(block.indices);
                distances.push_back(block.distances.to(pm::kFloat32));
            }
            auto best = pm::cat(distances, 0), rows = pm::cat(ids, 0);
            if (best.size(1) == 1)
            {
                const auto n = best.size(0);
                best = pm::cat({best, pm::full({n, 1}, std::numeric_limits<double>::infinity(), best.options())}, 1);
                rows = pm::cat({rows, pm::zeros({n, 1}, rows.options())}, 1);
            }
            return {rows, best};
        }

        DeviceNearest emptyNearest(const pm::Tensor& rows)
        {
            return {pm::zeros({rows.size(0), 2}, rows.options().dtype(pm::kInt64)),
                    pm::full({rows.size(0), 2}, std::numeric_limits<double>::infinity(),
                             rows.options().dtype(pm::kFloat32))};
        }
    }

    pm::Tensor hammingLookup(pm::Device device, bool packed)
    {
        std::vector<std::uint8_t> counts(packed ? 65536 : 256);
        for (unsigned i = 0; i < counts.size(); ++i)
            counts[i] = static_cast<std::uint8_t>(std::popcount(i));
        return pm::from_blob(counts.data(), {static_cast<pm::Index>(counts.size())},
                             pm::TensorOptions().dtype(pm::kUInt8).device(pm::kCPU))
            .to(device, false, true);
    }

#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
    DeviceNearest finishNearest(pm::TensorBatchJob& job, DeviceNearest* reverse, const ExecutionOptions& execution)
    {
        auto output = job.wait();
        detail::checkCancelled(execution);
        if (reverse)
            *reverse = {output.at(3), output.at(2).to(pm::kFloat32)};
        return {output.at(1), output.at(0).to(pm::kFloat32)};
    }
#endif

    DeviceNearest nearestDevice(const pm::Tensor& query, const pm::Tensor& target, bool binary,
                                const ExecutionOptions& execution, DeviceNearest* reverse,
                                const pm::Tensor* popcounts)
    {
        if (query.size(0) == 0 || target.size(0) == 0)
        {
            if (reverse)
                *reverse = emptyNearest(target);
            return emptyNearest(query);
        }
        pm::Tensor lookup;
        const bool packed = binary && query.dtype() == pm::kInt64;
        if (binary)
        {
            if ((query.dtype() != pm::kUInt8 && !packed) || target.dtype() != query.dtype() ||
                query.size(1) != target.size(1) || (packed && query.size(1) != 32))
                throw std::invalid_argument("Hamming inputs require matching byte rows or 32 packed Int64 lanes");
        }
#if defined(PLAMATRIX_TENSOR_DISTANCE_API)
        // Singleton targets use the legacy padding convention (index 0, +infinity).
        if (query.is_cuda() && target.size(0) >= 2 && (!reverse || query.size(0) >= 2))
        {
            detail::checkCancelled(execution);
            const auto metric = binary ? pm::DistanceMetric::Hamming : pm::DistanceMetric::SquaredL2;
            auto job = pm::TensorStream(query.device()).nearest2(query, target, metric, reverse != nullptr);
            return finishNearest(job, reverse, execution);
        }
#endif
        if (binary)
        {
            lookup = popcounts ? *popcounts : hammingLookup(query.device(), packed);
        }
        // Bound pairwise workspace independently of descriptor count. Larger
        // tiles amortize synchronous GPU launches without building an N*M matrix.
        // Packed HCT doubles pairs per tile while keeping each expanded Int64
        // buffer <=16 MiB. Byte-valued popcounts avoid another Int64 vote buffer.
        const pm::Index query_block = binary && !packed ? 64 : 128, target_block = 512;
        std::vector<DeviceNearest> forward;
        std::vector<DeviceNearest> backward(reverse ? (target.size(0) + target_block - 1) / target_block : 0);
        for (pm::Index qb = 0; qb < query.size(0); qb += query_block)
        {
            detail::checkCancelled(execution);
            const auto qn = std::min(query_block, query.size(0) - qb), dimensions = query.size(1);
            const auto q = query.narrow(0, qb, qn).view({qn, 1, dimensions});
            auto& best = forward.emplace_back();
            for (pm::Index tb = 0; tb < target.size(0); tb += target_block)
            {
                detail::checkCancelled(execution);
                const auto tn = std::min(target_block, target.size(0) - tb);
                const auto t = target.narrow(0, tb, tn).view({1, tn, dimensions});
                pm::Tensor distances;
                if (binary)
                {
                    const auto bytes = q.bitwise_xor(t).to(pm::kInt64);
                    distances = lookup.index_select(0, bytes.view({bytes.numel()})).view({qn, tn, dimensions}).sum(2);
                }
                else
                {
                    // Direct differences avoid norm+dot cancellation at identical/nearly
                    // identical descriptors. Float32 ranking is followed by double reporting.
                    const auto difference = q - t;
                    distances = (difference * difference).sum(2);
                }
                mergeTile(best, distances, tb);
                if (reverse)
                    mergeTile(backward[tb / target_block], distances.transpose(0, 1).contiguous(), qb);
            }
        }
        if (reverse)
            *reverse = concatenate(backward);
        return concatenate(forward);
    }
} // namespace plamatch::tensor_detail
