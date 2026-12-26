#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "hct_matching.h"
#include "plamatrix/internal/tensor/storage.h"
#include "plamatrix/tensor/ops/ordering.h"

namespace plamatrix::v1
{
    namespace
    {
        using namespace internal::matching;

        Index candidatesCpu(const std::vector<Direction>& directions, HctMatches& out)
        {
            const auto n = out.pairs.size(0);
            std::vector<Candidate> items(n);
            std::vector<int> order;
            for (const auto& dir : directions)
            {
                std::vector<int> counts(dir.targets), choices(dir.queries);
                for (int i = 0; i < dir.queries; ++i)
                {
                    const int j = choices[i] = dir.choice(i);
                    if (j == -2) throw std::invalid_argument("invalid HCT row or distance");
                    if (j >= 0) ++counts[j];
                }
                for (int i = 0; i < dir.queries; ++i)
                {
                    const int j = choices[i];
                    if (j < 0 || counts[j] != 1) continue;
                    items[i + dir.offset] = dir.make(i, j);
                    order.push_back(i + dir.offset);
                }
            }
            out.directional_count = Index(order.size());
            std::sort(order.begin(), order.end(), Less{items.data(), false});
            order.erase(std::unique(order.begin(), order.end(),
                                    [&](int i, int j) { return sameDetector(items[i], items[j]); }), order.end());
            std::sort(order.begin(), order.end(), Less{items.data(), true});
            auto* pairs = out.pairs.data_ptr<Index>();
            auto* quality = out.quality.data_ptr<float>();
            for (std::size_t i = 0; i < order.size(); ++i)
                write(items[order[i]], pairs + 4*i, quality + 2*i);
            return Index(order.size());
        }
    }

    HctMatches hct_match_candidates(const Tensor& first_detector, const Tensor& first_source,
                                    const Tensor& second_detector, const Tensor& second_source,
                                    const std::vector<HctMatchGroup>& groups, float ratio)
    {
        if (groups.size() > 2 || !(ratio > 0 && ratio < 1) ||
            (!first_detector.is_cpu() && !first_detector.is_cuda()))
            throw std::invalid_argument("expected at most two HCT groups, CPU/CUDA device and ratio in (0,1)");
        std::vector<Tensor> inputs;
        const auto data = [&](const Tensor& t, Index rows, bool two = false)
        {
            if (t.device() != first_detector.device() || t.dtype() != kInt64 || t.dim() != (two ? 2 : 1) ||
                t.size(0) != rows || (two && t.size(1) != 2))
                throw std::invalid_argument("expected same-device Int64 HCT row maps and nearest pairs");
            inputs.push_back(t.contiguous());
            return rows ? inputs.back().data_ptr<Index>() : nullptr;
        };
        const auto features = [&](const Tensor& detectors, const Tensor& sources)
        {
            return Features{data(detectors, detectors.numel()), data(sources, detectors.numel()), detectors.numel()};
        };
        const auto a = features(first_detector, first_source), b = features(second_detector, second_source);
        std::vector<Direction> directions;
        int n = 0;
        for (const auto& group : groups)
        {
            const auto na = group.first_rows.numel(), nb = group.second_rows.numel();
            if (na < 2 || nb < 2 || !a.size || !b.size)
                throw std::invalid_argument("each HCT direction requires two or more rows");
            if (na > std::numeric_limits<int>::max() - n || nb > std::numeric_limits<int>::max() - n - na)
                throw std::overflow_error("too many HCT candidate rows");
            const auto* first = data(group.first_rows, na);
            const auto* second = data(group.second_rows, nb);
            directions.push_back({first, second, data(group.forward_distances, na, true),
                                  data(group.forward_indices, na, true), a, b, int(na), int(nb), n, n, false, ratio});
            directions.push_back({second, first, data(group.reverse_distances, nb, true),
                                  data(group.reverse_indices, nb, true), b, a, int(nb), int(na),
                                  n + int(na), n + int(nb), true, ratio});
            n += int(na + nb);
        }
        const auto options = first_detector.options();
        HctMatches out{internal::tensor::emptyForWrite({n, 4}, options),
                       internal::tensor::emptyForWrite({n, 2}, options.dtype(kFloat32))};
        if (!n) return out;
        Index kept;
#ifdef PLAMATRIX_WITH_CUDA
        if (first_detector.is_cuda()) kept = candidatesCuda(directions, out);
        else
#endif
            kept = candidatesCpu(directions, out);
        out.pairs = out.pairs.narrow(0, 0, kept);
        out.quality = out.quality.narrow(0, 0, kept);
        return out;
    }

    Tensor hct_local_mask(const Tensor& first_distances, const Tensor& first_indices,
                          const Tensor& second_distances, const Tensor& second_indices,
                          float first_radius_squared, float second_radius_squared)
    {
        const auto& x = first_distances;
        if (x.dim() != 2 || x.size(1) != std::min<Index>(10, x.size(0)) || (!x.is_cpu() && !x.is_cuda()) ||
            !(first_radius_squared >= 0 && second_radius_squared >= 0))
            throw std::invalid_argument("invalid HCT neighborhoods or squared radii");
        const auto n = x.size(0);
        const int k = int(x.size(1));
        const auto compatible = [&](const Tensor& t)
        {
            return t.device() == x.device() && t.sizes() == x.sizes();
        };
        if (x.dtype() != kFloat32 || second_distances.dtype() != kFloat32 ||
            first_indices.dtype() != kInt64 || second_indices.dtype() != kInt64 ||
            !compatible(first_indices) || !compatible(second_distances) || !compatible(second_indices))
            throw std::invalid_argument("incompatible HCT neighbor distances or indices");
        if (n <= 7) return zeros({n}, x.options().dtype(kBool));
        const auto da = x.contiguous(), db = second_distances.contiguous();
        const auto ia = first_indices.contiguous(), ib = second_indices.contiguous();
        const auto ma = std::get<0>(kthvalue(da.select(1, 4), n / 2 + 1));
        const auto mb = std::get<0>(kthvalue(db.select(1, 4), n / 2 + 1));
        const Neighborhood a{da.data_ptr<float>(), ia.data_ptr<Index>(), ma.data_ptr<float>(), first_radius_squared};
        const Neighborhood b{db.data_ptr<float>(), ib.data_ptr<Index>(), mb.data_ptr<float>(), second_radius_squared};
        auto keep = internal::tensor::emptyForWrite({n}, x.options().dtype(kBool));
#ifdef PLAMATRIX_WITH_CUDA
        if (x.is_cuda()) localCuda(a, b, k, keep);
        else
#endif
        {
            auto* result = keep.data_ptr<bool>();
            for (Index i = 0; i < n; ++i) result[i] = common(a, b, k * i, k);
        }
        return keep;
    }
}
